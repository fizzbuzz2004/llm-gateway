# LLM Gateway & Governance Proxy

A production-grade, multi-tenant proxy that sits between enterprise clients and
upstream LLM providers (OpenAI, Anthropic, Gemini). It handles authentication,
quotas, GDPR/DSGVO PII redaction, streaming, cost accounting and resilience so
individual applications do not each have to.

```
client ──X-Gateway-API-Key──▶  gateway  ──tenant credential──▶  OpenAI
                                │  authn → rate limit → PII scrub
                                │  → budget reserve → circuit breaker
                                └  → usage settle → JSON audit log ──▶ Anthropic
                                                                   └─▶ Gemini
```

## Features

| Area | What it does |
| --- | --- |
| **AuthN/Z** | Per-tenant API keys stored as SHA-256 digests; `X-Gateway-API-Key` or `Authorization: Bearer` |
| **Tenancy** | Isolated model allow-lists, credentials, budgets, rate limits and labels |
| **Rate limiting** | Atomic token-bucket per tenant (Redis Lua, in-memory fallback) → HTTP 429 + `Retry-After` |
| **Budgets** | Monthly USD and/or token ceilings, reserved *before* the upstream call → HTTP 402 |
| **PII / DSGVO** | Emails, phones, IBANs (MOD-97), cards (Luhn), SSNs, IPs, API secrets; redact, mask or pseudonymise |
| **Streaming** | SSE proxying with no buffering, normalised gateway frames, anti-buffering headers |
| **Accounting** | Exact token usage from upstream, per-model USD cost, structured JSON audit lines |
| **Resilience** | Per-tenant circuit breakers, retries with backoff, provider fallback, clean 502/504/503 |
| **Ops** | `/healthz`, `/readyz`, usage introspection, breaker inspection, hardened Docker image |

## Quick start

```bash
cp .env.example .env      # add your provider keys
docker compose up --build
```

The gateway listens on <http://localhost:8080>; interactive docs at `/docs`.

Three demo tenants ship in `config/tenants.yaml` (replace before real use):

| Tenant | Key | Budget | Notes |
| --- | --- | --- | --- |
| `acme-corp` | `acme_rxA2hAPsCJi2uO-X5cP1V2EJbk3QtXaRiam3fBF8Mjw` | $250/mo | broad model access |
| `globex-eu` | `globex_hJhFt3o4T7FL2fCOhtO1IF8zesliNQqu2VD5xBGiBP8` | $50/mo + 2M tokens | email-only PII policy |
| `tiny-budget` | `tiny_2SMvexdAr70xbdBIY_WAjfcTZn8AltOUVnqCsWLygk8` | $0.01/mo | demonstrates HTTP 402 |

### Make a request

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "X-Gateway-API-Key: acme_rxA2hAPsCJi2uO-X5cP1V2EJbk3QtXaRiam3fBF8Mjw" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email jane@acme.de and say hi"}]}' | jq
```

The prompt arrives upstream as `Email [EMAIL_1] and say hi`, and the response
carries a `gateway` block with provider, redaction count, cost and latency.

### Stream

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "X-Gateway-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"Count to 20"}]}'
```

Frames are normalised: `event: delta` carries content chunks, a final
`event: usage` frame carries token counts and cost, then `data: [DONE]`.

## How a request flows

1. **Authenticate** — key header → SHA-256 → tenant (constant-time compare).
2. **Rate limit** — atomic token bucket; 429 with `Retry-After` on exhaustion.
3. **Validate** — JSON shape, model presence, tenant model allow-list.
4. **Scrub** — PII detected and replaced (or blocked in strict mode) before
   anything leaves the network boundary.
5. **Reserve** — estimated cost atomically held against the monthly budget; 402
   if it would be exceeded.
6. **Proxy** — circuit-breaker check, retries with exponential backoff, then the
   next provider in the tenant's preference chain.
7. **Settle** — reservation replaced by the authoritative upstream usage; a
   refund is issued when the estimate overshot.
8. **Audit** — one JSON line: timestamp, tenant, model, provider, tokens, cost,
   latency, status, redaction count.

## Configuration

Everything is environment-driven (`GATEWAY_` prefix). Key settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_TENANTS_FILE` | `config/tenants.yaml` | Tenant catalogue path |
| `GATEWAY_REDIS_URL` | *unset* | Redis DSN; unset ⇒ in-memory (single process only) |
| `GATEWAY_PII_REDACTION_ENABLED` | `true` | Master switch for scrubbing |
| `GATEWAY_PII_BLOCK_INSTEAD_OF_REDACT` | `false` | Reject prompts containing PII (422) |
| `GATEWAY_PII_SALT` | `llm-gateway-pii` | Salt for hash-mode pseudonyms |
| `GATEWAY_DEFAULT_RATE_PER_SECOND` | `10` | Tenant default |
| `GATEWAY_DEFAULT_BURST` | `60` | Tenant default |
| `GATEWAY_BREAKER_FAILURE_THRESHOLD` | `5` | Failures before opening |
| `GATEWAY_BREAKER_RECOVERY_SECONDS` | `30` | Open → half-open delay |
| `GATEWAY_REQUEST_TIMEOUT_SECONDS` | `60` | Upstream call timeout |
| `GATEWAY_ADMIN_API_KEY` | *unset* | Protects `/admin/*` when set |

### Tenant catalogue

```yaml
tenants:
  - id: acme-corp
    key_hash: <sha256 of the API key>          # uv run python scripts/tenant_tool.py keygen
    allowed_models: ["gpt-4o*", "claude-*"]
    monthly_budget_usd: 250.0
    monthly_token_budget: 2000000               # optional second ceiling
    rate_per_second: 20
    burst: 40
    pii_categories: ["email", "phone", "iban"]  # empty ⇒ all categories
    provider_preference: ["openai", "anthropic"]
    credentials:
      openai: { api_key_env: OPENAI_API_KEY }
    labels: { cost_center: CC-1001 }
```

Generate a key pair with:

```bash
uv run python scripts/tenant_tool.py keygen acme
```

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (set `stream:true` for SSE) |
| `POST` | `/v1/messages` | Anthropic-compatible ingress |
| `GET` | `/v1/models` | Models the tenant may use, with pricing |
| `GET` | `/v1/usage` | Current-period spend, tokens, remaining budget |
| `GET` | `/healthz`, `/readyz` | Liveness / readiness |
| `GET` | `/admin/tenants`, `/admin/breakers` | Inventory (guarded by `X-Admin-Key`) |

### Error envelope

```json
{
  "error": {
    "code": "budget_exceeded",
    "message": "Monthly budget exhausted for this tenant.",
    "type": "gateway_error",
    "request_id": "…",
    "details": {"budget_usd": 0.01, "spent_usd": 0.0104}
  }
}
```

Codes: `unauthenticated`, `forbidden`, `model_not_allowed`, `rate_limited`,
`budget_exceeded`, `pii_blocked`, `upstream_error`, `upstream_timeout`,
`circuit_open`, `bad_request`, `internal_error`.

## Development

```bash
uv sync
uv run uvicorn app.main:app --reload --port 8080
uv run pytest                       # 49 tests
uv run ruff check . && uv run ruff format .
```

Redis is optional locally; without `GATEWAY_REDIS_URL` the gateway uses an
in-memory backend (fine for a single process, not for replicas).

## Design notes and trade-offs

- **Fail-closed governance.** PII redaction is deterministic regex + checksum
  validation, not a model call: auditable, ~µs, no data leaves the boundary. The
  trade-off is that unusual formats can slip through, so `pii_policy_file`
  supports adding organisation-specific detectors.
- **Reserve-then-settle budgets.** Holding an estimate prevents concurrent
  requests from collectively overspending; settling afterwards keeps recorded
  spend exact.
- **Per-tenant breakers.** One tenant's revoked credential must not take the
  provider down for everyone.
- **Normalised SSE.** Client SDKs see one frame format regardless of provider,
  while chunks are still forwarded as they arrive.
- **Audit logs exclude payloads.** Only metadata is logged; prompts and
  completions never reach stdout.

## Production checklist

- [ ] Replace every demo tenant key; run `tenant_tool.py keygen`.
- [ ] Set `GATEWAY_PII_SALT` and `GATEWAY_ADMIN_API_KEY` from a secret manager.
- [ ] Point `GATEWAY_REDIS_URL` at a managed Redis with persistence.
- [ ] Terminate TLS in front of the gateway (ingress / load balancer).
- [ ] Ship stdout JSON logs to your SIEM; alert on `circuit_opened`.
- [ ] Scale replicas horizontally — the service is stateless.

## Licence

MIT
