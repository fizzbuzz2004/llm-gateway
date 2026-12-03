# LLM Gateway & Governance Proxy

A production-grade, multi-tenant proxy between enterprise clients and upstream LLM
providers (OpenAI, Anthropic, Gemini). It centralises authentication, quotas,
GDPR/DSGVO PII redaction, guardrails, caching, cost accounting and full
observability so individual applications do not each have to.

**v2.0** adds Prometheus/OpenTelemetry observability, semantic caching, LLM
guardrails, fine-grained model RBAC, external secret managers and SIEM audit
export, with distributed rate limiting for horizontal scaling.

```
                    ┌──────────────────────────────────────────────┐
client ──API key──▶ │  auth → rate limit → concurrency → RBAC      │
                    │  → guardrails → PII scrub → cache lookup     │
                    │  → budget reserve → provider (traced)        │
                    │  → settle → cache store → metrics/audit/SIEM │
                    └──────────────────────────────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
           OpenAI            Anthropic              Gemini
                                   │
                          Redis (budgets, rate
                          limits, cache, in-flight)
```

## Feature summary

| Area | Capability |
| --- | --- |
| **AuthN/Z** | Per-tenant keys stored as SHA-256 digests; `X-Gateway-API-Key` or bearer token |
| **Rate limiting** | Atomic per-tenant token buckets in Redis (distributed, Lua) |
| **Concurrency** | Cluster-wide in-flight caps via Redis sorted sets; self-healing on replica crash |
| **Budgets** | Monthly USD/token ceilings reserved *before* the upstream call → HTTP 402 |
| **RBAC** | Glob allow/deny lists, model tiers (`cheap`→`reasoning`), provider restrictions → HTTP 403 |
| **Guardrails** | Prompt-injection, jailbreak, toxicity and encoded-payload detection → HTTP 422 |
| **PII / DSGVO** | Emails, phones, IBANs (MOD-97), cards (Luhn), SSNs, IPs, secrets; redact/mask/pseudonymise |
| **Semantic cache** | Exact hash always; vector similarity only for deterministic (`temperature ≤ 0.2`) requests |
| **Streaming** | SSE proxy with normalised frames, TTFT metrics, no buffering |
| **Observability** | Prometheus `/metrics`, OTel traces, rolling p50/p95/p99 |
| **Secrets** | Env, HashiCorp Vault KV v2, AWS Secrets Manager; cached with TTL, fail-closed option |
| **Audit** | Structured JSON stdout + batched export to HTTP/Splunk/Datadog/S3/file |
| **Resilience** | Per-tenant circuit breakers, retries with backoff, provider fallback |
| **Scale** | Fully stateless replicas behind a load balancer |

## Quick start

```bash
cp .env.example .env      # set GATEWAY_PII_SALT and your provider keys
docker compose up --build
```

Gateway on <http://localhost:8080>, docs at `/docs`, metrics at `/metrics`.

Three demo tenants ship in `config/tenants.yaml` (**replace before real use**):

| Tenant | Key | Budget | Notes |
| --- | --- | --- | --- |
| `acme-corp` | `acme_rxA2hAPsCJi2uO-X5cP1V2EJbk3QtXaRiam3fBF8Mjw` | $250/mo | premium models, semantic cache, balanced guardrails |
| `globex-eu` | `globex_hJhFt3o4T7FL2fCOhtO1IF8zesliNQqu2VD5xBGiBP8` | $50/mo + 2M tokens | strict guardrails, exact-only cache, EU providers |
| `tiny-budget` | `tiny_2SMvexdAr70xbdBIY_WAjfcTZn8AltOUVnqCsWLygk8` | $0.01/mo | cheap tier only; demonstrates 402 |

### First request

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "X-Gateway-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email jane@acme.de and say hi"}]}' | jq
```

The upstream sees `Email [EMAIL_1] and say hi`; the response carries a `gateway`
block with provider, redactions, cache outcome, cost, latency and trace id.

## v2.0 features in depth

### 1. Observability

**Prometheus** (`GET /metrics`, text format 0.0.4):

| Metric | Type | Labels |
| --- | --- | --- |
| `gateway_requests_total` | counter | tenant, model, provider, stream, status |
| `gateway_request_duration_seconds` | histogram | tenant, model, stream, cache |
| `gateway_time_to_first_token_seconds` | histogram | tenant, provider |
| `gateway_errors_total` | counter | tenant, code |
| `gateway_active_streams` | gauge | tenant |
| `gateway_inflight_requests` | gauge | tenant |
| `gateway_tokens_total` | counter | tenant, model, provider, kind |
| `gateway_cost_usd_total` | counter | tenant, model, provider |
| `gateway_provider_fallbacks_total` | counter | tenant, from_provider, to_provider |
| `gateway_cache_operations_total` | counter | kind, result |
| `gateway_guardrail_blocks_total` | counter | tenant, category, action |
| `gateway_pii_redactions_total` | counter | tenant, category |
| `gateway_circuit_breaker_state` | gauge | tenant, provider (0/1/2) |
| `gateway_siem_exported_total` / `_dropped_total` | counter | sink |

Percentiles come from histogram buckets — safe to aggregate across replicas:

```promql
histogram_quantile(0.95,
  sum by (le) (rate(gateway_request_duration_seconds_bucket[5m])))
```

For dashboards without PromQL, `GET /admin/metrics/summary` returns rolling
p50/p95/p99 per tenant.

**Tracing** — set `GATEWAY_OTEL_ENDPOINT` to an OTLP HTTP endpoint. Spans:
`gateway.upstream` → `gateway.provider_attempt`, carrying `llm.model` and
`llm.provider`. Prompt and completion text are never recorded. A local collector
is available via `docker compose --profile observability up`.

### 2. Semantic caching

Two tiers, tenant-scoped and stored in Redis:

* **Exact** — SHA-256 of the canonical request (model, messages, temperature,
  max_tokens, top_p, stop). Always enabled when caching is on.
* **Semantic** — prompts embedded into hashed unigram/bigram vectors (stopwords
  removed, bigrams down-weighted) and compared by cosine similarity. **Only for
  `temperature ≤ 0.2`**: at higher temperatures the same prompt is expected to
  produce different output, so serving a cached answer would silently change
  application behaviour.

Tenant defaults plus per-request overrides:

```json
{"model": "gpt-4o-mini", "messages": [...], "cache": {"enabled": false}}
{"cache": {"ttl_seconds": 60, "semantic": false}}
```

Response metadata: `gateway.cache = {"hit": true, "kind": "hit"}`. Cached hits
cost nothing and record zero new spend. Cache entries never cross tenants.
Integration-verified: a paraphrase scored 0.944 similarity → hit; unrelated
prompts → miss.

### 3. Guardrails

Deterministic, auditable detectors that run **before** PII masking (masking would
destroy the signal) and before any provider call:

| Category | Detects |
| --- | --- |
| `prompt_injection` | instruction override, system-prompt exfiltration, forged role delimiters, policy negation |
| `jailbreak` | DAN/developer-mode personas, hypothetical-bypass framing, refusal suppression |
| `toxicity` | severity-weighted abuse, threats, weapons/self-harm instructions (accumulating score) |
| `encoded_payload` | zero-width/bidi characters, base64 blocks decoding to instruction text |

Profiles: `off`, `monitor` (flag only), `balanced` (default), `strict`
(threshold 0.5). Override per tenant:

```yaml
guardrails:
  profile: strict
  threshold: 0.5
  blocked_phrases: ["project zeus"]
  disabled: ["encoded_payload"]
```

Blocked requests return HTTP 422 `guardrail_blocked` with categories and rule
names, and increment `gateway_guardrail_blocks_total`. This is a signal layer,
not a safety oracle; the `GuardrailEngine` interface accepts custom detectors.

### 4. Fine-grained model RBAC

Rules are evaluated in order, and **deny always wins**:

1. `denied_models` (glob) → `rule: deny_list`
2. `allowed_models` (glob) → `rule: allow_list`
3. `max_model_tier` → `rule: tier_ceiling`
4. `allowed_tiers` → `rule: tier_allow_list`
5. `allowed_providers` → `rule: provider_allow_list`

Tiers: `cheap` (mini/haiku/flash) < `standard` < `premium` (gpt-4o, sonnet) <
`reasoning` (o1/o3, opus). Unknown models are classified from price so new
models are not silently treated as cheap.

```yaml
max_model_tier: cheap
denied_models: ["claude-opus-*"]
```

`GET /v1/models` returns only permitted models with tier and pricing;
`GET /admin/rbac/matrix` shows the effective matrix. Denials return HTTP 403 with
the tier and rule in `error.details`.

### 5. Secret management

Tenant credentials are symbolic and resolved at request time:

```yaml
credentials:
  openai:
    secret: openai/api-key     # Vault KV v2 path, or AWS secret id
    backend: vault             # env | vault | aws
```

* **Vault** — `GET {addr}/v1/{mount}/data/{path}`, `path#field` selects a key.
* **AWS** — Secrets Manager, JSON secrets with `api_key` or `#field`.
* **Env** — default; `api_key_env` remains supported.

Values are cached (`GATEWAY_SECRETS_TTL_SECONDS`, default 300). A failed refresh
keeps serving the last known-good value. `GATEWAY_SECRETS_STRICT=true` fails
closed when a secret is unavailable instead of falling back to env. Secrets are
never logged or added to spans.

### 6. SIEM audit export

Every request emits a JSON audit line to stdout and, when configured, to a
batched exporter:

| Sink | Setting |
| --- | --- |
| HTTP (Splunk HEC / Datadog / Elastic) | `GATEWAY_SIEM_SINK=http`, `GATEWAY_SIEM_URL`, `GATEWAY_SIEM_TOKEN`, `GATEWAY_SIEM_SPLUNK_HEC` |
| S3 (NDJSON, SSE-S3) | `GATEWAY_SIEM_SINK=s3`, `GATEWAY_SIEM_S3_BUCKET` |
| File (NDJSON) | `GATEWAY_SIEM_SINK=file`, `GATEWAY_SIEM_FILE_PATH` |

Record schema (`schema_version: 2.0`) includes timestamp, event type, tenant,
request id, trace id, model, provider, status, latency, token counts, cost,
streaming flag, cache hit, redactions, guardrail hits and tenant audit labels.
**Payloads are never included.**

A slow SIEM cannot harm the gateway: the buffer is bounded (10k records),
batches flush on size or interval, failures back off exponentially, and drops are
counted in `gateway_siem_dropped_total`.

### 7. Horizontal scaling

The process is stateless. Budgets, rate-limit buckets, in-flight counts and cache
entries all live in Redis, so replicas can be added freely:

```bash
docker compose up -d --scale gateway=3
```

In-flight tracking uses a sorted set scored by start time; entries older than the
timeout are pruned on every read, so a crashed replica cannot permanently consume
capacity. Verified live: a cache entry written by replica A was served by
replica B.

## Configuration reference

All settings use the `GATEWAY_` prefix and can be set via environment or `.env`.

### Core and storage

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_ENVIRONMENT` | `development` | `production` disables `/docs` |
| `GATEWAY_TENANTS_FILE` | `config/tenants.yaml` | Tenant catalogue |
| `GATEWAY_REDIS_URL` | *unset* | Redis DSN; unset ⇒ in-memory (single process only) |
| `GATEWAY_REDIS_PREFIX` | `llmgw` | Key namespace |
| `GATEWAY_ADMIN_API_KEY` | *unset* | Protects `/admin/*` via `X-Admin-Key` |

### Governance

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_PII_REDACTION_ENABLED` | `true` | Master switch |
| `GATEWAY_PII_BLOCK_INSTEAD_OF_REDACT` | `false` | Reject PII-bearing prompts (422) |
| `GATEWAY_PII_SALT` | `llm-gateway-pii` | Salt for hash-mode pseudonyms — **set in production** |
| `GATEWAY_PII_POLICY_FILE` | *unset* | Extra custom detectors (YAML) |
| `GATEWAY_GUARDRAILS_ENABLED` | `true` | Master switch |
| `GATEWAY_GUARDRAILS_DEFAULT_PROFILE` | `balanced` | off / monitor / balanced / strict |

### Limits and caching

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_DEFAULT_RATE_PER_SECOND` | `10` | Tenant default |
| `GATEWAY_DEFAULT_BURST` | `60` | Tenant default |
| `GATEWAY_DEFAULT_MAX_CONCURRENT_REQUESTS` | `64` | Cluster-wide in-flight cap |
| `GATEWAY_CACHE_ENABLED` | `true` | Global cache switch |
| `GATEWAY_CACHE_DEFAULT_TTL_SECONDS` | `300` | Entry TTL |
| `GATEWAY_CACHE_SEMANTIC_ENABLED` | `true` | Enable similarity matching |
| `GATEWAY_CACHE_SIMILARITY_THRESHOLD` | `0.92` | Cosine threshold (raise to be stricter) |

### Observability

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_METRICS_ENABLED` | `true` | Serve `/metrics` |
| `GATEWAY_OTEL_ENDPOINT` | *unset* | OTLP HTTP trace endpoint |
| `GATEWAY_OTEL_SERVICE_NAME` | `llm-gateway` | `service.name` resource attribute |
| `GATEWAY_OTEL_SAMPLE_RATIO` | `1.0` | Head sampling ratio |

### Secrets and SIEM

See sections 5 and 6 for the full variable list.

## Tenant catalogue reference

```yaml
tenants:
  - id: acme-corp
    key_hash: <sha256>                     # scripts/tenant_tool.py keygen acme
    allowed_models: ["gpt-4o*", "claude-*"]
    denied_models: ["o3*"]
    max_model_tier: premium
    allowed_providers: ["openai", "anthropic"]
    monthly_budget_usd: 250.0
    monthly_token_budget: 2000000
    rate_per_second: 20
    burst: 40
    max_concurrent_requests: 32
    pii_categories: ["email", "phone", "iban"]
    cache_enabled: true
    cache_ttl_seconds: 300
    cache_semantic: true
    cache_similarity_threshold: 0.92
    guardrails: balanced
    provider_preference: ["openai", "anthropic"]
    credentials:
      openai: { secret: "openai/api-key", backend: vault }
    labels: { cost_center: CC-1001 }
    audit_labels: { compliance_scope: internal }
```

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/v1/chat/completions` | OpenAI-compatible chat (`stream:true` for SSE) |
| POST | `/v1/messages` | Anthropic-compatible ingress |
| GET | `/v1/models` | Models permitted by RBAC, with tier and pricing |
| GET | `/v1/usage` | Spend, tokens, budget, cache and concurrency settings |
| GET | `/metrics` | Prometheus exposition |
| GET | `/healthz`, `/readyz` | Liveness / readiness |
| GET | `/admin/tenants` | Inventory (admin key) |
| GET | `/admin/breakers` | Circuit breaker states |
| GET | `/admin/metrics/summary` | Rolling percentiles and subsystem stats |
| GET | `/admin/rbac/matrix` | Effective model access per tenant |
| GET | `/admin/cache/stats` | Cache configuration per tenant |

### Error envelope

```json
{
  "error": {
    "code": "model_not_allowed",
    "message": "Model 'o3-mini' requires tier 'reasoning', above the tenant limit 'cheap'.",
    "type": "gateway_error",
    "request_id": "…",
    "details": {"model": "o3-mini", "tier": "reasoning", "rule": "tier_ceiling"}
  }
}
```

Codes: `unauthenticated`, `forbidden`, `model_not_allowed`, `rate_limited`,
`concurrency_limited`, `budget_exceeded`, `pii_blocked`, `guardrail_blocked`,
`upstream_error`, `upstream_timeout`, `circuit_open`, `bad_request`,
`internal_error`.

## Development

```bash
uv sync
uv run uvicorn app.main:app --reload --port 8080
uv run pytest                    # 102 tests
uv run ruff check . && uv run ruff format .
```

Tests are isolated from your local `.env` (`Settings(_env_file=None)`), so results
do not depend on ambient configuration. Redis is optional locally.

## Design notes and trade-offs

- **Fail-closed governance.** PII redaction is deterministic regex + checksum
  validation, not a model call: auditable, microseconds, and nothing leaves the
  boundary. Consequence: unusual formats can slip through — extend via
  `pii_policy_file`.
- **Temperature-gated semantic cache.** Correctness beats hit rate: at high
  temperature, identical prompts are *meant* to differ.
- **Reserve-then-settle budgets.** Holding an estimate prevents concurrent
  requests from collectively overspending; settling keeps recorded spend exact.
- **Per-tenant breakers.** A revoked credential for one tenant must not take a
  provider down for everybody.
- **Bounded everything.** SIEM buffer, cache index, metrics cardinality and
  in-flight sets are all capped so no tenant can degrade the gateway.
- **No payloads in telemetry.** Metrics are labelled by tenant/model only; spans
  and audit records exclude prompt and completion text.

## Rust implementation (`rust/`)

A full, idiomatic Rust port of the gateway lives in [`rust/`](rust/) — same pipeline,
same endpoints, same error codes, same telemetry. It is a single statically-typed
binary instead of a Python service, and it is the recommended runtime for
latency-sensitive deployments.

```bash
cd rust
cargo test                                   # 256 tests: unit + 5 integration suites
cargo clippy --all-targets -- -D warnings    # zero warnings
cargo build --release                        # target/release/llm-gateway
```

Run it with the same environment variables as the Python service:

```bash
GATEWAY_PII_SALT=dev-salt GATEWAY_TENANTS_FILE=../config/tenants.yaml \
  ./target/release/llm-gateway            # listens on 0.0.0.0:8080
```

| Item | Notes |
| --- | --- |
| Entry points | `llm-gateway` (server), `tenant-tool` (`keygen [prefix]`, `hash <raw_key>`) |
| Config | Identical `GATEWAY_*` variables and `tenants.yaml` schema |
| Test suites | `test_auth`, `test_pii`, `test_proxy`, `test_v2_security_cache`, `test_v2_observability`, `test_packaging` |
| Container | `rust/Dockerfile` — multi-stage (Rust 1.89 builder), runs as UID 10001; `rust/docker-compose.yml` adds Redis |
| Image build | Context is `rust/`; `rust/config/tenants.yaml` is vendored from the repo root and checked for drift by `test_packaging` |

Build the container from the crate directory — the build context is `rust/`, so
the Dockerfile never reaches outside it:

```bash
cd rust
docker build -t llm-gateway-rust .
docker compose up --build        # gateway + Redis; needs GATEWAY_PII_SALT in the env
```

`rust/config/tenants.yaml` is a copy of the root `config/tenants.yaml`; update
both together (the `test_packaging` suite fails if they drift). Every
`GATEWAY_*` variable in `rust/docker-compose.yml` is read by `Settings::apply_env`
— that contract is also covered by `test_packaging`, so a typo fails `cargo test`
instead of being silently ignored. `rust/scripts/check_compose.py` re-checks the
compose file (interpolation, `COPY` sources, env names) on machines without Docker.

The Python service remains the reference implementation; both are kept behaviourally
in sync, and the Rust crate carries its own `Cargo.lock` for reproducible builds.

## Production checklist

- [ ] Replace every demo tenant key (`scripts/tenant_tool.py keygen`).
- [ ] Set `GATEWAY_PII_SALT` and `GATEWAY_ADMIN_API_KEY` from a secret manager.
- [ ] Point `GATEWAY_REDIS_URL` at a managed Redis with persistence.
- [ ] Terminate TLS in front of the gateway.
- [ ] Ship stdout JSON to your SIEM; alert on `circuit_opened` and
      `gateway_siem_dropped_total > 0`.
- [ ] Tune `GATEWAY_CACHE_SIMILARITY_THRESHOLD` against real traffic before
      enabling semantic caching broadly.
- [ ] Scale replicas horizontally — no sticky sessions required.

## Licence

MIT
