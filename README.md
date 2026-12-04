# LLM Gateway & Governance Proxy

A production-grade, multi-tenant proxy between enterprise clients and upstream LLM
providers (OpenAI, Anthropic, Gemini). It centralises authentication, quotas,
GDPR/DSGVO PII redaction, guardrails, caching, cost accounting and full
observability so individual applications do not each have to.

Written in Rust (axum + tokio) as a single statically-typed service: one binary,
one container, no runtime interpreter.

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
           OpenAI            Anthropic              Gemini        Redis
```

## Capabilities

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
| **Observability** | Prometheus `/metrics`, OTLP traces, rolling p50/p95/p99 |
| **Secrets** | Env, HashiCorp Vault KV v2, AWS Secrets Manager; cached with TTL, fail-closed option |
| **Audit** | Structured JSON stdout + batched export to HTTP/Splunk/Datadog/S3/file |
| **Resilience** | Per-tenant circuit breakers, retries with backoff, provider fallback |
| **Scale** | Fully stateless replicas behind a load balancer |

## Quick start

```bash
cp .env.example .env      # set GATEWAY_PII_SALT and your provider keys
docker compose up --build
```

The gateway listens on <http://localhost:8080>, with metrics at `/metrics` and
health probes at `/healthz` and `/readyz`.

Three demo tenants ship in `config/tenants.yaml` (**replace before real use**):

| Tenant | Key | Budget | Notes |
| --- | --- | --- | --- |
| `acme-corp` | `acme_rxA2hAPsCJi2uO-X5cP1V2EJbk3QtXaRiam3fBF8Mjw` | $250/mo | premium models, semantic cache, balanced guardrails |
| `globex-eu` | `globex_hJhFt3o4T7FL2fCOhtO1IF8zesliNQqu2VD5xBGiBP8` | $50/mo + 2M tokens | strict guardrails, exact-only cache, EU providers |
| `tiny-budget` | `tiny_2SMvexdAr70xbdBIY_WAjfcTZn8AltOUVnqCsWLygk8` | $0.01/mo | cheap tier only; demonstrates 402 |

### First request

```bash
KEY=acme_rxA2hAPsCJi2uO-X5cP1V2EJbk3QtXaRiam3fBF8Mjw
curl -s http://localhost:8080/v1/chat/completions \
  -H "X-Gateway-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email jane@acme.de and say hi"}]}' | jq
```

The upstream sees `Email [EMAIL_1] and say hi`; the response carries a `gateway`
block with provider, redactions, cache outcome, cost, latency and trace id.

## Features in depth

### 1. Observability

**Prometheus** (`GET /metrics`, text format 0.0.4):

| Metric | Type | Labels |
| --- | --- | --- |
| `gateway_requests_total` | counter | tenant, model, provider, stream, status |
| `gateway_request_duration_seconds` | histogram | tenant, model, stream, cache |
| `gateway_time_to_first_token_seconds` | histogram | tenant, provider |
| `gateway_upstream_duration_seconds` | histogram | tenant, provider |
| `gateway_errors_total` | counter | tenant, code |
| `gateway_active_streams` | gauge | tenant |
| `gateway_inflight_requests` | gauge | tenant |
| `gateway_tokens_total` | counter | tenant, model, provider, kind |
| `gateway_cost_usd_total` | counter | tenant, model, provider |
| `gateway_provider_fallbacks_total` | counter | tenant, from_provider, to_provider |
| `gateway_cache_operations_total` | counter | kind, result |
| `gateway_guardrail_blocks_total` | counter | tenant, category, action |
| `gateway_pii_redactions_total` | counter | tenant, category |
| `gateway_rate_limit_rejections_total` / `gateway_budget_rejections_total` | counter | tenant |
| `gateway_circuit_breaker_state` | gauge | tenant, provider (0/1/2) |
| `gateway_secret_resolutions_total` | counter | backend, result |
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
`llm.provider`. Prompt and completion text are never recorded.
`config/otel-collector.yaml` is a ready-made collector config for local runs.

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
not a safety oracle; the `GuardrailEngine` type accepts custom detectors.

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

A slow SIEM cannot harm the gateway: the buffer is bounded, batches flush on size
or interval, failures back off exponentially, and drops are counted in
`gateway_siem_dropped_total`.

### 7. Horizontal scaling

The process is stateless. Budgets, rate-limit buckets, in-flight counts and cache
entries all live in Redis, so replicas can be added freely:

```bash
docker compose up -d --scale gateway=3
```

In-flight tracking uses a sorted set scored by start time; entries older than the
timeout are pruned on every read, so a crashed replica cannot permanently consume
capacity.

## Configuration reference

All settings use the `GATEWAY_` prefix and can be set via environment or `.env`.

### Core and storage

| Variable | Default | Purpose |
| --- | --- | --- |
| `GATEWAY_ENVIRONMENT` | `development` | Deployment label in logs and startup output |
| `GATEWAY_HOST` / `GATEWAY_PORT` | `0.0.0.0` / `8080` | Listen address |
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
| `GATEWAY_CACHE_EMBEDDING_BASE_URL` | *unset* | OpenAI-compatible endpoint base; unset ⇒ built-in 256-dim hashing embedder |
| `GATEWAY_CACHE_EMBEDDING_API_KEY` | *unset* | Bearer token for that endpoint |
| `GATEWAY_CACHE_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model and vector-space namespace |
| `GATEWAY_CACHE_EMBEDDING_DIMENSIONS` | `0` | Expected width; `0` accepts the upstream's own, non-zero is requested and strictly validated |
| `GATEWAY_CACHE_EMBEDDING_TIMEOUT_SECONDS` | `5` | Per-embedding timeout before falling back to hashing |

#### Dense embeddings and graceful fallback

The semantic cache uses a zero-dependency 256-dimension unigram/bigram hashing
embedder by default, so the gateway runs with no external services. Setting
`GATEWAY_CACHE_EMBEDDING_BASE_URL` switches vector generation to an
OpenAI-compatible `POST /v1/embeddings` call, which matches paraphrases that
share no literal words.

* Vectors are keyed by `<model>-d<dimensions>`, so dense and hashed spaces never
  compare against each other and changing the model starts a fresh vector space.
* A timeout, non-2xx response, malformed body or dimension mismatch is logged
  (`embedding_provider_failed` / `embedding_provider_invalid`), counted in
  `gateway_embedding_requests_total{result=…}`, and the lookup proceeds on the
  hashing embedder. A cache miss is always preferable to a failed request.
* Exact-match caching is untouched by any of this.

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
    key_hash: <sha256>                     # cargo run --bin tenant-tool -- keygen acme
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

Generate a key and its hash with the bundled tool:

```bash
cargo run --bin tenant-tool -- keygen acme
cargo run --bin tenant-tool -- hash "$SOME_EXISTING_KEY"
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
| GET | `/admin/health/providers` | Provider health and breaker snapshot |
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

Requires a Rust toolchain of **1.89 or newer** (locked dependencies need it;
the crate itself targets 1.80).

```bash
cargo run --bin llm-gateway        # serve on :8080 (reads .env if present)
cargo test                         # unit + integration suites
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
cargo run --bin check-compose      # compose/Dockerfile validation, no daemon needed
```

### Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Gateway library plus the `llm-gateway`, `tenant-tool` and `check-compose` binaries |
| `src/gateway.rs` | Request lifecycle: prepare → cache → budget → provider → settle → audit |
| `src/providers/` | OpenAI, Anthropic and Gemini adapters with SSE decoding |
| `tests/` | Integration suites against a real mock upstream on an ephemeral port |
| `config/` | Tenant catalogue and a sample OTel collector config |
| `Dockerfile`, `docker-compose.yml` | Container build (root context) and local stack |
| `scripts/publish_to_github.sh` | Optional private-repo publishing helper |

Integration tests spin up a real `hyper` mock upstream rather than an HTTP stub,
so adapters, retries, the circuit breaker and SSE decoding are genuinely
exercised. `tests/test_packaging.rs` keeps `docker-compose.yml`, the `Dockerfile`
and `Settings::apply_env` in agreement; `check-compose` applies the same checks
outside `cargo test`.

### Container

```bash
docker build -t llm-gateway .
# or the full stack with Redis:
docker compose up --build
```

The image is a multi-stage build (Rust 1.89 builder, Debian slim runtime), runs as
UID 10001, and copies `config/` so the container is self-contained.

## Design notes

* **Reserve-then-settle budgets.** Spend is reserved before the upstream call and
  reconciled afterwards, so concurrent requests cannot overspend; failed calls
  release their reservation.
* **Redaction by construction.** Audit records and spans are built from metadata
  fields, never from prompt or completion text.
* **Deterministic governance.** PII and guardrail detection use regex plus
  checksum validators (Luhn, MOD-97) — no extra model call, no prompt leaving the
  gateway for classification.
* **Failing safe.** A cache error, SIEM error or breaker trip degrades
  performance, never correctness: requests still flow or fail with a typed error
  envelope.
