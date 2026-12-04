# Project notes

freecode reads this file before every change. Add anything it should always remember about this project.

## LLM Gateway (this project)

Stack: Rust 2021 (crate `llm-gateway`, lib `llm_gateway`, edition 2021,
`rust-version = 1.80` but the locked graph needs a **1.89+** toolchain).
axum + tokio + reqwest. Redis optional; in-memory backend when
`GATEWAY_REDIS_URL` is unset. The repository is Rust-only: keep one
implementation and one toolchain.

Decisions worth remembering:
- Tenants are configured in `config/tenants.yaml`; keys stored as SHA-256 only.
  Generate with `cargo run --bin tenant-tool -- keygen <prefix>`.
- Request lifecycle lives in `src/gateway.rs` — keep ordering:
  auth → rate limit → concurrency → validate → guardrails → PII → cache →
  budget reserve → provider → settle → audit.
- Budgets use reserve-then-settle so concurrent requests cannot overspend.
  Token counters are written for every tenant; only tenants with a token
  ceiling can be rejected by them.
- PII detection is deterministic regex + checksum validators (Luhn, MOD-97).
  Do not replace with an LLM call.
- PII regexes are lookaround-free (Rust `regex` has no lookaround) and use an
  explicit `Boundary` enum; keep that shape when editing detectors.
- Integration tests use a real `hyper` mock upstream on an ephemeral port
  (`tests/common/upstream.rs`), not an HTTP stub, so adapters, retries, the
  breaker and SSE decoding are genuinely exercised.
- `llm_gateway::testkit` is compiled into the library (not `cfg(test)`) purely
  so the integration suite can build a wired `AppState` from the fixture
  catalogue; production never calls it.
- Checks: `cargo test`, `cargo clippy --all-targets -- -D warnings`,
  `cargo fmt --all -- --check`, and `cargo run --bin check-compose`.
- The build cache is often kept out of the tree via a git-ignored
  `.cargo/config.toml`; delete or rewrite it on another machine — the default
  target dir is fine.
- Shared vs. local state is a design property, not an accident: quotas,
  budgets, in-flight counts and the cache are in `StorageBackend`; breakers,
  latency windows, Prometheus state and the secrets cache are per process.
  `README.md` §"Multi-Replica Deployment & State Consistency" is the source of
  truth. `/healthz`, `/readyz` and `gateway_storage_{shared,degraded}` expose
  `StorageBackend::kind()` / `degraded_reason()`; keep `/readyz` ready during a
  Redis fallback (only the `degraded` field changes).
- The semantic cache's dense embedder is behind `EmbeddingProvider` (async).
  `HttpEmbeddingProvider` is OpenAI-compatible, namespaced `<model>-d<dims>`, and
  must always degrade to `HashingEmbedder` — never fail a request.

## Packaging

- Compose build context is the repository root (`context: .`). The image copies
  `config/` from there, so there is exactly one tenant catalogue — do not
  reintroduce a second copy.
- The Docker builder stage needs Rust >= 1.89: `uuid` and the `icu_*` crates in
  `Cargo.lock` declare that MSRV. The dependency stub layer is intentionally an
  empty `lib.rs` plus `fn main() {}` bins; it exists only to cache third-party
  builds.
- `tests/test_packaging.rs` and the `check-compose` binary share
  `llm_gateway::compose_check`. Together they fail when the compose file does not
  parse, a `${VAR:?…}` is unset, a compose `GATEWAY_*` name is not read by
  `Settings::apply_env`, a `COPY` source is missing from the context, the tenants
  file is not copied into the image, or the builder image drops below MSRV 1.89.
- Publishing: `scripts/publish_to_github.sh` (private repo by default).
