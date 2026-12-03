# Project notes

freecode reads this file before every change. Add anything it should always remember about this project.

## LLM Gateway (this project)

Stack: Python 3.12 + FastAPI + httpx, managed with uv. Ruff for lint/format,
pytest for tests (49 passing). Redis optional; in-memory backend when
`GATEWAY_REDIS_URL` is unset.

Decisions worth remembering:
- Tenants are configured in `config/tenants.yaml`; keys stored as SHA-256 only.
  Generate with `uv run python scripts/tenant_tool.py keygen <prefix>`.
- Request lifecycle lives in `app/services/gateway.py` — keep ordering:
  auth → rate limit → validate → PII → budget reserve → provider → settle → audit.
- Budgets use reserve-then-settle so concurrent requests cannot overspend.
  Token counters are written for every tenant; only tenants with a token
  ceiling can be rejected by them.
- PII detection is deterministic regex + checksum validators (Luhn, MOD-97).
  Do not replace with an LLM call.
- `tests/conftest.py` installs an httpx MockTransport so adapters and SSE are
  exercised for real. Use it for new provider tests.
- Publishing: `scripts/publish_to_github.sh` (private repo by default).

## Rust port (`rust/`)

Full behavioural port of the Python service: crate `llm-gateway` (lib
`llm_gateway`, bins `llm-gateway` and `tenant-tool`). Python stays the
reference implementation; keep both in sync when behaviour changes.

- Build/test: `cd rust && cargo test` (unit + 5 integration suites),
  `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`.
- Keeps the build cache out of the tree via `rust/.cargo/config.toml`
  (git-ignored, sandbox-specific); delete or rewrite it on another machine,
  the default target dir is fine.
- Integration tests use a real `hyper` mock upstream on an ephemeral port
  (`tests/common/upstream.rs`), not an HTTP stub, so adapters, retries, the
  breaker and SSE decoding are genuinely exercised.
- `llm_gateway::testkit` is compiled into the library (not `cfg(test)`) purely
  so the integration suite can build a wired `AppState` from the fixture
  catalogue; production never calls it.
- PII regexes are lookaround-free (Rust `regex` has no lookaround) and use an
  explicit `Boundary` enum; keep that shape when editing detectors.
