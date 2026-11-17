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
