"""Observability (metrics/tracing), secret management, SIEM export and
distributed concurrency tests."""

from __future__ import annotations

import json

import httpx
import pytest
from httpx import AsyncClient

from app.observability.audit_export import (
    AuditExporter,
    AuditRecord,
    FileExporter,
    HttpExporter,
)
from app.observability.metrics import Metrics, get_metrics
from app.security.secrets import EnvSecretProvider, SecretManager, SecretRef, VaultSecretProvider
from app.services.concurrency import ConcurrencyGuard
from app.storage.backend import MemoryBackend
from tests.conftest import auth_headers, chat_payload


# --------------------------------------------------------------------------- #
# Prometheus
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_metrics_endpoint_exposes_histograms(client: AsyncClient, upstream) -> None:
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    response = await client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "gateway_request_duration_seconds_bucket" in body
    assert "gateway_requests_total" in body
    assert "gateway_tokens_total" in body
    # Tenant/model labels present, no prompt content leaked.
    assert 'tenant="acme"' in body
    assert "Say hello" not in body


@pytest.mark.asyncio
async def test_streaming_metrics(client: AsyncClient, upstream) -> None:
    async with client.stream(
        "POST", "/v1/chat/completions", json=chat_payload(stream=True), headers=auth_headers()
    ) as response:
        async for _ in response.aiter_lines():
            pass
    body = (await client.get("/metrics")).text
    assert "gateway_time_to_first_token_seconds_bucket" in body
    assert 'stream="true"' in body


@pytest.mark.asyncio
async def test_error_metrics_by_code(client: AsyncClient, upstream) -> None:
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers("bad"))
    body = (await client.get("/metrics")).text
    assert "gateway_requests_total" in body


@pytest.mark.asyncio
async def test_metrics_summary_endpoint(client: AsyncClient, upstream) -> None:
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    summary = (await client.get("/admin/metrics/summary")).json()
    assert "latency_by_tenant" in summary
    assert summary["latency_by_tenant"]["acme"]["count"] >= 1
    assert summary["latency_by_tenant"]["acme"]["p95"] >= 0


def test_metrics_singleton_is_stable() -> None:
    assert get_metrics() is get_metrics()
    metrics = Metrics.build()
    metrics.record_request(
        tenant="t",
        model="m",
        provider="p",
        streaming=False,
        status=200,
        latency_s=0.1,
        prompt_tokens=5,
        completion_tokens=5,
        cost_usd=0.001,
    )
    assert b"gateway_requests_total" in metrics.render()[0]


# --------------------------------------------------------------------------- #
# Tracing headers
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_trace_id_header_present(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    # With a no-op exporter the id may be absent; the header must never break.
    assert response.status_code == 200
    assert "x-request-id" in response.headers


@pytest.mark.asyncio
async def test_gateway_meta_includes_new_fields(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    meta = response.json()["gateway"]
    assert meta["cache"]["hit"] is False
    assert meta["request_id"]


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_env_secret_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TEST_SECRET", "s3cr3t")
    provider = EnvSecretProvider()
    assert await provider.fetch(SecretRef("MY_TEST_SECRET")) == "s3cr3t"
    assert await provider.fetch(SecretRef("DOES_NOT_EXIST")) is None


@pytest.mark.asyncio
async def test_secret_manager_caches_and_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHED_SECRET", "first")
    manager = SecretManager(ttl_seconds=60)
    assert await manager.resolve(SecretRef("CACHED_SECRET")) == "first"
    monkeypatch.setenv("CACHED_SECRET", "second")
    # Still cached.
    assert await manager.resolve(SecretRef("CACHED_SECRET")) == "first"
    manager.clear()
    assert await manager.resolve(SecretRef("CACHED_SECRET")) == "second"


@pytest.mark.asyncio
async def test_vault_provider_reads_kv_v2() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-vault-token"] == "vault-token"
        assert request.url.path == "/v1/secret/data/openai/api-key"
        return httpx.Response(200, json={"data": {"data": {"api_key": "sk-from-vault"}}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = VaultSecretProvider("http://vault:8200", "vault-token", client=client)
    value = await provider.fetch(SecretRef("openai/api-key", backend="vault"))
    assert value == "sk-from-vault"
    await client.aclose()


@pytest.mark.asyncio
async def test_vault_provider_field_selection() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"data": {"data": {"key": "abc", "other": "xyz"}}}
            )
        )
    )
    provider = VaultSecretProvider("http://vault:8200", "t", client=client)
    assert await provider.fetch(SecretRef("p#key", backend="vault")) == "abc"
    await client.aclose()


@pytest.mark.asyncio
async def test_vault_unreachable_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = VaultSecretProvider("http://vault:8200", "t", client=client)
    assert await provider.fetch(SecretRef("x", backend="vault")) is None
    await client.aclose()


@pytest.mark.asyncio
async def test_credential_resolved_through_secret_manager(
    app, client: AsyncClient, upstream
) -> None:
    """Tenant credentials using ``secret:`` are resolved at request time."""
    tenant = app.state.tenants.get("acme")
    tenant.credentials["openai"] = {"secret": "OPENAI_TEST_SECRET"}
    import os

    os.environ["OPENAI_TEST_SECRET"] = "sk-resolved-from-env"
    try:
        response = await client.post(
            "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
        )
        assert response.status_code == 200
        assert upstream.requests[0].headers["authorization"] == "Bearer sk-resolved-from-env"
    finally:
        del os.environ["OPENAI_TEST_SECRET"]


# --------------------------------------------------------------------------- #
# SIEM export
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_audit_record_schema() -> None:
    record = AuditRecord.now(
        tenant_id="acme",
        request_id="req-1",
        model="gpt-4o",
        provider="openai",
        status_code=200,
        latency_ms=12.5,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        cost_usd=0.001,
        streaming=False,
        route="/v1/chat/completions",
        outcome="ok",
        pii_redactions=2,
    )
    payload = record.as_dict()
    assert payload["schema_version"] == "2.0"
    assert payload["event_type"] == "llm_gateway.audit"
    assert payload["pii_redactions"] == 2
    # No prompt/completion text is ever part of the audit schema.
    assert "messages" not in payload and "content" not in payload


@pytest.mark.asyncio
async def test_file_exporter_batches(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "audit.ndjson"
    exporter = AuditExporter(FileExporter(path), batch_size=2, flush_interval=0.05)
    for index in range(5):
        exporter.enqueue(
            AuditRecord.now(
                tenant_id="acme",
                request_id=f"r{index}",
                model="gpt-4o",
                provider="openai",
                status_code=200,
                latency_ms=1.0,
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                cost_usd=0.0,
                streaming=False,
                route="/x",
                outcome="ok",
                pii_redactions=0,
            )
        )
    await exporter.flush()
    await exporter.flush()
    await exporter.flush()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 5
    assert json.loads(lines[0])["tenant_id"] == "acme"


@pytest.mark.asyncio
async def test_http_exporter_posts_json_batch() -> None:
    captured: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(202)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    exporter = HttpExporter("https://siem.example/ingest", client=client)
    await exporter.send([{"a": 1}, {"b": 2}])
    assert captured == [[{"a": 1}, {"b": 2}]]
    await client.aclose()


@pytest.mark.asyncio
async def test_exporter_drops_when_backend_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    exporter = AuditExporter(HttpExporter("https://siem.example", client=client), batch_size=1)
    exporter.enqueue({"event": "x"})
    assert await exporter.flush() == 0
    stats = exporter.stats()
    assert stats["dropped"] >= 1
    # Gateway must not raise; the buffer is cleared and cooldown engaged.
    assert await exporter.flush() == 0
    await client.aclose()


@pytest.mark.asyncio
async def test_exporter_buffer_is_bounded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    exporter = AuditExporter(HttpExporter("https://siem.example", client=client), max_buffer=3)
    for index in range(10):
        exporter.enqueue({"i": index})
    assert exporter.stats()["buffered"] == 3
    assert exporter.stats()["dropped"] == 7
    await client.aclose()


@pytest.mark.asyncio
async def test_siem_disabled_by_default(app) -> None:  # noqa: ANN001
    assert app.state.exporter.enabled is False
    app.state.exporter.enqueue({"should": "noop"})
    assert app.state.exporter.stats()["buffered"] == 0


@pytest.mark.asyncio
async def test_siem_export_end_to_end(app, client: AsyncClient, upstream, tmp_path) -> None:  # noqa: ANN001
    from app.observability.audit_export import build_exporter

    path = tmp_path / "siem.ndjson"
    app.state.exporter = build_exporter(sink="file", file_path=str(path), batch_size=1)
    services = app.state.services
    services.exporter = app.state.exporter  # noqa: SLF001
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    assert await app.state.exporter.flush() == 1
    record = json.loads(path.read_text().strip())
    assert record["tenant_id"] == "acme"
    assert record["status_code"] == 200
    assert "messages" not in record


# --------------------------------------------------------------------------- #
# Distributed concurrency
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_concurrency_guard_enforces_limit() -> None:
    guard = ConcurrencyGuard(MemoryBackend(), default_limit=2)
    first = await guard.acquire("acme", 2)
    second = await guard.acquire("acme", 2)
    third = await guard.acquire("acme", 2)
    assert first and second
    assert third is None
    await guard.release("acme", first)
    assert await guard.count("acme") == 1
    assert await guard.acquire("acme", 2) is not None


@pytest.mark.asyncio
async def test_concurrency_is_per_tenant() -> None:
    guard = ConcurrencyGuard(MemoryBackend(), default_limit=1)
    assert await guard.acquire("a", 1) is not None
    assert await guard.acquire("b", 1) is not None


@pytest.mark.asyncio
async def test_concurrency_rejects_with_429(app, client: AsyncClient, upstream) -> None:  # noqa: ANN001
    tenant = app.state.tenants.get("acme")
    tenant.max_concurrent_requests = 1
    token = await app.state.concurrency.acquire("acme", 1)
    try:
        response = await client.post(
            "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
        )
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "concurrency_limited"
        assert response.headers["Retry-After"] == "1"
    finally:
        await app.state.concurrency.release("acme", token)


@pytest.mark.asyncio
async def test_concurrency_slot_released_after_stream(app, client: AsyncClient, upstream) -> None:  # noqa: ANN001
    async with client.stream(
        "POST", "/v1/chat/completions", json=chat_payload(stream=True), headers=auth_headers()
    ) as response:
        async for _ in response.aiter_lines():
            pass
    assert await app.state.concurrency.count("acme") == 0


@pytest.mark.asyncio
async def test_stale_entries_are_pruned() -> None:
    guard = ConcurrencyGuard(MemoryBackend(), default_limit=1, timeout_seconds=0)
    import asyncio

    assert await guard.acquire("acme", 1) is not None
    await asyncio.sleep(0.01)
    assert await guard.count("acme") == 0
    assert await guard.acquire("acme", 1) is not None


@pytest.mark.asyncio
async def test_concurrency_count_with_scripting_backend() -> None:
    """Regression: the Redis path returns a list reply, not a bare scalar.

    The in-memory backend hides this class of bug, so emulate the Redis reply
    shape explicitly.
    """

    class ScriptingBackend(MemoryBackend):
        supports_scripting = True
        calls: list[list]

        def __init__(self) -> None:
            super().__init__()
            self.calls = []

        async def eval_script(self, script, keys, args):  # noqa: ANN001
            self.calls.append([script, keys, args])
            if "ZCARD" in script and "ZADD" not in script:
                return [3]  # bare count wrapped in a list, as Redis does
            return [1, 1]

        async def zrem(self, key: str, member: str) -> None:
            return None

    backend = ScriptingBackend()
    guard = ConcurrencyGuard(backend, default_limit=5)
    assert await guard.count("acme") == 3
    token = await guard.acquire("acme", 5)
    assert token is not None
