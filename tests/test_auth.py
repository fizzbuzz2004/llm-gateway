"""Authentication, tenancy isolation and rate-limiting tests."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.conftest import ACME_KEY, GLOBEX_KEY, TINY_KEY, auth_headers, chat_payload


@pytest.mark.asyncio
async def test_missing_key_is_rejected(client: AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=chat_payload())
    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "unauthenticated"
    assert "request_id" in body["error"]


@pytest.mark.asyncio
async def test_invalid_key_is_rejected(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers("wrong-key")
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_bearer_token_accepted(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(),
        headers={"Authorization": f"Bearer {ACME_KEY}"},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from OpenAI"


@pytest.mark.asyncio
async def test_query_string_key_is_not_accepted(client: AsyncClient) -> None:
    response = await client.post(f"/v1/chat/completions?api_key={ACME_KEY}", json=chat_payload())
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_model_policy_is_enforced_per_tenant(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(model="gpt-4o"),
        headers=auth_headers(GLOBEX_KEY),
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "model_not_allowed"


@pytest.mark.asyncio
async def test_tenant_isolation_of_usage(client: AsyncClient, upstream) -> None:
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers(ACME_KEY))
    acme = await client.get("/v1/usage", headers=auth_headers(ACME_KEY))
    globex = await client.get("/v1/usage", headers=auth_headers(GLOBEX_KEY))
    assert acme.json()["tenant_id"] == "acme"
    assert acme.json()["tokens"] > 0
    assert globex.json()["tenant_id"] == "globex"
    assert globex.json()["tokens"] == 0


@pytest.mark.asyncio
async def test_rate_limit_returns_429_with_retry_after(app, client: AsyncClient, upstream) -> None:
    tenant = app.state.tenants.get("acme")
    tenant.rate_per_second = 0.001
    tenant.burst = 1
    first = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers(ACME_KEY)
    )
    second = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers(ACME_KEY)
    )
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limited"
    assert int(second.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_budget_exhaustion_returns_402(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(model="gpt-4o-mini"),
        headers=auth_headers(TINY_KEY),
    )
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exceeded"
    # No upstream call should have been made.
    assert upstream.requests == []


@pytest.mark.asyncio
async def test_models_listing_is_filtered(client: AsyncClient) -> None:
    response = await client.get("/v1/models", headers=auth_headers(GLOBEX_KEY))
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["data"]}
    assert ids and all(model.startswith("claude") for model in ids)


@pytest.mark.asyncio
async def test_health_endpoints(client: AsyncClient) -> None:
    assert (await client.get("/healthz")).json()["status"] == "ok"
    assert (await client.get("/readyz")).json()["ready"] is True
