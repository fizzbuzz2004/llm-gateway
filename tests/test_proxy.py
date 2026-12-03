"""Proxy routing, governance-in-flight, streaming and resilience tests."""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient

from tests.conftest import ACME_KEY, auth_headers, chat_payload


# --------------------------------------------------------------------------- #
# Buffered proxying
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_openai_routing_and_usage_metadata(client: AsyncClient, upstream) -> None:
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Hello from OpenAI"
    assert body["gateway"]["provider"] == "openai"
    assert body["gateway"]["pii_redactions"] == 0
    assert response.headers["X-Provider"] == "openai"
    assert response.headers["X-Request-Id"]

    # Auth header forwarded from the tenant credential, not the client key.
    sent = upstream.requests[0]
    assert sent.headers["authorization"] == "Bearer sk-openai-test"
    assert sent.url.path == "/v1/chat/completions"


@pytest.mark.asyncio
async def test_pii_is_redacted_before_forwarding(client: AsyncClient, upstream) -> None:
    payload = chat_payload(
        messages=[
            {
                "role": "user",
                "content": "Email jane@acme.de, card 4111 1111 1111 1111, IBAN DE89370400440532013000",
            }
        ]
    )
    response = await client.post("/v1/chat/completions", json=payload, headers=auth_headers())
    assert response.status_code == 200
    assert int(response.headers["X-PII-Redactions"]) >= 3
    forwarded = json.loads(upstream.requests[0].content)
    content = forwarded["messages"][0]["content"]
    assert "jane@acme.de" not in content
    assert "4111" not in content
    assert "DE89370400440532013000" not in content
    assert "[EMAIL_1]" in content


@pytest.mark.asyncio
async def test_tenant_specific_pii_policy(client: AsyncClient, upstream) -> None:
    """globex only redacts emails, so phone numbers pass through."""
    from tests.conftest import GLOBEX_KEY

    payload = chat_payload(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "a@b.com and +49 171 1234567"}],
    )
    response = await client.post(
        "/v1/chat/completions", json=payload, headers=auth_headers(GLOBEX_KEY)
    )
    assert response.status_code == 200
    forwarded = json.loads(upstream.requests[0].content)
    text = forwarded["messages"][0]["content"]
    assert "a@b.com" not in text
    assert "+49 171 1234567" in text


@pytest.mark.asyncio
async def test_anthropic_translation_and_normalisation(client: AsyncClient, upstream) -> None:
    payload = {
        "model": "claude-3-5-sonnet",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
        ],
        "max_tokens": 64,
    }
    response = await client.post("/v1/chat/completions", json=payload, headers=auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Hello from Claude"
    assert body["usage"]["total_tokens"] == 18
    sent = json.loads(upstream.requests[0].content)
    assert sent["system"] == "Be terse."
    assert sent["max_tokens"] == 64
    assert upstream.requests[0].headers["x-api-key"] == "sk-anthropic-test"


@pytest.mark.asyncio
async def test_gemini_translation(client: AsyncClient, upstream) -> None:
    payload = {"model": "gemini-2.0-flash", "messages": [{"role": "user", "content": "Hi"}]}
    response = await client.post("/v1/chat/completions", json=payload, headers=auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Hello from Gemini"
    # Gemini's camelCase usageMetadata counters are normalised, not dropped.
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


@pytest.mark.asyncio
async def test_usage_is_recorded_after_completion(app, client: AsyncClient, upstream) -> None:
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    usage = (await client.get("/v1/usage", headers=auth_headers())).json()
    assert usage["tokens"] == 18
    assert usage["spend_usd"] > 0
    assert usage["remaining_usd"] < usage["budget_usd"]


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
async def _collect_sse(client: AsyncClient, payload: dict, key: str = ACME_KEY) -> list[str]:
    lines: list[str] = []
    async with client.stream(
        "POST", "/v1/chat/completions", json=payload, headers=auth_headers(key)
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line:
                lines.append(line)
    return lines


@pytest.mark.asyncio
async def test_openai_streaming_delivers_incremental_chunks(client: AsyncClient, upstream) -> None:
    lines = await _collect_sse(client, chat_payload(stream=True))
    payloads = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    deltas = [
        p["choices"][0]["delta"].get("content")
        for p in payloads
        if "choices" in p and "delta" in p["choices"][0]
    ]
    assert [d for d in deltas if d] == ["Hel", "lo"]
    assert lines[-1] == "data: [DONE]"
    assert any(line.startswith("event: usage") for line in lines)


@pytest.mark.asyncio
async def test_streaming_sets_anti_buffering_headers(client: AsyncClient, upstream) -> None:
    async with client.stream(
        "POST", "/v1/chat/completions", json=chat_payload(stream=True), headers=auth_headers()
    ) as response:
        assert response.headers["x-accel-buffering"] == "no"
        assert "no-cache" in response.headers["cache-control"]


@pytest.mark.asyncio
async def test_anthropic_streaming_is_normalised(client: AsyncClient, upstream) -> None:
    payload = {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }
    lines = await _collect_sse(client, payload)
    text = "".join(
        json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        for line in lines
        if line.startswith("data: {") and "choices" in json.loads(line[6:])
    )
    assert text == "Hello"


@pytest.mark.asyncio
async def test_streaming_records_usage(app, client: AsyncClient, upstream) -> None:
    await _collect_sse(client, chat_payload(stream=True))
    usage = (await client.get("/v1/usage", headers=auth_headers())).json()
    assert usage["tokens"] == 18


# --------------------------------------------------------------------------- #
# Resilience
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_upstream_5xx_returns_502_envelope(client: AsyncClient, upstream) -> None:
    upstream.fail_with = 500
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    assert response.status_code == 502
    body = response.json()
    assert body["error"]["code"] == "upstream_error"
    # The fallback chain was exhausted; every attempt is reported.
    assert body["error"]["details"]["provider"] in {"openai", "anthropic", "gemini"}
    assert len(body["error"]["details"]["attempts"]) == 3
    # Internal upstream message must not leak.
    assert "boom" not in json.dumps(body)


@pytest.mark.asyncio
async def test_timeout_returns_504(client: AsyncClient, upstream) -> None:
    upstream.raise_timeout = True
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    assert response.status_code in {502, 504}
    assert response.json()["error"]["code"] in {"upstream_timeout", "upstream_error"}


@pytest.mark.asyncio
async def test_circuit_breaker_opens_after_failures(app, client: AsyncClient, upstream) -> None:
    upstream.fail_with = 500
    tenant = app.state.tenants.get("acme")
    tenant.provider_preference = ["openai"]  # no fallback, isolate the breaker
    for _ in range(3):
        await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    breaker = app.state.breakers.get("acme", "openai")
    assert breaker.state.value == "open"
    snapshot = (await client.get("/admin/breakers")).json()
    assert snapshot["breakers"]["acme:openai"]["state"] in {"open", "half_open"}


@pytest.mark.asyncio
async def test_fallback_to_secondary_provider(app, client: AsyncClient, upstream) -> None:
    """OpenAI down → request served by Anthropic via the fallback chain."""
    import httpx

    def dispatch(request: httpx.Request) -> httpx.Response:
        upstream.requests.append(request)
        if "openai" in str(request.url) or request.url.path.startswith("/v1/chat"):
            return httpx.Response(503, json={"error": {"message": "down"}})
        return upstream._handler(request)

    app.state.http_client._transport = httpx.MockTransport(dispatch)  # noqa: SLF001
    response = await client.post(
        "/v1/chat/completions", json=chat_payload(), headers=auth_headers()
    )
    assert response.status_code == 200
    assert response.json()["gateway"]["provider"] == "anthropic"


@pytest.mark.asyncio
async def test_budget_released_on_upstream_failure(app, client: AsyncClient, upstream) -> None:
    upstream.fail_with = 500
    before = (await client.get("/v1/usage", headers=auth_headers())).json()["spend_usd"]
    await client.post("/v1/chat/completions", json=chat_payload(), headers=auth_headers())
    after = (await client.get("/v1/usage", headers=auth_headers())).json()["spend_usd"]
    assert after == pytest.approx(before, abs=1e-9)


@pytest.mark.asyncio
async def test_malformed_body_returns_400(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        content=b"{not json",
        headers={**auth_headers(), "content-type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


@pytest.mark.asyncio
async def test_missing_model_returns_400(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers=auth_headers(),
    )
    assert response.status_code == 400
