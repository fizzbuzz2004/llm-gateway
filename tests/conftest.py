"""Shared test fixtures: isolated app instance + mock upstream providers."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.tenants import hash_api_key

ACME_KEY = "test-acme-key"
GLOBEX_KEY = "test-globex-key"
TINY_KEY = "test-tiny-key"
JUNIOR_KEY = "test-junior-key"


def _write_catalogue(path: Path) -> Path:
    catalogue = {
        "tenants": [
            {
                "id": "acme",
                "name": "Acme Test",
                "key_hash": hash_api_key(ACME_KEY),
                "allowed_models": ["gpt-4o*", "claude-*", "gemini-*"],
                "monthly_budget_usd": 10.0,
                "rate_per_second": 1000,
                "burst": 1000,
                "provider_preference": ["openai", "anthropic", "gemini"],
                "credentials": {
                    "openai": {"api_key": "sk-openai-test"},
                    "anthropic": {"api_key": "sk-anthropic-test"},
                    "gemini": {"api_key": "gemini-test"},
                },
            },
            {
                "id": "globex",
                "name": "Globex Test",
                "key_hash": hash_api_key(GLOBEX_KEY),
                "allowed_models": ["claude-*"],
                "monthly_budget_usd": 10.0,
                "pii_categories": ["email"],
                "provider_preference": ["anthropic"],
                "credentials": {"anthropic": {"api_key": "sk-anthropic-test"}},
            },
            {
                "id": "junior",
                "name": "Junior Dev (RBAC restricted)",
                "key_hash": hash_api_key(JUNIOR_KEY),
                "allowed_models": ["*"],
                "max_model_tier": "cheap",
                "denied_models": ["claude-opus-*"],
                "monthly_budget_usd": 10.0,
                "guardrails": "strict",
                "credentials": {
                    "openai": {"api_key": "sk-openai-test"},
                    "anthropic": {"api_key": "sk-anthropic-test"},
                },
            },
            {
                "id": "tiny",
                "name": "Tiny Budget",
                "key_hash": hash_api_key(TINY_KEY),
                "allowed_models": ["gpt-4o-mini"],
                "monthly_budget_usd": 0.0,
                "credentials": {"openai": {"api_key": "sk-openai-test"}},
            },
        ]
    }
    path.write_text(json.dumps(catalogue), encoding="utf-8")
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    catalogue = _write_catalogue(tmp_path / "tenants.json")
    # ``_env_file=None`` isolates tests from a developer's local .env so results
    # do not depend on ambient configuration.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        tenants_file=catalogue,
        redis_url=None,
        environment="test",
        rate_limit_enabled=True,
        pii_salt="test-salt",
        request_timeout_seconds=5.0,
        breaker_failure_threshold=2,
        breaker_recovery_seconds=0.2,
        max_retries=0,
        cache_enabled=True,
        guardrails_enabled=True,
        guardrails_default_profile="balanced",
        siem_sink="none",
        metrics_enabled=True,
        default_max_concurrent_requests=64,
        admin_api_key=None,
    )


@pytest.fixture
async def app(settings: Settings):
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://gateway.test") as ac:
        yield ac


class MockUpstream:
    """Programmable stand-in for OpenAI/Anthropic/Gemini.

    Installed by replacing the shared ``httpx.AsyncClient`` with one bound to a
    ``MockTransport``, so the real adapter and SSE code paths are exercised.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail_with: int | None = None
        self.raise_timeout = False
        self.stream_chunks: list[bytes] = []
        self.usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}

    def install(self, app) -> None:  # noqa: ANN001 - test helper
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._handler))
        old = app.state.http_client
        app.state.http_client = client
        app.state.registry._adapters["openai"]._client = client  # noqa: SLF001
        app.state.registry._adapters["anthropic"]._client = client  # noqa: SLF001
        app.state.registry._adapters["gemini"]._client = client  # noqa: SLF001
        app.state._old_http_client = old
        return self

    def _handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.raise_timeout:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"error": {"message": "boom"}})

        body = json.loads(request.content or b"{}")
        path = request.url.path
        if "anthropic" in str(request.url.host) or path.endswith("/v1/messages"):
            if body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=self._anthropic_stream(),
                )
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "model": body.get("model", "claude-3-5-sonnet"),
                    "content": [{"type": "text", "text": "Hello from Claude"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 11, "output_tokens": 7},
                },
            )
        if "generativelanguage" in str(request.url.host):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Hello from Gemini"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 11,
                        "candidatesTokenCount": 7,
                        "totalTokenCount": 18,
                    },
                    "modelVersion": body.get("model", "gemini-2.0-flash"),
                },
            )
        # OpenAI
        if body.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=self._openai_stream()
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": body.get("model", "gpt-4o"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from OpenAI"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": self.usage,
            },
        )

    def _openai_stream(self) -> bytes:
        if self.stream_chunks:
            return b"".join(self.stream_chunks)
        frames = [
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": self.usage},
        ]
        out = b"".join(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames)
        return out + b"data: [DONE]\n\n"

    def _anthropic_stream(self) -> bytes:
        frames = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {"model": "claude-3-5-sonnet", "usage": {"input_tokens": 11}},
                },
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
            ),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 7},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return b"".join(
            f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in frames
        )


@pytest.fixture
def upstream(app) -> MockUpstream:
    return MockUpstream().install(app)


def auth_headers(key: str = ACME_KEY) -> dict[str, str]:
    return {"X-Gateway-API-Key": key}


def chat_payload(**overrides) -> dict:
    payload = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Say hello."}],
    }
    payload.update(overrides)
    return payload
