"""Provider abstraction.

An adapter turns a *canonical* gateway request into a provider-specific HTTP call
and normalises the response back. The canonical shape is OpenAI-compatible chat
completions because it is the de-facto interchange format.

Normalised streaming emits gateway-native SSE frames:

* ``event: delta``  — ``{"id","model","delta":{"content":...}}``
* ``event: usage``  — ``{"usage":{...},"cost_usd":...}`` (final frame)
* ``event: error``  — sanitised error object
* ``data: [DONE]``  — terminator

This keeps provider specifics (Anthropic event names, Gemini JSON arrays) out of
client SDKs while preserving token-by-token delivery.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.usage import Usage


@dataclass(slots=True)
class CanonicalRequest:
    """Validated, PII-scrubbed request handed to a provider adapter."""

    model: str
    payload: dict[str, Any]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def message_text(self) -> str:
        """Concatenated prompt text, used for token estimation only."""
        pieces: list[str] = []
        for message in self.payload.get("messages", []):
            content = message.get("content")
            if isinstance(content, str):
                pieces.append(content)
            elif isinstance(content, list):
                pieces.extend(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("text"), str)
                )
        system = self.payload.get("system")
        if isinstance(system, str):
            pieces.append(system)
        return "\n".join(pieces)


@dataclass(slots=True)
class ProviderResponse:
    """Non-streaming upstream result, already normalised."""

    status_code: int
    body: dict[str, Any]
    usage: Usage
    model: str
    provider: str
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class StreamOutcome:
    """Mutable accumulator filled while a stream is consumed."""

    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str | None = None
    content_parts: list[str] = field(default_factory=list)
    frames: int = 0

    def add_text(self, text: str) -> None:
        if text:
            self.content_parts.append(text)

    @property
    def text(self) -> str:
        return "".join(self.content_parts)


class ProviderError(Exception):
    """Raised by adapters for upstream protocol/HTTP problems."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class ProviderAdapter(ABC):
    """Base class for upstream LLM adapters."""

    name: str = "base"

    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _split_model(model: str) -> tuple[str, str]:
        """Allow ``provider/model`` prefixes and return (provider, model)."""
        if "/" in model:
            prefix, _, rest = model.partition("/")
            if prefix in {"openai", "anthropic", "gemini"}:
                return prefix, rest
        return "", model

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    @abstractmethod
    def endpoint(self, request: CanonicalRequest) -> str:
        """Return the absolute upstream URL."""

    @abstractmethod
    def build_payload(self, request: CanonicalRequest) -> dict[str, Any]:
        """Translate the canonical payload into the provider wire format."""

    @abstractmethod
    def headers(self, credential: str, request: CanonicalRequest) -> dict[str, str]:
        """Return provider authentication and content headers."""

    @abstractmethod
    def parse_response(self, body: dict[str, Any], model: str) -> ProviderResponse:
        """Normalise a non-streaming provider body."""

    @abstractmethod
    def parse_stream_event(
        self, event_name: str | None, data: dict[str, Any], outcome: StreamOutcome
    ) -> str | None:
        """Consume one SSE event; return text delta to forward, if any."""

    # -- shared behaviour --------------------------------------------------
    async def complete(self, request: CanonicalRequest, credential: str) -> ProviderResponse:
        try:
            response = await self._client.post(
                self.endpoint(request),
                json=self.build_payload(request),
                headers=self.headers(credential, request),
            )
        except httpx.TimeoutException as exc:
            raise ProviderError("upstream timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"upstream transport error: {exc.__class__.__name__}") from exc

        if response.status_code >= 400:
            raise ProviderError(
                f"upstream status {response.status_code}",
                status=response.status_code,
                retryable=response.status_code >= 500 or response.status_code == 429,
            )
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError("upstream returned non-JSON body") from exc
        return self.parse_response(body, request.model)

    def stream(
        self, request: CanonicalRequest, credential: str
    ) -> AsyncIterator[tuple[str | None, str | None]]:
        """Open a streaming connection.

        Yields ``(event_name, text_delta)`` pairs. Once the iterator is exhausted,
        :attr:`last_outcome` holds the accumulated usage and finish reason.
        """
        return self._sse_stream(request, credential)

    async def _sse_stream(
        self, request: CanonicalRequest, credential: str
    ) -> AsyncIterator[tuple[str | None, str | None]]:
        """Shared SSE plumbing: open stream, decode frames, delegate parsing.

        Usage accounting lands on ``self._active_outcome`` so the caller can read it
        after the iterator finishes.
        """
        from app.providers.sse import iter_sse

        outcome = StreamOutcome(model=request.model)
        self._active_outcome = outcome
        headers = dict(self.headers(credential, request))
        headers["Accept"] = "text/event-stream"
        try:
            async with self._client.stream(
                "POST",
                self.endpoint(request),
                json=self.build_payload(request),
                headers=headers,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise ProviderError(
                        f"upstream status {response.status_code}",
                        status=response.status_code,
                        retryable=response.status_code >= 500 or response.status_code == 429,
                    )
                async for event in iter_sse(response.aiter_bytes()):
                    if event.is_done:
                        continue
                    if not event.data.strip():
                        continue
                    try:
                        data = json.loads(event.data)
                    except json.JSONDecodeError:
                        continue
                    outcome.frames += 1
                    delta = self.parse_stream_event(event.event, data, outcome)
                    yield event.event, delta
        except httpx.TimeoutException as exc:
            raise ProviderError("upstream timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"upstream transport error: {exc.__class__.__name__}") from exc

    @property
    def last_outcome(self) -> StreamOutcome | None:
        return getattr(self, "_active_outcome", None)


def normalise_usage(raw: dict[str, Any] | None) -> Usage:
    """Extract token usage from OpenAI/Anthropic/Gemini usage shapes."""
    if not raw:
        return Usage()
    # OpenAI/Anthropic use snake_case; Gemini's `usageMetadata` uses camelCase.
    prompt = raw.get("prompt_tokens") or raw.get("input_tokens") or raw.get("promptTokenCount") or 0
    completion = (
        raw.get("completion_tokens")
        or raw.get("output_tokens")
        or raw.get("candidatesTokenCount")
        or 0
    )
    cached = 0
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    if isinstance(details, dict):
        cached = details.get("cached_tokens") or 0
    if not cached:
        cached = raw.get("cache_read_input_tokens") or raw.get("cachedContentTokenCount") or 0
    return Usage(
        prompt_tokens=int(prompt or 0),
        completion_tokens=int(completion or 0),
        cached_tokens=int(cached or 0),
    )
