"""Anthropic Messages API adapter.

Clients speak OpenAI chat-completions; this adapter translates in both
directions. Responses are normalised back into the OpenAI schema so a single
client SDK works across providers.
"""

from __future__ import annotations

from typing import Any

from app.providers.base import (
    CanonicalRequest,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    StreamOutcome,
    normalise_usage,
)
from app.usage import Usage

# OpenAI stop reasons -> Anthropic equivalents for the outbound request.
_STOP_MAP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


class AnthropicAdapter(ProviderAdapter):
    name = "anthropic"

    def __init__(self, *args: Any, version: str = "2023-06-01", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._version = version

    def endpoint(self, request: CanonicalRequest) -> str:
        return self._url("/v1/messages")

    def build_payload(self, request: CanonicalRequest) -> dict[str, Any]:
        _, model = self._split_model(request.model)
        payload = dict(request.payload)
        messages = payload.pop("messages", []) or []

        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                continue
            if role == "tool":
                # Anthropic requires tool results inside a user turn.
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": message.get("tool_call_id", ""),
                                "content": content if isinstance(content, str) else str(content),
                            }
                        ],
                    }
                )
                continue
            converted.append(
                {"role": "assistant" if role == "assistant" else "user", "content": content}
            )

        out: dict[str, Any] = {
            "model": model,
            "messages": converted,
            # Anthropic requires max_tokens.
            "max_tokens": payload.get("max_tokens") or request.max_tokens or 1024,
        }
        if system_parts:
            out["system"] = "\n\n".join(system_parts)
        if payload.get("system") and "system" not in out:
            out["system"] = payload["system"]
        if temperature := payload.get("temperature", request.temperature):
            out["temperature"] = temperature
        if stop := payload.get("stop"):
            mapped = (
                [_STOP_MAP.get(s, s) for s in stop]
                if isinstance(stop, list)
                else [_STOP_MAP.get(stop, stop)]
            )
            out["stop_sequences"] = mapped
        if payload.get("top_p") is not None:
            out["top_p"] = payload["top_p"]
        if request.stream:
            out["stream"] = True
        return out

    def headers(self, credential: str, request: CanonicalRequest) -> dict[str, str]:
        return {
            "x-api-key": credential,
            "anthropic-version": self._version,
            "Content-Type": "application/json",
        }

    def parse_response(self, body: dict[str, Any], model: str) -> ProviderResponse:
        usage = normalise_usage(body.get("usage"))
        content = "".join(
            block.get("text", "")
            for block in body.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )
        normalised = {
            "id": body.get("id"),
            "object": "chat.completion",
            "created": body.get("created"),
            "model": body.get("model") or model,
            "provider": self.name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": _reverse_stop(body.get("stop_reason")),
                }
            ],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            "raw_stop_reason": body.get("stop_reason"),
        }
        return ProviderResponse(
            status_code=200,
            body=normalised,
            usage=usage,
            model=normalised["model"],
            provider=self.name,
        )

    def parse_stream_event(
        self, event_name: str | None, data: dict[str, Any], outcome: StreamOutcome
    ) -> str | None:
        kind = data.get("type") or event_name
        if kind == "error":
            error = data.get("error") or {}
            raise ProviderError(str(error.get("message", "upstream stream error")))
        if kind == "message_start":
            message = data.get("message") or {}
            outcome.model = message.get("model") or outcome.model
            outcome.usage = Usage(
                prompt_tokens=int((message.get("usage") or {}).get("input_tokens") or 0),
                completion_tokens=0,
                cached_tokens=int((message.get("usage") or {}).get("cache_read_input_tokens") or 0),
            )
            return None
        if kind == "content_block_delta":
            delta = data.get("delta") or {}
            text = delta.get("text") if delta.get("type") == "text_delta" else None
            if text:
                outcome.add_text(text)
            return text
        if kind == "message_delta":
            delta = data.get("delta") or {}
            if stop := delta.get("stop_reason"):
                outcome.finish_reason = _reverse_stop(stop)
            if usage := data.get("usage"):
                outcome.usage = Usage(
                    prompt_tokens=outcome.usage.prompt_tokens,
                    completion_tokens=int(usage.get("output_tokens") or 0),
                    cached_tokens=outcome.usage.cached_tokens,
                )
            return None
        if kind == "message_stop":
            outcome.finish_reason = outcome.finish_reason or "stop"
        return None


def _reverse_stop(reason: str | None) -> str | None:
    mapping = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}
    return mapping.get(reason or "", reason)
