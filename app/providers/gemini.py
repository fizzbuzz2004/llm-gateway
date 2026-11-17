"""Google Gemini (generateContent / streamGenerateContent) adapter.

Gemini uses ``contents`` + ``parts`` and puts the key in a query parameter.
Streaming returns newline-delimited JSON (an SSE-like array stream), which the
shared SSE parser tolerates because Gemini emits ``data: {...}`` frames when
``alt=sse`` is requested. We force ``alt=sse`` for clean streaming.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from app.providers.base import (
    CanonicalRequest,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    StreamOutcome,
    normalise_usage,
)


class GeminiAdapter(ProviderAdapter):
    name = "gemini"

    def endpoint(self, request: CanonicalRequest) -> str:
        _, model = self._split_model(request.model)
        model = model.removeprefix("models/")
        action = "streamGenerateContent" if request.stream else "generateContent"
        # alt=sse is appended in headers/build via query string below.
        return self._url(
            f"/v1beta/models/{quote(model, safe='')}:{action}?alt=sse"
            if request.stream
            else f"/v1beta/models/{quote(model, safe='')}:{action}"
        )

    def build_payload(self, request: CanonicalRequest) -> dict[str, Any]:
        payload = dict(request.payload)
        messages = payload.pop("messages", []) or []
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            text = content if isinstance(content, str) else _flatten_blocks(content)
            if role == "system":
                system_parts.append(text)
                continue
            contents.append(
                {"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]}
            )
        if isinstance(payload.get("system"), str):
            system_parts.append(payload["system"])

        out: dict[str, Any] = {"contents": contents}
        if system_parts:
            out["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        generation: dict[str, Any] = {}
        if (temperature := payload.get("temperature", request.temperature)) is not None:
            generation["temperature"] = temperature
        max_tokens = payload.get("max_tokens", request.max_tokens)
        if max_tokens:
            generation["maxOutputTokens"] = max_tokens
        if payload.get("top_p") is not None:
            generation["topP"] = payload["top_p"]
        if stops := payload.get("stop"):
            generation["stopSequences"] = stops if isinstance(stops, list) else [stops]
        if generation:
            out["generationConfig"] = generation
        return out

    def headers(self, credential: str, request: CanonicalRequest) -> dict[str, str]:
        return {
            "x-goog-api-key": credential,
            "Content-Type": "application/json",
        }

    def parse_response(self, body: dict[str, Any], model: str) -> ProviderResponse:
        if error := body.get("error"):
            raise ProviderError(str(error.get("message", "gemini error")))
        usage = normalise_usage(body.get("usageMetadata"))
        candidates = body.get("candidates") or []
        text = ""
        finish = None
        if candidates:
            candidate = candidates[0]
            finish = _map_finish(candidate.get("finishReason"))
            text = _flatten_parts((candidate.get("content") or {}).get("parts") or [])
        normalised = {
            "id": body.get("responseId"),
            "object": "chat.completion",
            "model": body.get("modelVersion") or model,
            "provider": self.name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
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
        if error := data.get("error"):
            raise ProviderError(str(error.get("message", "gemini stream error")))
        if usage_raw := data.get("usageMetadata"):
            outcome.usage = normalise_usage(usage_raw)
        if model := data.get("modelVersion"):
            outcome.model = model
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        candidate = candidates[0]
        if finish := candidate.get("finishReason"):
            outcome.finish_reason = _map_finish(finish)
        text = _flatten_parts((candidate.get("content") or {}).get("parts") or [])
        if text:
            outcome.add_text(text)
        return text or None


def _flatten_blocks(content: Any) -> str:
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return str(content or "")


def _flatten_parts(parts: list[Any]) -> str:
    return "".join(part.get("text", "") for part in parts if isinstance(part, dict))


def _map_finish(reason: str | None) -> str | None:
    mapping = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter"}
    return mapping.get(reason or "", (reason or "").lower() or None)
