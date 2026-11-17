"""OpenAI chat-completions adapter (also serves OpenAI-compatible endpoints)."""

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


class OpenAIAdapter(ProviderAdapter):
    name = "openai"

    def endpoint(self, request: CanonicalRequest) -> str:
        _, model = self._split_model(request.model)
        if "embedding" in model:
            return self._url("/v1/embeddings")
        return self._url("/v1/chat/completions")

    def build_payload(self, request: CanonicalRequest) -> dict[str, Any]:
        _, model = self._split_model(request.model)
        payload = dict(request.payload)
        payload["model"] = model
        if request.stream:
            payload["stream"] = True
            # Ask for usage on the final chunk so cost tracking stays exact.
            payload.setdefault("stream_options", {"include_usage": True})
        return payload

    def headers(self, credential: str, request: CanonicalRequest) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {credential}",
            "Content-Type": "application/json",
        }

    def parse_response(self, body: dict[str, Any], model: str) -> ProviderResponse:
        usage = normalise_usage(body.get("usage"))
        return ProviderResponse(
            status_code=200,
            body=body,
            usage=usage,
            model=body.get("model") or model,
            provider=self.name,
        )

    def parse_stream_event(
        self, event_name: str | None, data: dict[str, Any], outcome: StreamOutcome
    ) -> str | None:
        if "error" in data:
            error = data["error"] or {}
            raise ProviderError(str(error.get("message", "upstream stream error")))
        if usage_raw := data.get("usage"):
            outcome.usage = normalise_usage(usage_raw)
        if data.get("model"):
            outcome.model = data["model"]
        choices = data.get("choices") or []
        if not choices:
            return None
        choice = choices[0]
        if finish := choice.get("finish_reason"):
            outcome.finish_reason = finish
        content = (choice.get("delta") or {}).get("content")
        if content:
            outcome.add_text(content)
        return content


class AzureOpenAIAdapter(OpenAIAdapter):
    """OpenAI-compatible adapter for Azure deployments (api-key header auth)."""

    name = "azure_openai"

    def headers(self, credential: str, request: CanonicalRequest) -> dict[str, str]:
        return {"api-key": credential, "Content-Type": "application/json"}
