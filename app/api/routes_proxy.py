"""Chat completion proxy routes: buffered JSON + SSE streaming."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import current_tenant
from app.errors import ErrorCode, GatewayError, bad_request
from app.tenants import TenantConfig

router = APIRouter(tags=["proxy"])

MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB prompt ceiling


async def _read_json(request: Request) -> dict[str, Any]:
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_PAYLOAD_BYTES:
        raise GatewayError(
            413,
            ErrorCode.PAYLOAD_TOO_LARGE,
            f"Request body exceeds {MAX_PAYLOAD_BYTES} bytes.",
        )
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001 - malformed body is a client error
        raise bad_request("Request body must be valid JSON.") from exc
    if not isinstance(payload, dict):
        raise bad_request("Request body must be a JSON object.")
    return payload


@router.post("/v1/chat/completions", summary="Create a chat completion")
async def chat_completions(
    request: Request,
    tenant: TenantConfig = Depends(current_tenant),
) -> Any:
    """Proxy a chat completion.

    Identical request/response shape to OpenAI's endpoint, plus a ``gateway``
    metadata block. Set ``"stream": true`` for SSE.
    """
    services = request.app.state.services
    limiter = request.app.state.rate_limiter
    await limiter.acquire(tenant)
    payload = await _read_json(request)
    stream = bool(payload.get("stream", False))

    context = services.prepare(tenant, payload, stream=stream)
    if stream:
        # Headers that defeat proxy buffering and disable client-side caching.
        return StreamingResponse(
            services.stream(context, route="/v1/chat/completions"),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-Id": request.state.request_id,
            },
        )
    body = await services.complete(context, route="/v1/chat/completions")
    return JSONResponse(
        body,
        headers={
            "X-Request-Id": request.state.request_id,
            "X-PII-Redactions": str(context.report.total),
            "X-Provider": context.provider,
        },
    )


@router.post("/v1/messages", summary="Anthropic-compatible messages endpoint")
async def messages_proxy(
    request: Request,
    tenant: TenantConfig = Depends(current_tenant),
) -> Any:
    """Accept an Anthropic-shaped request and proxy it through the same pipeline."""
    services = request.app.state.services
    limiter = request.app.state.rate_limiter
    await limiter.acquire(tenant)
    payload = await _read_json(request)
    # Normalise Anthropic's ``messages`` + top-level ``system`` into our canonical shape.
    if "model" not in payload:
        raise bad_request("Request must include 'model'.")
    stream = bool(payload.get("stream", False))
    context = services.prepare(tenant, payload, stream=stream)
    if stream:
        return StreamingResponse(
            services.stream(context, route="/v1/messages"),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return JSONResponse(await services.complete(context, route="/v1/messages"))


@router.get("/v1/models", summary="List models the tenant may use")
async def list_models(tenant: TenantConfig = Depends(current_tenant)) -> dict[str, Any]:
    from app.usage import MODEL_RATES

    data = [
        {
            "id": name,
            "object": "model",
            "owned_by": rate.provider,
            "pricing_per_1m": {"input": rate.input, "output": rate.output},
        }
        for name, rate in sorted(MODEL_RATES.items())
        if tenant.model_allowed(name)
    ]
    return {"object": "list", "data": data}
