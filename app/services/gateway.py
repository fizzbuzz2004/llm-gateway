"""The proxy core: governance → budget → routing → resilience → accounting.

This is the only place where the request lifecycle is orchestrated, which keeps
route handlers thin and makes ordering guarantees explicit:

    auth → rate limit → validate → PII scrub → budget reserve → provider call
         → settle + audit (in ``finally`` so *every* path is accounted for)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.errors import ErrorCode, GatewayError, upstream_error
from app.governance.pii import RedactionReport, build_engine
from app.governance.scrubber import scrub_chat_payload
from app.logging_config import audit, get_logger
from app.providers.base import CanonicalRequest, ProviderError, ProviderResponse
from app.providers.registry import ProviderRegistry, ProviderRoute
from app.providers.sse import format_sse
from app.resilience.circuit_breaker import BreakerRegistry
from app.services.budget import BudgetLedger, Reservation
from app.tenants import TenantConfig
from app.usage import Usage, compute_cost_usd, estimate_tokens

logger = get_logger(__name__)

#: Default completion allowance when the client omits ``max_tokens``.
DEFAULT_MAX_TOKENS = 512


def json_dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


@dataclass(slots=True)
class ProxyContext:
    """Per-request state produced by the governance pipeline."""

    tenant: TenantConfig
    request: CanonicalRequest
    report: RedactionReport
    provider: str = ""
    model: str = ""
    reservation: Reservation | None = None
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    streaming: bool = False
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    def meta(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "tenant": self.tenant.id,
            "pii_redactions": self.report.total,
            "pii_categories": sorted(self.report.counts),
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 2),
        }


class GatewayService:
    """Request orchestrator shared by all workers (stateless)."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ProviderRegistry,
        ledger: BudgetLedger,
        breakers: BreakerRegistry,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.ledger = ledger
        self.breakers = breakers
        self._default_engine = build_engine(
            salt=settings.pii_salt,
            policy_file=str(settings.pii_policy_file) if settings.pii_policy_file else None,
        )

    # ---------------------------------------------------------------- prepare
    def _validate_model(self, tenant: TenantConfig, model: str) -> None:
        if not model:
            raise GatewayError(400, ErrorCode.BAD_REQUEST, "Request must include a 'model'.")
        if not tenant.model_allowed(model):
            raise GatewayError(
                403,
                ErrorCode.MODEL_NOT_ALLOWED,
                f"Tenant '{tenant.id}' is not allowed to use model '{model}'.",
                details={"model": model},
            )

    def _engine_for(self, tenant: TenantConfig):
        if not tenant.pii_categories:
            return self._default_engine
        return build_engine(
            categories=tenant.pii_categories,
            policy_file=str(self.settings.pii_policy_file)
            if self.settings.pii_policy_file
            else None,
            salt=self.settings.pii_salt,
        )

    def prepare(
        self, tenant: TenantConfig, payload: dict[str, Any], *, stream: bool
    ) -> ProxyContext:
        """Validate, scrub PII and snapshot the request (no I/O)."""
        model = str(payload.get("model") or "").strip()
        self._validate_model(tenant, model)

        report = RedactionReport()
        scrubbed = payload
        if self.settings.pii_redaction_enabled and tenant.pii_redaction is not False:
            engine = self._engine_for(tenant)
            engine.reset()
            result = scrub_chat_payload(payload, engine)
            scrubbed, report = result.payload, result.report
            if report.total and self.settings.pii_block_instead_of_redact:
                raise GatewayError(
                    422,
                    ErrorCode.PII_BLOCKED,
                    "Request rejected: prompt contains prohibited personal data.",
                    details={"categories": sorted(report.counts)},
                )

        canonical = CanonicalRequest(
            model=model,
            payload=scrubbed,
            stream=stream,
            temperature=scrubbed.get("temperature"),
            max_tokens=scrubbed.get("max_tokens"),
        )
        return ProxyContext(
            tenant=tenant,
            request=canonical,
            report=report,
            model=model,
            streaming=stream,
            started_at=time.perf_counter(),
        )

    def _estimate(self, context: ProxyContext) -> tuple[int, float]:
        """Return (estimated tokens, estimated cost) for the budget hold."""
        prompt = estimate_tokens(context.request.message_text())
        completion = int(context.request.payload.get("max_tokens") or DEFAULT_MAX_TOKENS)
        tokens = prompt + completion
        cost = compute_cost_usd(
            context.request.model,
            Usage(prompt_tokens=prompt, completion_tokens=completion),
        )
        return tokens, cost

    async def reserve_budget(self, context: ProxyContext) -> None:
        tokens, cost = self._estimate(context)
        context.reservation = await self.ledger.reserve(context.tenant, cost, tokens)

    def _routes(self, context: ProxyContext) -> list[ProviderRoute]:
        routes = self.registry.resolve(context.tenant, context.request.model)
        if not routes:
            raise GatewayError(
                403,
                ErrorCode.FORBIDDEN,
                "No upstream credential is configured for this tenant/model.",
                details={"model": context.request.model},
            )
        return routes

    # ------------------------------------------------------------ non-stream
    async def complete(self, context: ProxyContext, route: str) -> dict[str, Any]:
        routes = self._routes(context)
        await self.reserve_budget(context)
        context.streaming = False
        try:
            response, used = await self._call_with_fallback(context, routes, stream=False)
            context.provider = used.provider
            context.model = response.model or used.model
            context.usage = response.usage
            context.cost_usd = compute_cost_usd(context.model, response.usage)
            await self.ledger.settle(
                context.reservation,
                actual_cost=context.cost_usd,
                actual_tokens=response.usage.total_tokens,
            )
            self._audit(context, route=route, status=200)
            body = dict(response.body)
            body["gateway"] = context.meta()
            return body
        except GatewayError as exc:
            await self.ledger.release(context.reservation)
            self._audit(context, route=route, status=exc.status_code, outcome=exc.code)
            raise
        except ProviderError as exc:
            await self.ledger.release(context.reservation)
            self._audit(context, route=route, status=502, outcome="upstream_error")
            raise upstream_error(context.provider, exc.status) from exc

    async def _call_with_fallback(
        self, context: ProxyContext, routes: list[ProviderRoute], *, stream: bool
    ) -> tuple[ProviderResponse, ProviderRoute]:
        """Try each provider route with retries, then fall back to the next."""
        attempts: list[str] = []
        last_error: GatewayError | None = None
        for route in routes:
            breaker = self.breakers.get(context.tenant.id, route.provider)
            if not breaker.allow_request():
                attempts.append(f"{route.provider}:circuit_open")
                last_error = GatewayError(
                    503,
                    ErrorCode.CIRCUIT_OPEN,
                    "Provider temporarily unavailable (circuit open).",
                    retry_after=breaker.retry_after(),
                    details={"provider": route.provider},
                )
                continue
            adapter = self.registry.adapter(route.provider)
            request = CanonicalRequest(
                model=route.model,
                payload={**context.request.payload, "model": route.model},
                stream=stream,
                temperature=context.request.temperature,
                max_tokens=context.request.max_tokens,
            )
            for attempt in range(self.settings.max_retries + 1):
                try:
                    response = await asyncio.wait_for(
                        adapter.complete(request, route.credential),
                        timeout=self.settings.request_timeout_seconds,
                    )
                    breaker.record_success()
                    context.provider = route.provider
                    return response, route
                except TimeoutError:
                    breaker.record_failure()
                    attempts.append(f"{route.provider}:timeout")
                    last_error = GatewayError(
                        504,
                        ErrorCode.UPSTREAM_TIMEOUT,
                        f"Upstream provider '{route.provider}' timed out.",
                        details={"provider": route.provider},
                    )
                except ProviderError as exc:
                    if exc.status is not None and 400 <= exc.status < 500 and exc.status != 429:
                        breaker.record_ignored()
                        raise GatewayError(
                            502,
                            ErrorCode.UPSTREAM_ERROR,
                            f"Upstream '{route.provider}' rejected the request.",
                            details={
                                "provider": route.provider,
                                "upstream_status": exc.status,
                            },
                        ) from exc
                    breaker.record_failure()
                    attempts.append(f"{route.provider}:{exc.status or 'transport'}")
                    last_error = GatewayError(
                        502,
                        ErrorCode.UPSTREAM_ERROR,
                        f"Upstream provider '{route.provider}' failed.",
                        details={"provider": route.provider},
                    )
                if attempt < self.settings.max_retries:
                    await asyncio.sleep(self.settings.retry_backoff_seconds * (2**attempt))
            logger.warning(
                "provider_attempts_failed",
                extra={"provider": route.provider, "attempts": attempts},
            )
        if last_error is not None:
            last_error.details.setdefault("attempts", attempts)
            raise last_error
        raise GatewayError(
            503, ErrorCode.UPSTREAM_UNAVAILABLE, "No upstream provider is currently available."
        )

    # ---------------------------------------------------------------- stream
    async def stream(self, context: ProxyContext, route: str) -> AsyncIterator[str]:
        """Proxy an SSE stream as normalised gateway frames."""
        routes = self._routes(context)
        await self.reserve_budget(context)
        context.streaming = True

        selected: ProviderRoute | None = None
        for candidate in routes:
            if self.breakers.get(context.tenant.id, candidate.provider).allow_request():
                selected = candidate
                break
        if selected is None:
            await self.ledger.release(context.reservation)
            raise GatewayError(
                503,
                ErrorCode.CIRCUIT_OPEN,
                "All upstream providers are temporarily unavailable.",
            )

        context.provider = selected.provider
        context.model = selected.model
        breaker = self.breakers.get(context.tenant.id, selected.provider)
        adapter = self.registry.adapter(selected.provider)
        request = CanonicalRequest(
            model=selected.model,
            payload={**context.request.payload, "model": selected.model},
            stream=True,
            temperature=context.request.temperature,
            max_tokens=context.request.max_tokens,
        )

        # Role frame so clients can render immediately.
        yield format_sse(
            json_dumps(
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion.chunk",
                    "model": context.model,
                    "provider": selected.provider,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
            ),
            event="delta",
        )

        failure: GatewayError | None = None
        try:
            async for _event, delta in adapter.stream(request, selected.credential):
                if not delta:
                    continue
                yield format_sse(
                    json_dumps(
                        {
                            "object": "chat.completion.chunk",
                            "model": context.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    ),
                    event="delta",
                )
            outcome = adapter.last_outcome
            usage = outcome.usage if outcome else Usage()
            if usage.total_tokens == 0:
                # Provider omitted streaming usage — fall back to estimation.
                prompt = estimate_tokens(context.request.message_text())
                usage = Usage(
                    prompt_tokens=prompt,
                    completion_tokens=estimate_tokens(outcome.text if outcome else ""),
                )
            context.usage = usage
            context.cost_usd = compute_cost_usd(context.model, usage)
            breaker.record_success()
            await self.ledger.settle(
                context.reservation,
                actual_cost=context.cost_usd,
                actual_tokens=usage.total_tokens,
            )
            yield format_sse(
                json_dumps(
                    {
                        "object": "chat.completion.chunk",
                        "model": context.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": (outcome.finish_reason if outcome else None)
                                or "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens,
                        },
                        "cost_usd": round(context.cost_usd, 8),
                        "gateway": context.meta(),
                    }
                ),
                event="usage",
            )
            yield "data: [DONE]\n\n"
        except ProviderError as exc:
            breaker.record_failure()
            await self.ledger.release(context.reservation)
            failure = upstream_error(selected.provider, exc.status)
            yield format_sse(json_dumps(failure.to_payload()), event="error")
            yield "data: [DONE]\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            # Client hung up mid-stream: refund the hold but keep the audit line.
            await self.ledger.release(context.reservation)
            self._audit(context, route=route, status=499, outcome="client_disconnect")
            raise
        finally:
            if failure is None:
                self._audit(context, route=route, status=200)

    # ---------------------------------------------------------------- helpers
    def _audit(
        self,
        context: ProxyContext,
        *,
        route: str,
        status: int,
        outcome: str = "ok",
    ) -> None:
        audit(
            logger,
            tenant_id=context.tenant.id,
            model=context.model,
            provider=context.provider,
            status_code=status,
            latency_ms=context.latency_ms,
            prompt_tokens=context.usage.prompt_tokens,
            completion_tokens=context.usage.completion_tokens,
            total_tokens=context.usage.total_tokens,
            cost_usd=context.cost_usd,
            streaming=context.streaming,
            route=route,
            pii_redactions=context.report.total,
            outcome=outcome,
        )
