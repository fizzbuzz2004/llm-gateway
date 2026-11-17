"""The proxy core: governance → guardrails → cache → budget → providers → audit.

Ordering is a security contract, not an implementation detail:

    auth → rate limit → concurrency → RBAC → guardrails → PII scrub
         → cache lookup → budget reserve → provider call (traced)
         → settle → cache store → metrics + audit (+ SIEM export)

Guardrails run *before* PII scrubbing so injection patterns are matched on the
original text (masking can destroy the signal), while PII scrubbing still runs
before anything leaves the network boundary. Cache lookups happen after scrubbing
so poisoned/blocked prompts never reach the cache, and keys are built from the
scrubbed payload so identical redacted prompts still hit.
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
from app.observability.audit_export import AuditExporter, AuditRecord
from app.observability.latency import get_latency_tracker
from app.observability.metrics import Metrics
from app.observability.tracing import current_trace_id, span
from app.providers.base import CanonicalRequest, ProviderError, ProviderResponse
from app.providers.registry import ProviderRegistry, ProviderRoute
from app.providers.sse import format_sse
from app.resilience.circuit_breaker import BreakerRegistry
from app.security.guardrails import (
    GuardrailEngine,
    GuardrailPolicy,
    GuardrailResult,
    extract_prompt_text,
)
from app.security.rbac import ModelAccessController
from app.security.secrets import SecretManager, SecretRef
from app.services.budget import BudgetLedger, Reservation
from app.services.cache import SemanticCache, resolve_cache_settings
from app.services.concurrency import ConcurrencyGuard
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
    cache_hit: bool = False
    cache_kind: str = "miss"
    guardrails: GuardrailResult | None = None
    concurrency_token: str | None = None
    request_id: str = ""
    started_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_at is None:
            return None
        return (self.first_token_at - self.started_at) * 1000

    def meta(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "tenant": self.tenant.id,
            "pii_redactions": self.report.total,
            "pii_categories": sorted(self.report.counts),
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 2),
            "cache": {"hit": self.cache_hit, "kind": self.cache_kind},
            "request_id": self.request_id,
        }
        if trace_id := current_trace_id():
            payload["trace_id"] = trace_id
        if self.guardrails is not None and self.guardrails.flagged:
            payload["guardrails"] = {
                "flagged": True,
                "categories": sorted({str(f.category) for f in self.guardrails.findings}),
            }
        if self.ttft_ms is not None:
            payload["ttft_ms"] = round(self.ttft_ms, 2)
        return payload


class GatewayService:
    """Request orchestrator shared by all replicas (stateless)."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ProviderRegistry,
        ledger: BudgetLedger,
        breakers: BreakerRegistry,
        metrics: Metrics,
        cache: SemanticCache | None = None,
        guardrails: GuardrailEngine | None = None,
        secrets: SecretManager | None = None,
        exporter: AuditExporter | None = None,
        concurrency: ConcurrencyGuard | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.ledger = ledger
        self.breakers = breakers
        self.metrics = metrics
        self.cache = cache
        self.guardrails = guardrails or GuardrailEngine()
        self.secrets = secrets
        self.exporter = exporter
        self.concurrency = concurrency
        self.latency = get_latency_tracker()
        self._default_engine = build_engine(
            salt=settings.pii_salt,
            policy_file=str(settings.pii_policy_file) if settings.pii_policy_file else None,
        )

    # ---------------------------------------------------------------- prepare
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

    def guardrail_policy(self, tenant: TenantConfig) -> GuardrailPolicy:
        raw = tenant.guardrails
        if raw is None and self.settings.guardrails_default_profile:
            raw = self.settings.guardrails_default_profile
        return GuardrailPolicy.from_config(raw)

    def prepare(
        self, tenant: TenantConfig, payload: dict[str, Any], *, stream: bool
    ) -> ProxyContext:
        """Validate, authorise, screen and scrub a payload (no I/O)."""
        model = str(payload.get("model") or "").strip()
        if not model:
            raise GatewayError(400, ErrorCode.BAD_REQUEST, "Request must include a 'model'.")

        # --- RBAC (fine-grained) -----------------------------------------
        decision = ModelAccessController.evaluate(tenant, model)
        if not decision.allowed:
            raise GatewayError(
                403,
                ErrorCode.MODEL_NOT_ALLOWED,
                decision.reason,
                details={
                    "model": model,
                    "tier": decision.tier.name.lower() if decision.tier else None,
                    "rule": decision.rule,
                },
            )

        # --- Guardrails (on original text, before masking) ----------------
        guardrail_result = GuardrailResult()
        if self.settings.guardrails_enabled:
            policy = self.guardrail_policy(tenant)
            guardrail_result = self.guardrails.evaluate(extract_prompt_text(payload), policy)
            if guardrail_result.blocked:
                for finding in guardrail_result.findings:
                    self.metrics.guardrail_blocks.labels(
                        tenant=tenant.id,
                        category=str(finding.category),
                        action=str(policy.action_for(finding.category)),
                    ).inc()
                raise GatewayError(
                    422,
                    ErrorCode.GUARDRAIL_BLOCKED,
                    "Request rejected by content policy.",
                    details={
                        "categories": sorted({str(f.category) for f in guardrail_result.findings}),
                        "rules": sorted({f.rule for f in guardrail_result.findings}),
                    },
                )

        # --- PII scrubbing -------------------------------------------------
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
            for category, count in report.counts.items():
                self.metrics.pii_redactions.labels(tenant=tenant.id, category=category).inc(count)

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
            guardrails=guardrail_result,
            request_id=current_request_id(),
        )

    def _estimate(self, context: ProxyContext) -> tuple[int, float]:
        prompt = estimate_tokens(context.request.message_text())
        completion = int(context.request.payload.get("max_tokens") or DEFAULT_MAX_TOKENS)
        cost = compute_cost_usd(
            context.request.model, Usage(prompt_tokens=prompt, completion_tokens=completion)
        )
        return prompt + completion, cost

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

    async def _credential(self, tenant: TenantConfig, provider: str) -> str | None:
        """Resolve a credential, preferring the async secret manager."""
        entry = tenant.credential_ref(provider)
        if entry is None:
            return None
        if self.secrets is not None:
            if ref := SecretRef.parse(entry):
                value = await self.secrets.resolve(ref)
                self.metrics.secrets_resolutions.labels(
                    backend=str(ref.backend), result="hit" if value else "miss"
                ).inc()
                if value:
                    return value
            if env_name := entry.get("api_key_env"):
                value = await self.secrets.resolve(SecretRef(str(env_name)))
                if value:
                    self.metrics.secrets_resolutions.labels(backend="env", result="hit").inc()
                    return value
        return tenant.credential_for(provider)

    # ------------------------------------------------------------ concurrency
    async def acquire_slot(self, tenant: TenantConfig) -> str | None:
        """Take a cluster-wide in-flight slot; raises 429 when saturated."""
        if self.concurrency is None:
            return None
        limit = tenant.max_concurrent_requests or self.settings.default_max_concurrent_requests
        token = await self.concurrency.acquire(tenant.id, limit)
        if token is None:
            self.metrics.errors_total.labels(tenant=tenant.id, code="concurrency_limit").inc()
            raise GatewayError(
                429,
                ErrorCode.CONCURRENCY_LIMITED,
                "Too many concurrent requests for this tenant.",
                retry_after=1,
                details={"limit": limit},
            )
        return token

    async def release_slot(self, tenant: TenantConfig, token: str | None) -> None:
        if self.concurrency is not None and token:
            await self.concurrency.release(tenant.id, token)

    # ------------------------------------------------------------ cache utils
    async def cache_lookup(self, context: ProxyContext) -> dict[str, Any] | None:
        if self.cache is None or self.settings.cache_enabled is False:
            return None
        settings = resolve_cache_settings(context.tenant, context.request.payload)
        if not settings.enabled:
            context.cache_kind = "disabled"
            return None
        entry = await self.cache.get(
            tenant_id=context.tenant.id,
            payload=context.request.payload,
            model=context.request.model,
            settings=settings,
        )
        if entry is None:
            self.metrics.cache_operations.labels(kind="lookup", result="miss").inc()
            return None
        context.cache_hit = True
        context.cache_kind = "hit"
        context.provider = entry.provider
        context.usage = Usage(
            prompt_tokens=int(entry.usage.get("prompt_tokens", 0)),
            completion_tokens=int(entry.usage.get("completion_tokens", 0)),
        )
        self.metrics.cache_operations.labels(kind="lookup", result="hit").inc()
        body = dict(entry.response)
        body["gateway"] = context.meta()
        return body

    async def cache_store(
        self, context: ProxyContext, response: dict[str, Any], *, provider: str
    ) -> None:
        if self.cache is None or not self.settings.cache_enabled:
            return
        settings = resolve_cache_settings(context.tenant, context.request.payload)
        if not settings.enabled:
            return
        try:
            await self.cache.store(
                tenant_id=context.tenant.id,
                payload=context.request.payload,
                model=context.request.model,
                response={k: v for k, v in response.items() if k != "gateway"},
                provider=provider,
                usage={
                    "prompt_tokens": context.usage.prompt_tokens,
                    "completion_tokens": context.usage.completion_tokens,
                    "total_tokens": context.usage.total_tokens,
                },
                cost_usd=context.cost_usd,
                settings=settings,
            )
            self.metrics.cache_operations.labels(kind="store", result="ok").inc()
        except Exception as exc:  # noqa: BLE001 - cache must never fail a request
            self.metrics.cache_operations.labels(kind="store", result="error").inc()
            logger.warning("cache_store_failed", extra={"error": exc.__class__.__name__})

    # ------------------------------------------------------------ non-stream
    async def complete(self, context: ProxyContext, route: str) -> dict[str, Any]:
        cached = await self.cache_lookup(context)
        if cached is not None:
            self._observe(context, status=200)
            self._audit(context, route=route, status=200)
            return cached

        routes = self._routes(context)
        await self.reserve_budget(context)
        context.streaming = False
        try:
            with span(
                "gateway.upstream",
                attributes={
                    "llm.model": context.request.model,
                    "llm.tenant": context.tenant.id,
                    "llm.stream": False,
                },
            ):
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
            body = dict(response.body)
            body["gateway"] = context.meta()
            await self.cache_store(context, body, provider=context.provider)
            self._observe(context, status=200)
            self._audit(context, route=route, status=200)
            return body
        except GatewayError as exc:
            await self.ledger.release(context.reservation)
            self._observe(context, status=exc.status_code, error_code=exc.code)
            self._audit(context, route=route, status=exc.status_code, outcome=exc.code)
            raise
        except ProviderError as exc:
            await self.ledger.release(context.reservation)
            self._observe(context, status=502, error_code="upstream_error")
            self._audit(context, route=route, status=502, outcome="upstream_error")
            raise upstream_error(context.provider, exc.status) from exc

    async def _call_with_fallback(
        self, context: ProxyContext, routes: list[ProviderRoute], *, stream: bool
    ) -> tuple[ProviderResponse, ProviderRoute]:
        attempts: list[str] = []
        last_error: GatewayError | None = None
        first_provider = routes[0].provider if routes else ""

        for route in routes:
            breaker = self.breakers.get(context.tenant.id, route.provider)
            self.metrics.set_breaker_state(context.tenant.id, route.provider, str(breaker.state))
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
            credential = await self._credential(context.tenant, route.provider)
            if not credential:
                attempts.append(f"{route.provider}:no_credential")
                last_error = GatewayError(
                    403,
                    ErrorCode.FORBIDDEN,
                    f"No credential available for provider '{route.provider}'.",
                )
                continue
            request = CanonicalRequest(
                model=route.model,
                payload={**context.request.payload, "model": route.model},
                stream=stream,
                temperature=context.request.temperature,
                max_tokens=context.request.max_tokens,
            )
            for attempt in range(self.settings.max_retries + 1):
                upstream_started = time.perf_counter()
                try:
                    with span(
                        "gateway.provider_attempt",
                        attributes={
                            "llm.provider": route.provider,
                            "llm.model": route.model,
                            "llm.attempt": attempt,
                        },
                    ):
                        response = await asyncio.wait_for(
                            adapter.complete(request, credential),
                            timeout=self.settings.request_timeout_seconds,
                        )
                    self.metrics.upstream_latency.labels(
                        provider=route.provider, model=route.model
                    ).observe(time.perf_counter() - upstream_started)
                    breaker.record_success()
                    context.provider = route.provider
                    if route.provider != first_provider:
                        self.metrics.fallbacks_total.labels(
                            tenant=context.tenant.id,
                            from_provider=first_provider,
                            to_provider=route.provider,
                        ).inc()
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
                self.metrics.set_breaker_state(
                    context.tenant.id, route.provider, str(breaker.state)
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
        credential: str | None = None
        for candidate in routes:
            credential = await self._credential(context.tenant, candidate.provider)
            if (
                credential
                and self.breakers.get(context.tenant.id, candidate.provider).allow_request()
            ):
                selected = candidate
                break
        if selected is None or credential is None:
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

        self.metrics.active_streams.labels(tenant=context.tenant.id).inc()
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
            async for _event, delta in adapter.stream(request, credential):
                if not delta:
                    continue
                if context.first_token_at is None:
                    context.first_token_at = time.perf_counter()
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
            self.metrics.set_breaker_state(context.tenant.id, selected.provider, str(breaker.state))
            await self.ledger.release(context.reservation)
            failure = upstream_error(selected.provider, exc.status)
            yield format_sse(json_dumps(failure.to_payload()), event="error")
            yield "data: [DONE]\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            await self.ledger.release(context.reservation)
            self._observe(context, status=499, error_code="client_disconnect")
            self._audit(context, route=route, status=499, outcome="client_disconnect")
            raise
        finally:
            self.metrics.active_streams.labels(tenant=context.tenant.id).dec()
            if failure is None:
                self._observe(context, status=200)
                self._audit(context, route=route, status=200)
            else:
                self._observe(context, status=failure.status_code, error_code=failure.code)
                self._audit(context, route=route, status=failure.status_code, outcome=failure.code)

    # ---------------------------------------------------------------- helpers
    def _observe(
        self, context: ProxyContext, *, status: int, error_code: str | None = None
    ) -> None:
        """Record Prometheus + rolling-window metrics for one request."""
        self.metrics.record_request(
            tenant=context.tenant.id,
            model=context.model or context.request.model,
            provider=context.provider,
            streaming=context.streaming,
            status=status,
            latency_s=context.latency_ms / 1000,
            cache="hit" if context.cache_hit else context.cache_kind,
            prompt_tokens=context.usage.prompt_tokens,
            completion_tokens=context.usage.completion_tokens,
            cost_usd=context.cost_usd,
            error_code=error_code,
        )
        if ttft := context.ttft_ms:
            self.metrics.ttft.labels(
                tenant=context.tenant.id, provider=context.provider or "none"
            ).observe(ttft / 1000)
        self.latency.observe(
            f"{context.tenant.id}",
            context.latency_ms,
            error=error_code is not None,
        )

    def _audit(
        self, context: ProxyContext, *, route: str, status: int, outcome: str = "ok"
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
            cache_hit=context.cache_hit,
            outcome=outcome,
        )
        if self.exporter is not None and self.exporter.enabled:
            self.exporter.enqueue(
                AuditRecord.now(
                    tenant_id=context.tenant.id,
                    request_id=context.request_id,
                    trace_id=current_trace_id(),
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
                    outcome=outcome,
                    pii_redactions=context.report.total,
                    guardrail_blocks=len(context.guardrails.findings) if context.guardrails else 0,
                    cache_hit=context.cache_hit,
                    extra={
                        **context.tenant.audit_labels,
                        **context.tenant.labels,
                        "labels_tenant": context.tenant.name or context.tenant.id,
                    },
                )
            )


def current_request_id() -> str:
    """Read the request id installed by the logging middleware."""
    from app.logging_config import request_id_var

    return request_id_var.get() or ""
