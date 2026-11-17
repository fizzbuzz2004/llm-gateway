"""Prometheus metrics for the gateway.

Design rules:

* All labels are bounded: tenant ids, provider names and *normalised* model names.
  Never label by prompt text, raw error messages or user input — that would make
  cardinality explode and leak data into the metrics backend.
* Histograms are used for latency so p50/p95/p99 are computable with
  ``histogram_quantile``; summary quantiles are not aggregatable across replicas.
* Percentile *snapshots* are also exposed as gauges for dashboards that cannot
  run PromQL (``/admin/metrics/summary``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

#: Latency buckets tuned for LLM traffic: fast cache hits through slow generations.
LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
)
#: Time-to-first-token buckets for streaming responses.
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


@dataclass
class Metrics:
    """Container for every metric the gateway emits."""

    registry: CollectorRegistry

    requests_total: Counter
    errors_total: Counter
    latency: Histogram
    ttft: Histogram
    active_streams: Gauge
    inflight_requests: Gauge
    tokens_total: Counter
    cost_usd_total: Counter
    fallbacks_total: Counter
    cache_operations: Counter
    guardrail_blocks: Counter
    pii_redactions: Counter
    budget_rejections: Counter
    rate_limit_rejections: Counter
    breaker_state: Gauge
    upstream_latency: Histogram
    secrets_resolutions: Counter
    siem_dropped: Counter
    siem_exported: Counter

    @classmethod
    def build(cls, registry: CollectorRegistry | None = None) -> Metrics:
        reg = registry or CollectorRegistry()

        def counter(name: str, doc: str, labels: tuple[str, ...] = ()) -> Counter:
            return Counter(name, doc, labels, registry=reg)

        def histogram(
            name: str, doc: str, labels: tuple[str, ...] = (), buckets=LATENCY_BUCKETS
        ) -> Histogram:
            return Histogram(name, doc, labels, buckets=buckets, registry=reg)

        return cls(
            registry=reg,
            requests_total=counter(
                "gateway_requests_total",
                "Total proxied requests.",
                ("tenant", "model", "provider", "stream", "status"),
            ),
            errors_total=counter(
                "gateway_errors_total",
                "Requests that ended in an error, by stable error code.",
                ("tenant", "code"),
            ),
            latency=histogram(
                "gateway_request_duration_seconds",
                "End-to-end gateway latency.",
                ("tenant", "model", "stream", "cache"),
                buckets=LATENCY_BUCKETS,
            ),
            ttft=histogram(
                "gateway_time_to_first_token_seconds",
                "Time from request receipt to first streamed token.",
                ("tenant", "provider"),
                buckets=TTFT_BUCKETS,
            ),
            active_streams=Gauge(
                "gateway_active_streams",
                "Streams currently open.",
                ("tenant",),
                registry=reg,
            ),
            inflight_requests=Gauge(
                "gateway_inflight_requests",
                "Requests currently being processed.",
                ("tenant",),
                registry=reg,
            ),
            tokens_total=counter(
                "gateway_tokens_total",
                "Tokens consumed, by direction.",
                ("tenant", "model", "provider", "kind"),
            ),
            cost_usd_total=counter(
                "gateway_cost_usd_total",
                "Estimated upstream spend in USD.",
                ("tenant", "model", "provider"),
            ),
            fallbacks_total=counter(
                "gateway_provider_fallbacks_total",
                "Times a request moved past the first-choice provider.",
                ("tenant", "from_provider", "to_provider"),
            ),
            cache_operations=counter(
                "gateway_cache_operations_total",
                "Cache lookups and stores.",
                ("kind", "result"),
            ),
            guardrail_blocks=counter(
                "gateway_guardrail_blocks_total",
                "Requests blocked by a guardrail.",
                ("tenant", "category", "action"),
            ),
            pii_redactions=counter(
                "gateway_pii_redactions_total",
                "PII spans redacted, by category.",
                ("tenant", "category"),
            ),
            budget_rejections=counter(
                "gateway_budget_rejections_total",
                "Requests rejected with HTTP 402.",
                ("tenant",),
            ),
            rate_limit_rejections=counter(
                "gateway_rate_limit_rejections_total",
                "Requests rejected with HTTP 429.",
                ("tenant",),
            ),
            breaker_state=Gauge(
                "gateway_circuit_breaker_state",
                "Breaker state: 0 closed, 1 half-open, 2 open.",
                ("tenant", "provider"),
                registry=reg,
            ),
            upstream_latency=histogram(
                "gateway_upstream_duration_seconds",
                "Time spent waiting on the upstream provider.",
                ("provider", "model"),
            ),
            secrets_resolutions=counter(
                "gateway_secret_resolutions_total",
                "Credential lookups by backend.",
                ("backend", "result"),
            ),
            siem_exported=counter(
                "gateway_siem_exported_total",
                "Audit records shipped to the SIEM.",
                ("sink",),
            ),
            siem_dropped=counter(
                "gateway_siem_dropped_total",
                "Audit records dropped (buffer full or export failure).",
                ("sink",),
            ),
        )

    def render(self) -> tuple[bytes, str]:
        """Return the exposition payload and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    # -- convenience wrappers ---------------------------------------------
    def record_request(
        self,
        *,
        tenant: str,
        model: str,
        provider: str,
        streaming: bool,
        status: int,
        latency_s: float,
        cache: str = "miss",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        error_code: str | None = None,
    ) -> None:
        stream_label = "true" if streaming else "false"
        self.requests_total.labels(
            tenant=tenant,
            model=model,
            provider=provider or "none",
            stream=stream_label,
            status=str(status),
        ).inc()
        self.latency.labels(tenant=tenant, model=model, stream=stream_label, cache=cache).observe(
            latency_s
        )
        if error_code:
            self.errors_total.labels(tenant=tenant, code=error_code).inc()
        if prompt_tokens:
            self.tokens_total.labels(
                tenant=tenant, model=model, provider=provider or "none", kind="prompt"
            ).inc(prompt_tokens)
        if completion_tokens:
            self.tokens_total.labels(
                tenant=tenant, model=model, provider=provider or "none", kind="completion"
            ).inc(completion_tokens)
        if cost_usd:
            self.cost_usd_total.labels(tenant=tenant, model=model, provider=provider or "none").inc(
                cost_usd
            )

    def set_breaker_state(self, tenant: str, provider: str, state: str) -> None:
        mapping = {"closed": 0, "half_open": 1, "open": 2}
        self.breaker_state.labels(tenant=tenant, provider=provider).set(mapping.get(state, 0))


_metrics_lock = threading.Lock()
_metrics: Metrics | None = None


def get_metrics() -> Metrics:
    """Process-wide metrics singleton (thread-safe for multi-worker setups)."""
    global _metrics
    if _metrics is None:
        with _metrics_lock:
            if _metrics is None:
                _metrics = Metrics.build()
    return _metrics


def reset_metrics() -> None:
    """Test helper: drop the singleton so a fresh registry is built."""
    global _metrics
    with _metrics_lock:
        _metrics = None
