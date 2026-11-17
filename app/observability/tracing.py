"""OpenTelemetry tracing.

Tracing is opt-in: with no ``GATEWAY_OTEL_ENDPOINT`` the gateway still creates
spans (so instrumentation code paths are exercised and tested) but installs a
no-op exporter. This keeps local dev dependency-free while letting production
ship traces to an OTLP collector.

Span hierarchy for one request::

    gateway.request
      ├── gateway.auth
      ├── gateway.ratelimit
      ├── gateway.guardrails
      ├── gateway.pii_scrub
      ├── gateway.cache_lookup
      ├── gateway.budget_reserve
      ├── gateway.upstream (per attempt, with provider/model attributes)
      ├── gateway.stream  (for SSE, spanning chunk delivery)
      └── gateway.settle

Prompt and completion text are never recorded as span attributes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter

_TRACER_NAME = "llm-gateway"
_configured = False


def configure_tracing(
    *,
    service_name: str = "llm-gateway",
    endpoint: str | None = None,
    sample_ratio: float = 1.0,
    console: bool = False,
) -> None:
    """Install a TracerProvider once per process."""
    global _configured
    if _configured:
        return

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": "2.0.0",
            "deployment.environment": "production" if endpoint else "local",
        }
    )
    provider = TracerProvider(resource=resource)

    exporter: SpanExporter | None = None
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            exporter = OTLPSpanExporter(endpoint=endpoint, timeout=10)
        except Exception:  # noqa: BLE001 - tracing must never break the gateway
            exporter = None
    elif console:
        exporter = ConsoleSpanExporter()

    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter, max_queue_size=2048))

    if sample_ratio < 1.0:
        from opentelemetry.sdk.trace.sampling import TraceIdRatioBased

        provider.sampler = TraceIdRatioBased(sample_ratio)

    trace.set_tracer_provider(provider)
    _configured = True


def get_tracer(name: str = _TRACER_NAME) -> trace.Tracer:
    return trace.get_tracer(name)


@contextmanager
def span(
    name: str,
    *,
    attributes: dict[str, object] | None = None,
    tracer: trace.Tracer | None = None,
) -> Iterator[trace.Span]:
    """Context manager creating a span with optional attributes.

    Safe to use before :func:`configure_tracing`: the default provider returns a
    no-op span, so instrumentation never requires configuration.
    """
    active = tracer or get_tracer()
    with active.start_as_current_span(name) as current:
        for key, value in (attributes or {}).items():
            if value is None:
                continue
            current.set_attribute(key, value)  # type: ignore[arg-type]
        yield current


def record_exception(current: trace.Span, exc: BaseException, **attributes: object) -> None:
    """Attach an exception and safe attributes to a span."""
    for key, value in attributes.items():
        if value is not None:
            current.set_attribute(key, value)  # type: ignore[arg-type]
    current.record_exception(exc)
    current.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)[:200]))


def current_trace_id() -> str | None:
    """Return the active trace id formatted for logs and error responses."""
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return None
    return format(context.trace_id, "032x")


def reset_tracing_for_tests() -> None:
    """Test helper: allow reconfiguration between app instances."""
    global _configured
    _configured = False
