"""Structured JSON logging with per-request correlation.

Every log line is a single JSON object on stdout so it can be shipped straight to
Loki/ELK/Datadog. Two log kinds are emitted:

* ``request``  — one audit line per completed/failed request (who, what, how much).
* ``event``    — operational events (circuit state changes, config load, ...).

Prompts, completions and credentials are never logged.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from typing import Any

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)
tenant_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tenant_id", default=None
)

_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
}


class JsonFormatter(logging.Formatter):
    """Render log records as compact JSON with correlation identifiers."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        if request_id := request_id_var.get():
            payload["request_id"] = request_id
        if tenant_id := tenant_id_var.get():
            payload["tenant_id"] = tenant_id
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # httpx logs every request at INFO; keep audit logs readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def audit(  # noqa: PLR0913 - audit line naturally carries many dimensions
    logger: logging.Logger,
    *,
    tenant_id: str,
    model: str,
    provider: str,
    status_code: int,
    latency_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float = 0.0,
    streaming: bool = False,
    route: str = "",
    pii_redactions: int = 0,
    cache_hit: bool = False,
    outcome: str = "ok",
) -> None:
    """Emit the canonical audit record required for enterprise trails."""
    logger.info(
        "request",
        extra={
            "tenant_id": tenant_id,
            "model": model,
            "provider": provider,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost_usd, 8),
            "streaming": streaming,
            "route": route,
            "pii_redactions": pii_redactions,
            "cache_hit": cache_hit,
            "outcome": outcome,
        },
    )
