"""Standardised error envelope shared by every failure path.

Clients always receive a machine-readable ``error`` object with a stable code so
SDK wrappers and dashboards can rely on it. Upstream provider messages are never
leaked verbatim: they may contain prompt content or secrets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ErrorCode:
    UNAUTHENTICATED = "unauthenticated"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    BAD_REQUEST = "bad_request"
    BUDGET_EXCEEDED = "budget_exceeded"
    RATE_LIMITED = "rate_limited"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    PII_BLOCKED = "pii_blocked"
    MODEL_NOT_ALLOWED = "model_not_allowed"
    UPSTREAM_ERROR = "upstream_error"
    UPSTREAM_TIMEOUT = "upstream_timeout"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    GUARDRAIL_BLOCKED = "guardrail_blocked"
    CONCURRENCY_LIMITED = "concurrency_limited"
    CIRCUIT_OPEN = "circuit_open"
    INTERNAL_ERROR = "internal_error"


@dataclass(slots=True)
class GatewayError(Exception):
    """Domain error carrying an HTTP status, stable code and safe message."""

    status_code: int
    code: str
    message: str
    retry_after: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Exception.__init__(self, self.message)

    def to_payload(self, request_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": self.message,
                "type": "gateway_error",
            }
        }
        if request_id:
            body["error"]["request_id"] = request_id
        if self.retry_after is not None:
            body["error"]["retry_after"] = self.retry_after
        if self.details:
            body["error"]["details"] = self.details
        return body


def unauthenticated(message: str = "Missing or invalid API key.") -> GatewayError:
    return GatewayError(401, ErrorCode.UNAUTHENTICATED, message)


def forbidden(message: str = "Tenant is not permitted to perform this action.") -> GatewayError:
    return GatewayError(403, ErrorCode.FORBIDDEN, message)


def bad_request(message: str, details: dict[str, Any] | None = None) -> GatewayError:
    return GatewayError(400, ErrorCode.BAD_REQUEST, message, details=details or {})


def not_found(message: str = "Resource not found.") -> GatewayError:
    return GatewayError(404, ErrorCode.NOT_FOUND, message)


def budget_exceeded(limit: float, used: float) -> GatewayError:
    return GatewayError(
        402,
        ErrorCode.BUDGET_EXCEEDED,
        "Monthly budget exhausted for this tenant.",
        details={"budget_usd": round(limit, 6), "spent_usd": round(used, 6)},
    )


def rate_limited(retry_after: int) -> GatewayError:
    return GatewayError(
        429,
        ErrorCode.RATE_LIMITED,
        "Rate limit exceeded. Retry after the indicated delay.",
        retry_after=retry_after,
    )


def upstream_timeout(provider: str) -> GatewayError:
    return GatewayError(
        504,
        ErrorCode.UPSTREAM_TIMEOUT,
        f"Upstream provider '{provider}' timed out.",
        details={"provider": provider},
    )


def upstream_error(provider: str, status: int | None = None) -> GatewayError:
    details: dict[str, Any] = {"provider": provider}
    if status is not None:
        details["upstream_status"] = status
    return GatewayError(
        502,
        ErrorCode.UPSTREAM_ERROR,
        f"Upstream provider '{provider}' returned an invalid response.",
        details=details,
    )


def circuit_open(provider: str, retry_after: int) -> GatewayError:
    return GatewayError(
        503,
        ErrorCode.CIRCUIT_OPEN,
        f"Provider '{provider}' is temporarily unavailable (circuit open).",
        retry_after=retry_after,
        details={"provider": provider},
    )
