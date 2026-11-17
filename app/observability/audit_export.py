"""SIEM audit export.

Audit records are written to stdout (existing behaviour) *and* optionally shipped
to an external SIEM in batches:

* ``http`` — JSON array POST to Splunk HEC, Datadog, Elastic, or a generic
  collector. Optional bearer/API-key header.
* ``s3``   — newline-delimited JSON objects written via boto3 (optional dep).
* ``file`` — append to a local NDJSON file (for testing and air-gapped setups).

Reliability properties:

* **Bounded buffer.** A slow or unavailable SIEM must never exhaust gateway
  memory or block requests; when the buffer is full, records are dropped and
  counted (``gateway_siem_dropped_total``) rather than blocking the proxy.
* **Batch + interval flush**, with exponential backoff and a circuit-style
  cooldown after consecutive failures.
* **Redaction by construction.** Records contain metadata only (tenant, model,
  tokens, latency, status); prompts and completions are never enqueued.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.logging_config import get_logger

logger = get_logger(__name__)

MAX_BUFFER = 10_000
MAX_BACKOFF_SECONDS = 60.0


class Sink(StrEnum):
    NONE = "none"
    HTTP = "http"
    S3 = "s3"
    FILE = "file"


@dataclass(slots=True)
class AuditRecord:
    """Normalised audit event. Keep fields flat for SIEM field extraction."""

    timestamp: str
    tenant_id: str
    request_id: str
    model: str
    provider: str
    status_code: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    streaming: bool
    route: str
    outcome: str
    pii_redactions: int
    guardrail_blocks: int = 0
    cache_hit: bool = False
    trace_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def now(cls, **kwargs: Any) -> AuditRecord:
        kwargs.setdefault("timestamp", datetime.now(UTC).isoformat())
        return cls(**kwargs)

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "timestamp": self.timestamp,
            "event_type": "llm_gateway.audit",
            "schema_version": "2.0",
            "tenant_id": self.tenant_id,
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "model": self.model,
            "provider": self.provider,
            "status_code": self.status_code,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "streaming": self.streaming,
            "route": self.route,
            "outcome": self.outcome,
            "pii_redactions": self.pii_redactions,
            "guardrail_blocks": self.guardrail_blocks,
            "cache_hit": self.cache_hit,
        }
        if self.extra:
            payload["extra"] = self.extra
        return payload


class Exporter(Protocol):
    name: str

    async def send(self, records: list[dict[str, Any]]) -> None: ...

    async def close(self) -> None: ...


class HttpExporter:
    """POST batches as a JSON array (works for Splunk HEC, Datadog, Elastic)."""

    name = "http"

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 10.0,
        splunk_hec: bool = False,
    ) -> None:
        self._url = url
        self._headers = headers or {}
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns = client is None
        self._splunk = splunk_hec

    async def send(self, records: list[dict[str, Any]]) -> None:
        if self._splunk:
            body: Any = {
                "event": records,
                "sourcetype": "_json",
                "source": "llm-gateway",
            }
            response = await self._client.post(self._url, json=body, headers=self._headers)
        else:
            response = await self._client.post(self._url, json=records, headers=self._headers)
        if response.status_code >= 300:
            raise RuntimeError(f"siem http {response.status_code}")

    async def close(self) -> None:
        if self._owns:
            await self._client.aclose()


class FileExporter:
    """Append newline-delimited JSON — useful for tests and local SIEM agents."""

    name = "file"

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    async def send(self, records: list[dict[str, Any]]) -> None:
        def _write() -> None:
            with self._path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")

        await asyncio.to_thread(_write)

    async def close(self) -> None:
        return None


class S3Exporter:
    """Write NDJSON batch objects to S3 (requires optional ``boto3``)."""

    name = "s3"

    def __init__(
        self, bucket: str, prefix: str = "llm-gateway/audit/", region: str | None = None
    ) -> None:
        self._bucket = bucket
        self._prefix = prefix.rstrip("/") + "/"
        self._region = region or os.environ.get("AWS_REGION", "eu-central-1")
        self._client: Any | None = None

    def _ensure(self) -> Any:
        if self._client is None:
            import boto3  # type: ignore[import-not-found]

            self._client = boto3.client("s3", region_name=self._region)
        return self._client

    async def send(self, records: list[dict[str, Any]]) -> None:
        client = await asyncio.to_thread(self._ensure)
        body = "\n".join(json.dumps(r, separators=(",", ":")) for r in records)
        now = datetime.now(UTC)
        key = (
            f"{self._prefix}{now:%Y/%m/%d}/"
            f"audit-{now:%Y%m%dT%H%M%S}-{int(now.microsecond / 1000):03d}.ndjson"
        )
        await asyncio.to_thread(
            client.put_object,
            Bucket=self._bucket,
            Key=key,
            Body=body.encode(),
            ContentType="application/x-ndjson",
            ServerSideEncryption="AES256",
        )

    async def close(self) -> None:
        return None


class AuditExporter:
    """Buffers audit records and flushes them in batches."""

    def __init__(
        self,
        exporter: Exporter | None = None,
        *,
        batch_size: int = 100,
        flush_interval: float = 5.0,
        max_buffer: int = MAX_BUFFER,
        metrics: Any | None = None,
    ) -> None:
        self._exporter = exporter
        self._batch_size = max(1, batch_size)
        self._flush_interval = max(0.1, flush_interval)
        self._max_buffer = max_buffer
        self._buffer: list[dict[str, Any]] = []
        self._metrics = metrics
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._failures = 0
        self._cooldown_until = 0.0
        self._exported = 0
        self._dropped = 0
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self._exporter is not None

    def start(self) -> None:
        if self._exporter is not None and self._task is None:
            self._stop.clear()
            self._task = asyncio.create_task(self._run(), name="audit-exporter")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        # Final best-effort flush so shutdown does not lose the tail.
        await self.flush()
        if self._exporter is not None:
            await self._exporter.close()

    def enqueue(self, record: AuditRecord | dict[str, Any]) -> None:
        """Non-blocking enqueue. Drops (and counts) when the buffer is full."""
        if self._exporter is None:
            return
        payload = record.as_dict() if isinstance(record, AuditRecord) else record
        if len(self._buffer) >= self._max_buffer:
            self._dropped += 1
            if self._metrics is not None:
                self._metrics.siem_dropped.labels(sink=self._exporter.name).inc()
            return
        self._buffer.append(payload)

    async def flush(self) -> int:
        """Send buffered records. Returns the number exported."""
        if self._exporter is None or not self._buffer:
            return 0
        if time.monotonic() < self._cooldown_until:
            return 0
        async with self._lock:
            batch = self._buffer[: self._batch_size]
            if not batch:
                return 0
            try:
                await self._exporter.send(batch)
            except Exception as exc:  # noqa: BLE001 - never break the gateway
                self._failures += 1
                backoff = min(MAX_BACKOFF_SECONDS, 2.0 ** min(self._failures, 6))
                self._cooldown_until = time.monotonic() + backoff
                self._dropped += len(batch)
                del self._buffer[: len(batch)]
                if self._metrics is not None:
                    self._metrics.siem_dropped.labels(sink=self._exporter.name).inc(len(batch))
                logger.warning(
                    "siem_export_failed",
                    extra={"error": exc.__class__.__name__, "backoff_s": backoff},
                )
                return 0
            del self._buffer[: len(batch)]
            self._failures = 0
            self._exported += len(batch)
            if self._metrics is not None:
                self._metrics.siem_exported.labels(sink=self._exporter.name).inc(len(batch))
            return len(batch)

    async def _run(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=self._flush_interval)
            if len(self._buffer) >= self._batch_size or (
                self._buffer and time.monotonic() >= self._cooldown_until
            ):
                while self._buffer:
                    if await self.flush() == 0:
                        break

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "sink": self._exporter.name if self._exporter else None,
            "buffered": len(self._buffer),
            "exported": self._exported,
            "dropped": self._dropped,
            "consecutive_failures": self._failures,
        }


def build_exporter(
    *,
    sink: str = "none",
    url: str | None = None,
    headers: dict[str, str] | None = None,
    file_path: str | None = None,
    s3_bucket: str | None = None,
    s3_prefix: str = "llm-gateway/audit/",
    splunk_hec: bool = False,
    batch_size: int = 100,
    flush_interval: float = 5.0,
    metrics: Any | None = None,
) -> AuditExporter:
    """Construct the exporter described by settings."""
    chosen = Sink(str(sink).lower())
    exporter: Exporter | None = None
    if chosen is Sink.HTTP and url:
        exporter = HttpExporter(url, headers=headers, splunk_hec=splunk_hec)
    elif chosen is Sink.FILE and file_path:
        exporter = FileExporter(file_path)
    elif chosen is Sink.S3 and s3_bucket:
        exporter = S3Exporter(s3_bucket, s3_prefix)
    return AuditExporter(
        exporter,
        batch_size=batch_size,
        flush_interval=flush_interval,
        metrics=metrics,
    )
