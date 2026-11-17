"""Server-Sent Events parsing utilities.

A provider-agnostic async iterator over SSE frames. It handles:

* multi-line ``data:`` fields (joined with newlines per the SSE spec)
* comment lines (``: keep-alive``)
* custom ``event:`` names (e.g. Anthropic's ``content_block_delta``)
* chunks split arbitrarily across TCP packets

The parser is incremental: bytes may arrive mid-frame and nothing is emitted
until a blank-line terminator is seen, so no partial JSON is ever forwarded.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SSEEvent:
    event: str | None
    data: str
    id: str | None = None

    @property
    def is_done(self) -> bool:
        return self.data.strip() == "[DONE]"


class SSEParser:
    """Incremental SSE frame decoder working on decoded text."""

    def __init__(self) -> None:
        self._buffer = ""
        self._event: list[str] = []
        self._data: list[str] = []
        self._id: str | None = None

    def feed(self, chunk: str) -> list[SSEEvent]:
        """Feed a text chunk and return any complete events it completes."""
        self._buffer += chunk
        events: list[SSEEvent] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line == "":
                event = self._flush()
                if event is not None:
                    events.append(event)
                continue
            if line.startswith(":"):
                continue  # comment / keep-alive
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                self._data.append(value)
            elif field == "event":
                self._event.append(value)
            elif field == "id":
                self._id = value
        return events

    def _flush(self) -> SSEEvent | None:
        if not self._data and not self._event:
            return None
        event = SSEEvent(
            event="\n".join(self._event) or None,
            data="\n".join(self._data),
            id=self._id,
        )
        self._event = []
        self._data = []
        return event

    def flush(self) -> SSEEvent | None:
        """Emit a trailing event if the stream ended without a blank line."""
        return self._flush()


async def iter_sse(chunks: AsyncIterator[bytes]) -> AsyncIterator[SSEEvent]:
    """Adapt an async byte iterator into complete SSE events."""
    parser = SSEParser()
    decoder_errors = "replace"
    async for raw in chunks:
        if not raw:
            continue
        for event in parser.feed(raw.decode("utf-8", errors=decoder_errors)):
            yield event
    trailing = parser.flush()
    if trailing is not None and (trailing.data or trailing.event):
        yield trailing


def format_sse(data: str, event: str | None = None, event_id: str | None = None) -> str:
    """Serialise one SSE frame (used when re-emitting normalised events)."""
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    if event_id:
        lines.append(f"id: {event_id}")
    for line in data.split("\n"):
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"
