"""Payload-level governance: scans only the user-controlled prompt surfaces.

We intentionally avoid scanning arbitrary keys (e.g. tool schemas or system
metadata) so we never mutate structural fields. Chat payloads are walked message
by message, preserving roles and multi-modal content shapes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from app.governance.pii import PIIEngine, RedactionReport

# Keys whose string values are forwarded to the model and therefore scanned.
_SCAN_KEYS = ("content", "text", "prompt", "input", "system")


@dataclass(slots=True)
class GovernanceResult:
    payload: dict[str, Any]
    report: RedactionReport = field(default_factory=RedactionReport)
    blocked: bool = False

    @property
    def redactions(self) -> int:
        return self.report.total


def _scrub_content(content: Any, engine: PIIEngine, report: RedactionReport) -> Any:
    """Redact a message ``content`` value (string or block list)."""
    if isinstance(content, str):
        redacted, sub = engine.redact_text(content)
        report.merge(sub)
        return redacted
    if isinstance(content, list):
        blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict):
                new_block = copy.deepcopy(block)
                for key in ("text", "content"):
                    if isinstance(new_block.get(key), str):
                        redacted, sub = engine.redact_text(new_block[key])
                        report.merge(sub)
                        new_block[key] = redacted
                blocks.append(new_block)
            else:
                blocks.append(block)
        return blocks
    return content


def scrub_chat_payload(payload: dict[str, Any], engine: PIIEngine) -> GovernanceResult:
    """Redact PII in an OpenAI-style chat completion payload."""
    report = RedactionReport()
    if not payload:
        return GovernanceResult(payload=payload, report=report)

    scrubbed = copy.deepcopy(payload)

    messages = scrubbed.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                if "content" in message:
                    message["content"] = _scrub_content(message["content"], engine, report)
                # Tool-call arguments are model/user generated text too.
                if isinstance(message.get("tool_calls"), list):
                    for call in message["tool_calls"]:
                        if isinstance(call, dict) and isinstance(call.get("function"), dict):
                            args = call["function"].get("arguments")
                            if isinstance(args, str):
                                redacted, sub = engine.redact_text(args)
                                report.merge(sub)
                                call["function"]["arguments"] = redacted

    for key in ("prompt", "input"):
        if isinstance(scrubbed.get(key), str):
            redacted, sub = engine.redact_text(scrubbed[key])
            report.merge(sub)
            scrubbed[key] = redacted

    # Gemini nests prompts under contents[].parts[].text
    contents = scrubbed.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if isinstance(item, dict) and isinstance(item.get("parts"), list):
                for part in item["parts"]:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        redacted, sub = engine.redact_text(part["text"])
                        report.merge(sub)
                        part["text"] = redacted

    system = scrubbed.get("system")
    if isinstance(system, str):
        redacted, sub = engine.redact_text(system)
        report.merge(sub)
        scrubbed["system"] = redacted
    elif isinstance(system, list):  # Anthropic system blocks
        for block in system:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                redacted, sub = engine.redact_text(block["text"])
                report.merge(sub)
                block["text"] = redacted

    return GovernanceResult(payload=scrubbed, report=report)
