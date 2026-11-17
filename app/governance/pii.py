"""PII detection and redaction engine.

Detection is deliberately deterministic (no external model calls) so that
redaction is auditable, low-latency and fails closed. Each detector combines a
regex with an optional structural validator (Luhn for card numbers, MOD-97 for
IBANs) to keep false positives out of prompts.

Span resolution chooses non-overlapping matches, preferring longer and
higher-priority matches, so an IBAN is not partially reported as a phone number.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b"
)
# International / E.164-ish numbers with optional country code.
PHONE_RE = re.compile(
    r"(?<![\w.+])(?:\+|00)\d{1,3}[\s.\-]?(?:\(\d{1,5}\)[\s.\-]?)?"
    r"(?:\d{2,5}[\s.\-]?){2,4}\d{1,4}(?!\w)"
)
# National formats, e.g. 030 12345678 or 0171-1234567.
PHONE_NATIONAL_RE = re.compile(
    r"(?<![\w.+])(?:0\d{1,4}[\s.\-/]\d{3,4}[\s.\-/]?\d{3,8}|\d{3}[\s.\-/]\d{3}[\s.\-/]\d{4})(?!\w)"
)
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
IPV4_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d|\.\d)"
)
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,})"
)

_CARD_PREFIXES = ("4", "5", "6", "3", "2")


def luhn_valid(number: str) -> bool:
    """Validate a card number with the Luhn checksum."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    if str(digits[0]) not in _CARD_PREFIXES:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def iban_valid(raw: str) -> bool:
    """Validate an IBAN using the ISO 13616 MOD-97 check."""
    compact = re.sub(r"\s+", "", raw).upper()
    if not 15 <= len(compact) <= 34 or not compact[:2].isalpha():
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) if ch.isalnum() else "" for ch in rearranged)
    try:
        return int(numeric) % 97 == 1
    except ValueError:
        return False


def phone_valid(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if not 7 <= len(digits) <= 15:
        return False
    # A run of 13+ digits that passes Luhn is far more likely a card number.
    return not (len(digits) >= 13 and luhn_valid(digits))


@dataclass(frozen=True, slots=True)
class Detector:
    """A named PII category with a regex and optional validator."""

    name: str
    regex: re.Pattern[str]
    validator: Callable[[str], bool] | None = None
    priority: int = 10


DEFAULT_DETECTORS: tuple[Detector, ...] = (
    Detector("secret", SECRET_RE, priority=100),
    Detector("iban", IBAN_RE, iban_valid, priority=90),
    Detector("credit_card", CARD_RE, luhn_valid, priority=80),
    Detector("email", EMAIL_RE, priority=70),
    Detector("ssn", SSN_RE, priority=60),
    Detector("phone", PHONE_RE, phone_valid, priority=50),
    Detector("phone", PHONE_NATIONAL_RE, phone_valid, priority=45),
    Detector("ipv4", IPV4_RE, priority=30),
)


@dataclass(frozen=True, slots=True)
class Finding:
    category: str
    start: int
    end: int
    value: str


@dataclass(slots=True)
class RedactionReport:
    """Summary of what was redacted for one payload."""

    counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    blocked: bool = False

    def add(self, category: str) -> None:
        self.counts[category] = self.counts.get(category, 0) + 1
        self.total += 1

    def merge(self, other: RedactionReport) -> None:
        for category, count in other.counts.items():
            self.counts[category] = self.counts.get(category, 0) + count
        self.total += other.total

    def as_dict(self) -> dict[str, Any]:
        return {"total": self.total, "counts": dict(sorted(self.counts.items()))}


class PolicyError(ValueError):
    """Raised when a custom PII policy file is invalid."""


@dataclass(slots=True)
class PIIEngine:
    """Redact PII from text and nested JSON structures.

    ``mode`` controls the replacement:

    * ``placeholder`` – ``[EMAIL_1]`` (default; explicit for reviewers)
    * ``mask``        – ``j***@***.com`` style masking preserving shape
    * ``hash``        – keyed pseudonym ``<EMAIL:ab12cd34>`` for correlation
                        without re-identification
    """

    detectors: tuple[Detector, ...] = DEFAULT_DETECTORS
    mode: str = "placeholder"
    enabled_categories: frozenset[str] | None = None
    salt: str = "llm-gateway-pii"
    mask_char: str = "*"
    # Per-process counter used to make placeholders stable within one payload.
    _counters: dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.mode not in {"placeholder", "mask", "hash"}:
            raise PolicyError(f"unsupported redaction mode: {self.mode}")

    # -- detection ---------------------------------------------------------
    def detect(self, text: str) -> list[Finding]:
        """Return validated, non-overlapping findings sorted by position."""
        if not text:
            return []
        candidates: list[Finding] = []
        for detector in self.detectors:
            if self.enabled_categories and detector.name not in self.enabled_categories:
                continue
            for match in detector.regex.finditer(text):
                value = match.group(0)
                if detector.validator and not detector.validator(value):
                    continue
                # Trim trailing punctuation captured by loose regexes.
                stripped = value.rstrip(".,;:)]}")
                if len(stripped) < 5:
                    continue
                candidates.append(
                    Finding(detector.name, match.start(), match.start() + len(stripped), stripped)
                )
        # Highest priority first, then longest span, then earliest.
        candidates.sort(key=lambda f: (-self._priority(f), -(f.end - f.start), f.start))
        chosen: list[Finding] = []
        occupied: list[tuple[int, int]] = []
        for finding in candidates:
            if any(finding.start < end and finding.end > start for start, end in occupied):
                continue
            occupied.append((finding.start, finding.end))
            chosen.append(finding)
        chosen.sort(key=lambda f: f.start)
        return chosen

    def _priority(self, finding: Finding) -> int:
        return next((d.priority for d in self.detectors if d.name == finding.category), 0)

    # -- replacement -------------------------------------------------------
    def _token(self, category: str) -> str:
        if self.mode == "placeholder":
            self._counters[category] = self._counters.get(category, 0) + 1
            return f"[{category.upper()}_{self._counters[category]}]"
        return f"[{category.upper()}_REDACTED]"

    def _pseudonym(self, category: str, value: str) -> str:
        digest = hmac.new(self.salt.encode(), value.encode(), hashlib.sha256).hexdigest()[:8]
        return f"<{category.upper()}:{digest}>"

    def _mask(self, category: str, value: str) -> str:
        if category == "email" and "@" in value:
            local, _, domain = value.partition("@")
            tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
            return f"{local[:1]}{'*' * 3}@{'*' * 3}.{tld}"
        visible = max(1, min(2, len(value) // 4))
        return (
            value[:visible] + self.mask_char * max(3, len(value) - visible * 2) + value[-visible:]
        )

    def _replacement(self, finding: Finding) -> str:
        if self.mode == "mask":
            return self._mask(finding.category, finding.value)
        if self.mode == "hash":
            return self._pseudonym(finding.category, finding.value)
        return self._token(finding.category)

    def redact_text(self, text: str) -> tuple[str, RedactionReport]:
        """Redact a single string, returning the sanitised text and a report."""
        report = RedactionReport()
        if not text:
            return text, report
        findings = self.detect(text)
        if not findings:
            return text, report
        pieces: list[str] = []
        cursor = 0
        for finding in findings:
            pieces.append(text[cursor : finding.start])
            pieces.append(self._replacement(finding))
            cursor = finding.end
            report.add(finding.category)
        pieces.append(text[cursor:])
        return "".join(pieces), report

    def redact_value(self, value: Any, report: RedactionReport | None = None) -> Any:
        """Recursively redact strings inside dicts/lists/scalars."""
        if report is None:
            report = RedactionReport()
        if isinstance(value, str):
            redacted, sub = self.redact_text(value)
            report.merge(sub)
            return redacted
        if isinstance(value, dict):
            return {key: self.redact_value(item, report) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact_value(item, report) for item in value]
        return value

    def reset(self) -> None:
        """Reset placeholder numbering between payloads."""
        self._counters.clear()


def load_detectors(policy_path: str | None) -> tuple[Detector, ...]:
    """Load custom detectors from YAML, falling back to the built-in policy.

    The file shape is::

        detectors:
          - name: employee_id
            pattern: '\\bEMP-\\d{6}\\b'
            priority: 75
    """
    if not policy_path:
        return DEFAULT_DETECTORS
    raw = yaml.safe_load(open(policy_path, encoding="utf-8")) or {}  # noqa: SIM115
    entries = raw.get("detectors")
    if not entries:
        return DEFAULT_DETECTORS
    detectors: list[Detector] = []
    for entry in entries:
        try:
            detectors.append(
                Detector(
                    name=str(entry["name"]).lower(),
                    regex=re.compile(str(entry["pattern"])),
                    priority=int(entry.get("priority", 10)),
                )
            )
        except (KeyError, re.error) as exc:
            raise PolicyError(f"invalid detector entry {entry!r}: {exc}") from exc
    return tuple(detectors)


def iter_strings(value: Any) -> Iterator[str]:
    """Yield every string nested in a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_strings(item)


def build_engine(
    *,
    mode: str = "placeholder",
    categories: Iterable[str] | None = None,
    policy_file: str | None = None,
    salt: str = "llm-gateway-pii",
) -> PIIEngine:
    """Factory used by the application and tests."""
    enabled = frozenset(c.lower() for c in categories) if categories else None
    return PIIEngine(
        detectors=load_detectors(policy_file),
        mode=mode,
        enabled_categories=enabled,
        salt=salt,
    )
