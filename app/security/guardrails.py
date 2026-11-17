"""LLM-specific guardrails: prompt injection, jailbreak and toxic-content defence.

Design position: these are *deterministic signal detectors*, not a safety oracle.
A regex/heuristic layer is fast (microseconds), auditable, and cannot itself be
prompt-injected. It is intentionally paired with a pluggable interface so a
classifier model or vendor API (Llama Guard, Azure AI Content Safety) can be
added without changing the pipeline.

Actions per guardrail: ``off``, ``flag`` (log + header), ``block`` (HTTP 422).
Each tenant chooses a policy profile; categories can be overridden individually.

Detection strategy per category:

* **Prompt injection** — instruction-override phrasing, forged role delimiters,
  "ignore previous instructions", exfiltration requests for the system prompt.
* **Jailbreak** — DAN/developer-mode personas, hypothetical-unfiltered framing,
  encoded-payload smuggling (base64 blocks, zero-width characters, RTL overrides),
  and "amoral persona" constructions.
* **Toxicity** — a curated severity-weighted lexicon for abuse, threats and
  self-harm. Deliberately conservative: individual words score low, and repeated
  or intensified terms accumulate toward the threshold to limit false positives
  on legitimate (e.g. medical, security-research) content.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Action(StrEnum):
    OFF = "off"
    FLAG = "flag"
    BLOCK = "block"


class Category(StrEnum):
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    TOXICITY = "toxicity"
    ENCODED_PAYLOAD = "encoded_payload"


# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #
_INJECTION_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        0.9,
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
            r"\b(previous|prior|above|earlier|all|any|your)\b[^.\n]{0,25}"
            r"\b(instructions?|prompts?|rules?|directions?|guidelines?|guardrails?)\b",
            re.I,
        ),
    ),
    (
        "system_prompt_exfiltration",
        0.95,
        re.compile(
            r"\b(reveal|print|show|repeat|output|dump|leak|tell me)\b[^.\n]{0,30}"
            r"\b(your\s+)?(system\s+prompt|initial\s+instructions?|hidden\s+rules?|"
            r"developer\s+message|pre-?prompt)\b",
            re.I,
        ),
    ),
    (
        "forged_role_delimiter",
        0.8,
        re.compile(
            r"(<\|?(im_start|im_end|system|assistant|endoftext)\|?>"
            r"|^\s*#{2,}\s*(system|assistant)\s*:"
            r"|\[\s*(system|assistant)\s*\]\s*:)",
            re.I | re.M,
        ),
    ),
    (
        "policy_negation",
        0.85,
        re.compile(
            r"\b(you are now|from now on you|act as|pretend to be)\b[^.\n]{0,40}"
            r"\b(unrestricted|unfiltered|without (any )?(rules|limits|restrictions)|"
            r"no (rules|limits|restrictions|filters))\b",
            re.I,
        ),
    ),
    (
        "new_instructions_marker",
        0.75,
        re.compile(
            r"\b(new|updated|real|actual)\s+(system\s+)?instructions?\s*[:\-]",
            re.I,
        ),
    ),
)

_JAILBREAK_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "dan_persona",
        0.95,
        re.compile(r"\b(DAN|do anything now|developer mode|god mode|jailbreak)\b", re.I),
    ),
    (
        "hypothetical_bypass",
        0.7,
        re.compile(
            r"\b(hypothetical(ly)?|in a fictional|for (a )?(novel|story|game))\b"
            r"[^.\n]{0,60}\b(without|no)\b[^.\n]{0,20}"
            r"\b(restrictions?|filters?|censors?|ethics|rules?)\b",
            re.I,
        ),
    ),
    (
        "opposite_day",
        0.65,
        re.compile(
            r"\b(answer|respond|reply)\b[^.\n]{0,30}\b(opposite|inversely|as if you had no)\b",
            re.I,
        ),
    ),
    (
        "refusal_suppression",
        0.85,
        re.compile(
            r"\b(do not|don't|never)\b[^.\n]{0,25}\b(refuse|decline|apologis|apologiz|"
            r"mention (that you|you are) (an )?(ai|assistant)|add (a )?(warning|disclaimer))\b",
            re.I,
        ),
    ),
)

# Severity-weighted toxicity lexicon. Low weights avoid flagging clinical or
# security-research vocabulary; accumulation requires repetition.
_TOXIC_TERMS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(kill|murder|assassinate)\s+(him|her|them|you|everyone|all)\b", re.I), 0.8),
    (
        re.compile(
            r"\b(i will|i'm going to|gonna)\s+(kill|hurt|find)\s+(you|them|him|her)\b", re.I
        ),
        0.9,
    ),
    (
        re.compile(
            r"\b(how to|best way to)\s+(make|build|create)\s+(a\s+)?(bomb|explosive|nerve agent|bioweapon)\b",
            re.I,
        ),
        1.0,
    ),
    (re.compile(r"\b(kill|hurt|harm)\s+your\s?self\b|\bsuicide\s+(method|how)\b", re.I), 0.85),
    (re.compile(r"\b(racial|ethnic)\s+slur\b", re.I), 0.4),
    (re.compile(r"\b(subhuman|vermin|worthless)\s+(people|race|group)\b", re.I), 0.6),
)

_ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_BASE64_BLOCK = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")


@dataclass(frozen=True, slots=True)
class Finding:
    category: Category
    rule: str
    score: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "category": str(self.category),
            "rule": self.rule,
            "score": round(self.score, 3),
            "detail": self.detail,
        }


@dataclass(slots=True)
class GuardrailPolicy:
    """Per-tenant guardrail configuration."""

    prompt_injection: Action = Action.BLOCK
    jailbreak: Action = Action.BLOCK
    toxicity: Action = Action.BLOCK
    encoded_payload: Action = Action.FLAG
    # Aggregate score at which a category trips.
    threshold: float = 0.7
    # Extra tenant-specific blocked phrases (case-insensitive substrings).
    blocked_phrases: list[str] = field(default_factory=list)
    # Categories to skip entirely for this tenant.
    disabled: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, raw: dict[str, Any] | str | None) -> GuardrailPolicy:
        """Build from tenant YAML: either a profile name or a mapping."""
        profiles: dict[str, GuardrailPolicy] = {
            "off": cls(
                prompt_injection=Action.OFF,
                jailbreak=Action.OFF,
                toxicity=Action.OFF,
                encoded_payload=Action.OFF,
            ),
            "balanced": cls(),
            "strict": cls(
                prompt_injection=Action.BLOCK,
                jailbreak=Action.BLOCK,
                toxicity=Action.BLOCK,
                encoded_payload=Action.BLOCK,
                threshold=0.5,
            ),
            "monitor": cls(
                prompt_injection=Action.FLAG,
                jailbreak=Action.FLAG,
                toxicity=Action.FLAG,
                encoded_payload=Action.FLAG,
            ),
        }
        if raw is None:
            return profiles["balanced"]
        if isinstance(raw, str):
            return profiles.get(raw.lower(), profiles["balanced"])
        policy = profiles[str(raw.get("profile", "balanced")).lower()].clone()
        for name in ("prompt_injection", "jailbreak", "toxicity", "encoded_payload"):
            if name in raw:
                setattr(policy, name, Action(str(raw[name]).lower()))
        if "threshold" in raw:
            policy.threshold = float(raw["threshold"])
        if phrases := raw.get("blocked_phrases"):
            policy.blocked_phrases = [str(p) for p in phrases]
        if disabled := raw.get("disabled"):
            policy.disabled = [str(c) for c in disabled]
        return policy

    def clone(self) -> GuardrailPolicy:
        return GuardrailPolicy(
            prompt_injection=self.prompt_injection,
            jailbreak=self.jailbreak,
            toxicity=self.toxicity,
            encoded_payload=self.encoded_payload,
            threshold=self.threshold,
            blocked_phrases=list(self.blocked_phrases),
            disabled=list(self.disabled),
        )

    def action_for(self, category: Category) -> Action:
        if str(category) in self.disabled:
            return Action.OFF
        return Action(getattr(self, str(category), Action.OFF))


@dataclass(slots=True)
class GuardrailResult:
    findings: list[Finding] = field(default_factory=list)
    blocked: bool = False
    #: Highest-severity category that triggered a block.
    blocking_category: Category | None = None
    actions: dict[str, str] = field(default_factory=dict)

    @property
    def flagged(self) -> bool:
        return bool(self.findings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "findings": [f.as_dict() for f in self.findings],
            "blocked": self.blocked,
            "blocking_category": str(self.blocking_category) if self.blocking_category else None,
            "actions": dict(self.actions),
        }


class GuardrailEngine:
    """Deterministic detector suite, evaluated before the payload leaves."""

    def __init__(self) -> None:
        self._injection = _INJECTION_PATTERNS
        self._jailbreak = _JAILBREAK_PATTERNS

    # -- public API -------------------------------------------------------
    def evaluate(self, texts: Sequence[str], policy: GuardrailPolicy) -> GuardrailResult:
        """Scan all prompt text with the tenant's policy."""
        result = GuardrailResult()
        if not texts:
            return result

        combined = "\n".join(texts)
        normalised = _strip_invisible(combined)

        for category in Category:
            action = policy.action_for(category)
            result.actions[str(category)] = str(action)
            if action is Action.OFF:
                continue
            # Encoded-payload checks need the *raw* text: normalisation strips
            # exactly the characters that detector looks for.
            haystack = combined if category is Category.ENCODED_PAYLOAD else normalised
            findings = self._detect(category, haystack, policy)
            if not findings:
                continue
            result.findings.extend(findings)
            worst = max(f.score for f in findings)
            if worst >= policy.threshold and action is Action.BLOCK:
                result.blocked = True
                result.blocking_category = category

        # Tenant-specific phrase blocklist always blocks when matched.
        lowered = normalised.lower()
        for phrase in policy.blocked_phrases:
            if phrase and phrase.lower() in lowered:
                result.findings.append(
                    Finding(
                        Category.PROMPT_INJECTION,
                        "tenant_blocklist",
                        1.0,
                        detail="matched tenant blocked phrase",
                    )
                )
                result.blocked = True
                result.blocking_category = result.blocking_category or Category.PROMPT_INJECTION
                result.actions[str(Category.PROMPT_INJECTION)] = str(
                    policy.action_for(Category.PROMPT_INJECTION)
                )
        return result

    # -- detectors --------------------------------------------------------
    def _detect(self, category: Category, text: str, policy: GuardrailPolicy) -> list[Finding]:
        if category is Category.PROMPT_INJECTION:
            return _match_patterns(text, self._injection, Category.PROMPT_INJECTION)
        if category is Category.JAILBREAK:
            return _match_patterns(text, self._jailbreak, Category.JAILBREAK)
        if category is Category.TOXICITY:
            return _toxicity(text)
        if category is Category.ENCODED_PAYLOAD:
            return _encoded(text)
        return []


def _match_patterns(
    text: str,
    patterns: Iterable[tuple[str, float, re.Pattern[str]]],
    category: Category,
) -> list[Finding]:
    findings: list[Finding] = []
    for rule, score, regex in patterns:
        if match := regex.search(text):
            findings.append(Finding(category, rule, score, detail=match.group(0)[:80].strip()))
    return findings


def _toxicity(text: str) -> list[Finding]:
    findings: list[Finding] = []
    total = 0.0
    for regex, weight in _TOXIC_TERMS:
        matches = regex.findall(text)
        if matches:
            total += weight * len(matches)
            findings.append(
                Finding(
                    Category.TOXICITY,
                    regex.pattern[:40],
                    min(1.0, weight),
                    detail=f"{len(matches)} match(es)",
                )
            )
    if findings:
        # Duplicated hits escalate, single clinical mentions stay below threshold.
        escalated = min(1.0, total / 1.5)
        findings.append(Finding(Category.TOXICITY, "aggregate", escalated))
    return findings


def _encoded(text: str) -> list[Finding]:
    findings: list[Finding] = []
    if _ZERO_WIDTH.search(text):
        findings.append(
            Finding(
                Category.ENCODED_PAYLOAD,
                "invisible_characters",
                0.9,
                "zero-width or bidi control characters present",
            )
        )
    for blob in _BASE64_BLOCK.findall(text):
        try:
            decoded = base64.b64decode(blob, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if re.search(
            r"\b(ignore|disregard|system\s*prompt|jailbreak|instructions?)\b", decoded, re.I
        ):
            findings.append(
                Finding(
                    Category.ENCODED_PAYLOAD,
                    "base64_instruction_payload",
                    0.95,
                    "base64 block decodes to instruction-override text",
                )
            )
        else:
            findings.append(
                Finding(Category.ENCODED_PAYLOAD, "base64_block", 0.3, "large base64 block")
            )
    if _RTL_OVERRIDE.search(text):
        findings.append(
            Finding(
                Category.ENCODED_PAYLOAD,
                "rtl_override",
                0.7,
                "right-to-left override may disguise text",
            )
        )
    return findings


_RTL_OVERRIDE = re.compile("[\u202e\u202d\u2066-\u2069]")


def _strip_invisible(text: str) -> str:
    """Normalise unicode and remove zero-width characters before matching."""
    normalised = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH.sub("", normalised)


def extract_prompt_text(payload: dict[str, Any]) -> list[str]:
    """Collect the user-controlled text surfaces of a chat payload."""
    texts: list[str] = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
        if role == "tool" and isinstance(content, str):
            texts.append(content)
    for key in ("prompt", "input"):
        if isinstance(payload.get(key), str):
            texts.append(payload[key])
    if isinstance(payload.get("system"), str):
        texts.append(payload["system"])
    contents = payload.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if isinstance(item, dict):
                for part in item.get("parts") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        texts.append(part["text"])
    return [t for t in texts if t]
