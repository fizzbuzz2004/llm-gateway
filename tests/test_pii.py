"""Unit tests for the PII engine and payload scrubber."""

from __future__ import annotations

import pytest

from app.governance.pii import (
    PIIEngine,
    PolicyError,
    build_engine,
    iban_valid,
    luhn_valid,
    phone_valid,
)
from app.governance.scrubber import scrub_chat_payload


def categories(report) -> set[str]:
    return set(report.counts)


# --------------------------------------------------------------------------- #
# Validators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "card,valid",
    [
        ("4111111111111111", True),
        ("5500005555555559", True),
        ("4111111111111112", False),
        ("1234", False),
    ],
)
def test_luhn(card: str, valid: bool) -> None:
    assert luhn_valid(card) is valid


@pytest.mark.parametrize(
    "iban,valid",
    [
        ("DE89370400440532013000", True),
        ("GB82WEST12345698765432", True),
        ("DE89370400440532013001", False),
        ("not-an-iban", False),
    ],
)
def test_iban(iban: str, valid: bool) -> None:
    assert iban_valid(iban) is valid


def test_phone_rejects_long_card_like_runs() -> None:
    assert phone_valid("+49 171 1234567") is True
    assert phone_valid("4111111111111111") is False


# --------------------------------------------------------------------------- #
# Text redaction
# --------------------------------------------------------------------------- #
def test_redacts_all_core_categories() -> None:
    engine = build_engine()
    text = (
        "Contact jane.doe@acme.de or +49 171 1234567. "
        "IBAN DE89 3704 0044 0532 0130 00, card 4111 1111 1111 1111, "
        "SSN 123-45-6789, host 10.0.0.7."
    )
    redacted, report = engine.redact_text(text)
    assert "jane.doe@acme.de" not in redacted
    assert "4111" not in redacted
    assert "123-45-6789" not in redacted
    assert "10.0.0.7" not in redacted
    assert {"email", "iban", "credit_card", "ssn", "ipv4"} <= categories(report)


def test_placeholder_numbering_is_stable_and_incremental() -> None:
    engine = build_engine()
    redacted, _ = engine.redact_text("a@b.com then c@d.com")
    assert redacted == "[EMAIL_1] then [EMAIL_2]"


def test_clean_text_is_untouched() -> None:
    engine = build_engine()
    cleaned, report = engine.redact_text("The quick brown fox jumps over the lazy dog.")
    assert cleaned == "The quick brown fox jumps over the lazy dog."
    assert report.total == 0


def test_mask_mode_preserves_shape() -> None:
    engine = build_engine(mode="mask")
    redacted, _ = engine.redact_text("mail me at john.smith@example.com")
    assert "john.smith" not in redacted
    assert "@" in redacted and redacted.endswith(".com")


def test_hash_mode_is_deterministic() -> None:
    engine = build_engine(mode="hash")
    first, _ = engine.redact_text("a@b.com")
    second, _ = engine.redact_text("a@b.com")
    assert first == second
    assert first.startswith("<EMAIL:") and first.endswith(">")


def test_category_filter_limits_detection() -> None:
    engine = build_engine(categories=["email"])
    redacted, report = engine.redact_text("a@b.com +49 171 1234567")
    assert "a@b.com" not in redacted
    assert "+49 171 1234567" in redacted
    assert categories(report) == {"email"}


def test_nested_values_are_redacted() -> None:
    engine = build_engine()
    value = {"outer": [{"inner": "x@y.com"}], "n": 5, "flag": True}
    result = engine.redact_value(value)
    assert result["outer"][0]["inner"] == "[EMAIL_1]"
    assert result["n"] == 5 and result["flag"] is True


def test_unknown_mode_rejected() -> None:
    with pytest.raises(PolicyError):
        PIIEngine(mode="nonsense")


def test_overlapping_matches_do_not_corrupt_output() -> None:
    engine = build_engine()
    # An 18-digit card-like string must not also be mangled by the phone detector.
    redacted, report = engine.redact_text("4111111111111111")
    assert redacted.count("[") == 1
    assert report.total == 1


# --------------------------------------------------------------------------- #
# Payload scrubber
# --------------------------------------------------------------------------- #
def test_chat_payload_roles_preserved() -> None:
    engine = build_engine()
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "My email is bob@example.org"},
        ],
    }
    result = scrub_chat_payload(payload, engine)
    messages = result.payload["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == "You are helpful."
    assert "bob@example.org" not in messages[1]["content"]
    assert result.redactions == 1


def test_multimodal_content_blocks_scrubbed() -> None:
    engine = build_engine()
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "call 030 12345678"},
                    {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                ],
            }
        ]
    }
    result = scrub_chat_payload(payload, engine)
    blocks = result.payload["messages"][0]["content"]
    assert "030 12345678" not in blocks[0]["text"]
    assert blocks[1]["image_url"]["url"] == "https://x/y.png"


def test_anthropic_system_blocks_scrubbed() -> None:
    engine = build_engine()
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "system": [{"type": "text", "text": "internal ref jane@corp.io"}],
    }
    result = scrub_chat_payload(payload, engine)
    assert "jane@corp.io" not in result.payload["system"][0]["text"]


def test_structure_and_numeric_fields_untouched() -> None:
    engine = build_engine()
    payload = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
    }
    result = scrub_chat_payload(payload, engine)
    assert result.payload["temperature"] == 0.2
    assert result.payload["model"] == "gpt-4o"
