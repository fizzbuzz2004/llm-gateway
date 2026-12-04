//! Unit tests for the PII engine and payload scrubber.
//!
//! Covers detector validators, redaction modes and payload scrubbing.
use llm_gateway::pii::{build_engine, iban_valid, luhn_valid, phone_valid, PiiEngine, PiiMode};
use llm_gateway::scrubber::scrub_chat_payload;
use serde_json::{json, Map, Value};

fn engine() -> PiiEngine {
    build_engine("placeholder", None, None, "test-salt").expect("default engine")
}

fn categories(report: &llm_gateway::pii::RedactionReport) -> Vec<String> {
    report.counts.keys().cloned().collect()
}

// ---------------------------------------------------------------- validators

#[test]
fn luhn_checks() {
    assert!(luhn_valid("4111111111111111"));
    assert!(luhn_valid("5500005555555559"));
    assert!(!luhn_valid("4111111111111112"));
    assert!(!luhn_valid("1234"));
}

#[test]
fn iban_checks() {
    assert!(iban_valid("DE89370400440532013000"));
    assert!(iban_valid("GB82WEST12345698765432"));
    assert!(!iban_valid("DE89370400440532013001"));
    assert!(!iban_valid("not-an-iban"));
}

#[test]
fn phone_rejects_long_card_like_runs() {
    assert!(phone_valid("+49 171 1234567"));
    assert!(!phone_valid("4111111111111111"));
}

// ------------------------------------------------------------ text redaction

#[test]
fn redacts_all_core_categories() {
    let mut engine = engine();
    let text = "Contact jane.doe@acme.de or +49 171 1234567. \
                IBAN DE89 3704 0044 0532 0130 00, card 4111 1111 1111 1111, \
                SSN 123-45-6789, host 10.0.0.7.";
    let (redacted, report) = engine.redact_text(text);
    assert!(!redacted.contains("jane.doe@acme.de"));
    assert!(!redacted.contains("4111"));
    assert!(!redacted.contains("123-45-6789"));
    assert!(!redacted.contains("10.0.0.7"));
    let found = categories(&report);
    for expected in ["email", "iban", "credit_card", "ssn", "ipv4"] {
        assert!(
            found.iter().any(|category| category == expected),
            "missing {expected} in {found:?}"
        );
    }
}

#[test]
fn placeholder_numbering_is_stable_and_incremental() {
    let mut engine = engine();
    let (redacted, _) = engine.redact_text("a@b.com then c@d.com");
    assert_eq!(redacted, "[EMAIL_1] then [EMAIL_2]");
}

#[test]
fn clean_text_is_untouched() {
    let mut engine = engine();
    let text = "The quick brown fox jumps over the lazy dog.";
    let (cleaned, report) = engine.redact_text(text);
    assert_eq!(cleaned, text);
    assert_eq!(report.total, 0);
}

#[test]
fn mask_mode_preserves_shape() {
    let mut masked = build_engine("mask", None, None, "test-salt").expect("mask engine");
    let (redacted, _) = masked.redact_text("mail me at john.smith@example.com");
    assert!(!redacted.contains("john.smith"));
    assert!(redacted.contains('@'));
    assert!(redacted.ends_with(".com"));
}

#[test]
fn hash_mode_is_deterministic() {
    let mut hashed = build_engine("hash", None, None, "test-salt").expect("hash engine");
    let (first, _) = hashed.redact_text("a@b.com");
    let (second, _) = hashed.redact_text("a@b.com");
    assert_eq!(first, second);
    assert!(first.starts_with("<EMAIL:") && first.ends_with('>'));
}

#[test]
fn category_filter_limits_detection() {
    let mut filtered = build_engine("placeholder", Some(vec!["email".into()]), None, "test-salt")
        .expect("filtered engine");
    let (redacted, report) = filtered.redact_text("a@b.com +49 171 1234567");
    assert!(!redacted.contains("a@b.com"));
    assert!(redacted.contains("+49 171 1234567"));
    assert_eq!(categories(&report), vec!["email".to_string()]);
}

#[test]
fn nested_values_are_redacted() {
    let mut engine = engine();
    let value = json!({"outer": [{"inner": "x@y.com"}], "n": 5, "flag": true});
    let mut report = llm_gateway::pii::RedactionReport::default();
    let result = engine.redact_value(&value, &mut report);
    assert_eq!(result["outer"][0]["inner"], "[EMAIL_1]");
    assert_eq!(result["n"], 5);
    assert_eq!(result["flag"], true);
}

#[test]
fn unknown_mode_rejected() {
    assert!(PiiEngine::with_mode("nonsense").is_err());
    assert!(PiiMode::parse("nonsense").is_err());
}

#[test]
fn overlapping_matches_do_not_corrupt_output() {
    let mut engine = engine();
    let (redacted, report) = engine.redact_text("4111111111111111");
    assert_eq!(redacted.matches('[').count(), 1);
    assert_eq!(report.total, 1);
}

// --------------------------------------------------------- payload scrubber

#[test]
fn chat_payload_roles_preserved() {
    let mut engine = engine();
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "My email is bob@example.org"},
        ],
    }))
    .unwrap();
    let result = scrub_chat_payload(&payload, &mut engine);
    let messages = result.payload["messages"].as_array().unwrap();
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[1]["role"], "user");
    assert_eq!(messages[0]["content"], "You are helpful.");
    assert!(!messages[1]["content"]
        .as_str()
        .unwrap()
        .contains("bob@example.org"));
    assert_eq!(result.redactions(), 1);
}

#[test]
fn multimodal_content_blocks_scrubbed() {
    let mut engine = engine();
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "call 030 12345678"},
                {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
            ],
        }],
    }))
    .unwrap();
    let result = scrub_chat_payload(&payload, &mut engine);
    let blocks = result.payload["messages"][0]["content"].as_array().unwrap();
    assert!(!blocks[0]["text"].as_str().unwrap().contains("030 12345678"));
    assert_eq!(blocks[1]["image_url"]["url"], "https://x/y.png");
}

#[test]
fn anthropic_system_blocks_scrubbed() {
    let mut engine = engine();
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "system": [{"type": "text", "text": "internal ref jane@corp.io"}],
    }))
    .unwrap();
    let result = scrub_chat_payload(&payload, &mut engine);
    assert!(!result.payload["system"][0]["text"]
        .as_str()
        .unwrap()
        .contains("jane@corp.io"));
}

#[test]
fn structure_and_numeric_fields_untouched() {
    let mut engine = engine();
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
    }))
    .unwrap();
    let result = scrub_chat_payload(&payload, &mut engine);
    assert_eq!(result.payload["temperature"], 0.2);
    assert_eq!(result.payload["model"], "gpt-4o");
}
