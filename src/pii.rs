//! Deterministic PII detection and redaction.
use hmac::{Hmac, Mac};
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};
use sha2::Sha256;
use std::collections::{BTreeMap, HashMap};

pub static EMAIL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}").unwrap()
});
pub static PHONE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:\+|00)\d{1,3}[\s.\-]?(?:\(\d{1,5}\)[\s.\-]?)?(?:\d{2,5}[\s.\-]?){2,4}\d{1,4}")
        .unwrap()
});
pub static PHONE_NATIONAL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:0\d{1,4}[\s.\-/]\d{3,4}[\s.\-/]?\d{3,8}|\d{3}[\s.\-/]\d{3}[\s.\-/]\d{4})")
        .unwrap()
});
pub static IBAN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?").unwrap()
});
pub static CARD_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?:\d[ -]?){12,18}\d").unwrap());
pub static IPV4_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)").unwrap()
});
pub static SSN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\d{3}-\d{2}-\d{4}").unwrap());
pub static SECRET_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?:sk-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,})",
    )
    .unwrap()
});

/// Boundary predicate applied to the character immediately outside a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    None,
    NotDigit,
    NotWord,
    NotWordOrPlus,
    NotWordDotPlusMinus,
    NotAlnum,
    NotDigitOrDot,
}

impl Boundary {
    fn allows(self, ch: Option<char>) -> bool {
        let Some(ch) = ch else { return true };
        match self {
            Boundary::None => true,
            Boundary::NotDigit => !ch.is_ascii_digit(),
            Boundary::NotWord => !is_word(ch),
            Boundary::NotWordOrPlus => !is_word(ch) && ch != '+',
            Boundary::NotWordDotPlusMinus => !is_word(ch) && !matches!(ch, '.' | '+' | '-'),
            Boundary::NotAlnum => !ch.is_ascii_alphanumeric(),
            Boundary::NotDigitOrDot => !ch.is_ascii_digit() && ch != '.',
        }
    }
}

fn is_word(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn char_before(text: &str, index: usize) -> Option<char> {
    text[..index].chars().next_back()
}

fn char_at(text: &str, index: usize) -> Option<char> {
    text[index..].chars().next()
}

const CARD_PREFIXES: [char; 5] = ['4', '5', '6', '3', '2'];

pub fn luhn_valid(number: &str) -> bool {
    let digits: Vec<u32> = number.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    let leading = char::from_digit(digits[0], 10).unwrap_or('0');
    if !CARD_PREFIXES.contains(&leading) {
        return false;
    }
    let parity = digits.len() % 2;
    let mut checksum = 0u32;
    for (index, mut digit) in digits.into_iter().enumerate() {
        if index % 2 == parity {
            digit *= 2;
            if digit > 9 {
                digit -= 9;
            }
        }
        checksum += digit;
    }
    checksum % 10 == 0
}

pub fn iban_valid(raw: &str) -> bool {
    let compact: String = raw
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_uppercase();
    if !(15..=34).contains(&compact.len()) {
        return false;
    }
    let first: Vec<char> = compact.chars().take(2).collect();
    if !first.iter().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let rearranged: String = format!(
        "{}{}",
        compact.chars().skip(4).collect::<String>(),
        compact.chars().take(4).collect::<String>()
    );
    let mut numeric = String::new();
    for ch in rearranged.chars() {
        if let Some(digit) = ch.to_digit(36) {
            numeric.push_str(&digit.to_string());
        }
    }
    if numeric.is_empty() {
        return false;
    }
    // MOD-97 over a decimal string, chunked to avoid big-integer allocation.
    let mut remainder: u32 = 0;
    for ch in numeric.chars() {
        if let Some(digit) = ch.to_digit(10) {
            remainder = (remainder * 10 + digit) % 97;
        } else {
            return false;
        }
    }
    remainder == 1
}

pub fn phone_valid(raw: &str) -> bool {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if !(7..=15).contains(&digits.len()) {
        return false;
    }
    !(digits.len() >= 13 && luhn_valid(&digits))
}

#[derive(Debug, Clone)]
pub struct Detector {
    pub name: String,
    pub regex: Regex,
    pub validator: Option<fn(&str) -> bool>,
    pub priority: i32,
    pub before: Boundary,
    pub after: Boundary,
}

fn detector(
    name: &str,
    regex: &Lazy<Regex>,
    validator: Option<fn(&str) -> bool>,
    priority: i32,
    before: Boundary,
    after: Boundary,
) -> Detector {
    Detector {
        name: name.to_string(),
        regex: (*regex).clone(),
        validator,
        priority,
        before,
        after,
    }
}

/// Built-in detectors in declaration order.
pub fn default_detectors() -> Vec<Detector> {
    vec![
        detector(
            "secret",
            &SECRET_RE,
            None,
            100,
            Boundary::NotAlnum,
            Boundary::None,
        ),
        detector(
            "iban",
            &IBAN_RE,
            Some(iban_valid),
            90,
            Boundary::NotWord,
            Boundary::NotWord,
        ),
        detector(
            "credit_card",
            &CARD_RE,
            Some(luhn_valid),
            80,
            Boundary::NotDigit,
            Boundary::NotDigit,
        ),
        detector(
            "email",
            &EMAIL_RE,
            None,
            70,
            Boundary::NotWordDotPlusMinus,
            Boundary::NotWord,
        ),
        detector(
            "ssn",
            &SSN_RE,
            None,
            60,
            Boundary::NotDigit,
            Boundary::NotDigit,
        ),
        detector(
            "phone",
            &PHONE_RE,
            Some(phone_valid),
            50,
            Boundary::NotWordOrPlus,
            Boundary::NotWord,
        ),
        detector(
            "phone",
            &PHONE_NATIONAL_RE,
            Some(phone_valid),
            45,
            Boundary::NotWordOrPlus,
            Boundary::NotWord,
        ),
        detector(
            "ipv4",
            &IPV4_RE,
            None,
            30,
            Boundary::NotDigitOrDot,
            Boundary::None,
        ),
    ]
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub category: String,
    pub start: usize,
    pub end: usize,
    pub value: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RedactionReport {
    pub counts: BTreeMap<String, i64>,
    pub total: i64,
    pub blocked: bool,
}

impl RedactionReport {
    pub fn add(&mut self, category: &str) {
        *self.counts.entry(category.to_string()).or_insert(0) += 1;
        self.total += 1;
    }

    pub fn merge(&mut self, other: &RedactionReport) {
        for (category, count) in &other.counts {
            *self.counts.entry(category.clone()).or_insert(0) += count;
        }
        self.total += other.total;
    }

    pub fn as_value(&self) -> Value {
        serde_json::json!({ "total": self.total, "counts": self.counts })
    }
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct PolicyError(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiMode {
    Placeholder,
    Mask,
    Hash,
}

impl PiiMode {
    pub fn parse(mode: &str) -> Result<Self, PolicyError> {
        match mode {
            "placeholder" => Ok(Self::Placeholder),
            "mask" => Ok(Self::Mask),
            "hash" => Ok(Self::Hash),
            other => Err(PolicyError(format!("unsupported redaction mode: {other}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PiiEngine {
    pub detectors: Vec<Detector>,
    pub mode: PiiMode,
    pub enabled_categories: Option<Vec<String>>,
    pub salt: String,
    pub mask_char: char,
    counters: HashMap<String, i64>,
}

impl PiiEngine {
    pub fn new(
        detectors: Vec<Detector>,
        mode: PiiMode,
        enabled_categories: Option<Vec<String>>,
        salt: impl Into<String>,
    ) -> Self {
        Self {
            detectors,
            mode,
            enabled_categories,
            salt: salt.into(),
            mask_char: '*',
            counters: HashMap::new(),
        }
    }

    pub fn with_mode(mode: &str) -> Result<Self, PolicyError> {
        Ok(Self::new(
            default_detectors(),
            PiiMode::parse(mode)?,
            None,
            "llm-gateway-pii",
        ))
    }

    fn priority(&self, category: &str) -> i32 {
        self.detectors
            .iter()
            .find(|d| d.name == category)
            .map(|d| d.priority)
            .unwrap_or(0)
    }

    /// Return validated, non-overlapping findings sorted by position.
    pub fn detect(&self, text: &str) -> Vec<Finding> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<Finding> = Vec::new();
        for detector in &self.detectors {
            if let Some(enabled) = &self.enabled_categories {
                if !enabled.iter().any(|c| c == &detector.name) {
                    continue;
                }
            }
            for m in detector.regex.find_iter(text) {
                if !detector.before.allows(char_before(text, m.start())) {
                    continue;
                }
                if !detector.after.allows(char_at(text, m.end())) {
                    continue;
                }
                // IPv4 also rejects a following ".digit" (version-like strings).
                if detector.name == "ipv4"
                    && char_at(text, m.end()) == Some('.')
                    && char_before(text, m.end() + 1).map(|c| c.is_ascii_digit()) == Some(true)
                {
                    continue;
                }
                let value = m.as_str();
                if let Some(validator) = detector.validator {
                    if !validator(value) {
                        continue;
                    }
                }
                let stripped = value.trim_end_matches(['.', ',', ';', ':', ')', ']', '}']);
                if stripped.chars().count() < 5 {
                    continue;
                }
                candidates.push(Finding {
                    category: detector.name.to_string(),
                    start: m.start(),
                    end: m.start() + stripped.len(),
                    value: stripped.to_string(),
                });
            }
        }
        candidates.sort_by(|a, b| {
            let pa = self.priority(&a.category);
            let pb = self.priority(&b.category);
            pb.cmp(&pa)
                .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
                .then_with(|| a.start.cmp(&b.start))
        });
        let mut chosen: Vec<Finding> = Vec::new();
        let mut occupied: Vec<(usize, usize)> = Vec::new();
        for finding in candidates {
            if occupied
                .iter()
                .any(|(start, end)| finding.start < *end && finding.end > *start)
            {
                continue;
            }
            occupied.push((finding.start, finding.end));
            chosen.push(finding);
        }
        chosen.sort_by_key(|f| f.start);
        chosen
    }

    fn token(&mut self, category: &str) -> String {
        if self.mode == PiiMode::Placeholder {
            let counter = self.counters.entry(category.to_string()).or_insert(0);
            *counter += 1;
            return format!("[{}]", format!("{category}_{counter}").to_uppercase());
        }
        format!("[{}_REDACTED]", category.to_uppercase())
    }

    fn pseudonym(&self, category: &str, value: &str) -> String {
        type HmacSha256 = Hmac<Sha256>;
        let mut mac = HmacSha256::new_from_slice(self.salt.as_bytes()).expect("hmac key");
        mac.update(value.as_bytes());
        let digest = mac.finalize().into_bytes();
        let hex = crate::tenants::hex_encode(&digest[..4]);
        format!("<{}:{}>", category.to_uppercase(), hex)
    }

    fn mask(&self, category: &str, value: &str) -> String {
        if category == "email" && value.contains('@') {
            let (local, domain) = value.split_once('@').unwrap_or((value, ""));
            let tld = domain.rsplit_once('.').map(|(_, t)| t).unwrap_or("");
            let head: String = local.chars().take(1).collect();
            return format!("{head}***@***.{tld}");
        }
        let chars: Vec<char> = value.chars().collect();
        let visible = (chars.len() / 4).clamp(1, 2);
        let head: String = chars.iter().take(visible).collect();
        let tail: String = chars
            .iter()
            .skip(chars.len().saturating_sub(visible))
            .collect();
        let masked = std::cmp::max(3, chars.len().saturating_sub(visible * 2));
        format!("{head}{}{tail}", self.mask_char.to_string().repeat(masked))
    }

    fn replacement(&mut self, finding: &Finding) -> String {
        match self.mode {
            PiiMode::Mask => self.mask(&finding.category, &finding.value),
            PiiMode::Hash => self.pseudonym(&finding.category, &finding.value),
            PiiMode::Placeholder => self.token(&finding.category),
        }
    }

    /// Redact a single string, returning the sanitised text and a report.
    pub fn redact_text(&mut self, text: &str) -> (String, RedactionReport) {
        let mut report = RedactionReport::default();
        if text.is_empty() {
            return (text.to_string(), report);
        }
        let findings = self.detect(text);
        if findings.is_empty() {
            return (text.to_string(), report);
        }
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        for finding in findings {
            out.push_str(&text[cursor..finding.start]);
            let replacement = self.replacement(&finding);
            out.push_str(&replacement);
            cursor = finding.end;
            report.add(&finding.category);
        }
        out.push_str(&text[cursor..]);
        (out, report)
    }

    /// Recursively redact strings inside dicts/lists/scalars.
    pub fn redact_value(&mut self, value: &Value, report: &mut RedactionReport) -> Value {
        match value {
            Value::String(text) => {
                let (redacted, sub) = self.redact_text(text);
                report.merge(&sub);
                Value::String(redacted)
            }
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .map(|item| self.redact_value(item, report))
                    .collect(),
            ),
            Value::Object(map) => {
                let mut out = Map::new();
                for (key, item) in map {
                    out.insert(key.clone(), self.redact_value(item, report));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }

    /// Reset placeholder numbering between payloads.
    pub fn reset(&mut self) {
        self.counters.clear();
    }
}

/// Build an engine from optional categories/policy file, mirroring `build_engine`.
pub fn build_engine(
    mode: &str,
    categories: Option<Vec<String>>,
    policy_file: Option<&std::path::Path>,
    salt: &str,
) -> Result<PiiEngine, PolicyError> {
    let enabled = categories.map(|list| list.iter().map(|c| c.to_lowercase()).collect());
    let detectors = load_detectors(policy_file)?;
    Ok(PiiEngine::new(
        detectors,
        PiiMode::parse(mode)?,
        enabled,
        salt,
    ))
}

/// Load custom detectors from YAML, falling back to the built-in policy.
pub fn load_detectors(policy_path: Option<&std::path::Path>) -> Result<Vec<Detector>, PolicyError> {
    let Some(path) = policy_path else {
        return Ok(default_detectors());
    };
    let text = std::fs::read_to_string(path)
        .map_err(|e| PolicyError(format!("cannot read PII policy: {e}")))?;
    let raw: Value = serde_yaml::from_str(&text)
        .map_err(|e| PolicyError(format!("invalid PII policy YAML: {e}")))?;
    let Some(entries) = raw.get("detectors").and_then(|v| v.as_array()) else {
        return Ok(default_detectors());
    };
    if entries.is_empty() {
        return Ok(default_detectors());
    }
    let mut detectors = Vec::new();
    for entry in entries {
        let name = entry
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| PolicyError("detector entry missing name".into()))?;
        let pattern = entry
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| PolicyError("detector entry missing pattern".into()))?;
        let priority = entry.get("priority").and_then(|v| v.as_i64()).unwrap_or(10) as i32;
        let compiled = Regex::new(pattern)
            .map_err(|e| PolicyError(format!("invalid detector pattern {pattern:?}: {e}")))?;
        detectors.push(Detector {
            name: name.to_lowercase(),
            regex: compiled,
            validator: None,
            priority,
            before: Boundary::None,
            after: Boundary::None,
        });
    }
    Ok(detectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> PiiEngine {
        PiiEngine::with_mode("placeholder").unwrap()
    }

    #[test]
    fn luhn_cases() {
        assert!(luhn_valid("4111111111111111"));
        assert!(luhn_valid("5500005555555559"));
        assert!(!luhn_valid("4111111111111112"));
        assert!(!luhn_valid("1234"));
    }

    #[test]
    fn iban_cases() {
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
        for category in ["email", "iban", "credit_card", "ssn", "ipv4"] {
            assert!(report.counts.contains_key(category), "missing {category}");
        }
    }

    #[test]
    fn placeholder_numbering_is_incremental() {
        let mut engine = engine();
        let (redacted, _) = engine.redact_text("a@b.com then c@d.com");
        assert_eq!(redacted, "[EMAIL_1] then [EMAIL_2]");
    }

    #[test]
    fn clean_text_is_untouched() {
        let mut engine = engine();
        let (cleaned, report) = engine.redact_text("The quick brown fox jumps over the lazy dog.");
        assert_eq!(cleaned, "The quick brown fox jumps over the lazy dog.");
        assert_eq!(report.total, 0);
    }

    #[test]
    fn mask_mode_preserves_shape() {
        let mut engine = PiiEngine::with_mode("mask").unwrap();
        let (redacted, _) = engine.redact_text("mail me at john.smith@example.com");
        assert!(!redacted.contains("john.smith"));
        assert!(redacted.contains('@'));
        assert!(redacted.ends_with(".com"));
    }

    #[test]
    fn hash_mode_is_deterministic() {
        let mut engine = PiiEngine::with_mode("hash").unwrap();
        let (first, _) = engine.redact_text("a@b.com");
        let (second, _) = engine.redact_text("a@b.com");
        assert_eq!(first, second);
        assert!(first.starts_with("<EMAIL:"));
        assert!(first.ends_with('>'));
    }

    #[test]
    fn category_filter_limits_detection() {
        let mut engine =
            build_engine("placeholder", Some(vec!["email".into()]), None, "s").unwrap();
        let (redacted, report) = engine.redact_text("a@b.com +49 171 1234567");
        assert!(!redacted.contains("a@b.com"));
        assert!(redacted.contains("+49 171 1234567"));
        assert_eq!(report.counts.len(), 1);
        assert!(report.counts.contains_key("email"));
    }

    #[test]
    fn nested_values_are_redacted() {
        let mut engine = engine();
        let value = serde_json::json!({"outer": [{"inner": "x@y.com"}], "n": 5, "flag": true});
        let mut report = RedactionReport::default();
        let result = engine.redact_value(&value, &mut report);
        assert_eq!(result["outer"][0]["inner"], "[EMAIL_1]");
        assert_eq!(result["n"], 5);
        assert_eq!(result["flag"], true);
    }

    #[test]
    fn unknown_mode_rejected() {
        assert!(PiiMode::parse("nonsense").is_err());
    }

    #[test]
    fn overlapping_matches_do_not_corrupt_output() {
        let mut engine = engine();
        let (redacted, report) = engine.redact_text("4111111111111111");
        assert_eq!(redacted.matches('[').count(), 1);
        assert_eq!(report.total, 1);
    }
}
