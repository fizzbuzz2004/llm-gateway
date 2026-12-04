use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

/// USD price per one million tokens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelRate {
    pub input: f64,
    pub output: f64,
    pub provider: &'static str,
    pub cached_input: Option<f64>,
}

pub static DEFAULT_RATE: ModelRate = ModelRate {
    input: 5.00,
    output: 15.00,
    provider: "unknown",
    cached_input: None,
};

fn rates() -> &'static HashMap<&'static str, ModelRate> {
    static RATES: OnceLock<HashMap<&'static str, ModelRate>> = OnceLock::new();
    RATES.get_or_init(|| {
        let mut m = HashMap::new();
        let r = |input, output, provider, cached| ModelRate {
            input,
            output,
            provider,
            cached_input: cached,
        };
        m.insert("gpt-4o", r(2.50, 10.00, "openai", Some(1.25)));
        m.insert("gpt-4o-mini", r(0.15, 0.60, "openai", Some(0.075)));
        m.insert("gpt-4.1", r(2.00, 8.00, "openai", Some(0.50)));
        m.insert("gpt-4.1-mini", r(0.40, 1.60, "openai", Some(0.10)));
        m.insert("o3-mini", r(1.10, 4.40, "openai", Some(0.55)));
        m.insert("claude-3-5-sonnet", r(3.00, 15.00, "anthropic", Some(0.30)));
        m.insert("claude-3-5-haiku", r(0.80, 4.00, "anthropic", Some(0.08)));
        m.insert("claude-sonnet-4", r(3.00, 15.00, "anthropic", Some(0.30)));
        m.insert("claude-opus-4", r(15.00, 75.00, "anthropic", Some(1.50)));
        m.insert("gemini-2.0-flash", r(0.10, 0.40, "gemini", Some(0.025)));
        m.insert("gemini-1.5-pro", r(1.25, 5.00, "gemini", Some(0.3125)));
        m.insert("gemini-1.5-flash", r(0.075, 0.30, "gemini", Some(0.01875)));
        m
    })
}

/// Model names from the price table, sorted for deterministic output.
pub fn model_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = rates().keys().copied().collect();
    names.sort_unstable();
    names
}

pub fn rate_for(model: &str) -> Option<&'static ModelRate> {
    rates().get(model)
}

/// Canonical table entry for a model, tolerating dated suffixes.
///
/// Exact names win; otherwise the longest matching prefix is used, so
/// `gpt-4o-2024-08-06` maps to `gpt-4o` and `gpt-4.1-mini` maps to
/// `gpt-4.1-mini` rather than `gpt-4.1`. Returns `None` for models that are not
/// in the price table at all.
pub fn canonical_model_name(model: &str) -> Option<&'static str> {
    let table = rates();
    if let Some((name, _)) = table.get_key_value(model) {
        return Some(name);
    }
    let mut names: Vec<&'static str> = table.keys().copied().collect();
    // Longest matching prefix wins, so gpt-4.1-mini beats gpt-4.1.
    names.sort_by_key(|name| std::cmp::Reverse(name.len()));
    names.into_iter().find(|name| model.starts_with(name))
}

/// Look up a rate, tolerating dated suffixes (`gpt-4o-2024-08-06`).
pub fn resolve_rate(model: &str) -> ModelRate {
    canonical_model_name(model)
        .and_then(|name| rates().get(name).copied())
        .unwrap_or(DEFAULT_RATE)
}

pub fn infer_provider(model: &str) -> String {
    let lowered = model.to_lowercase();
    for prefix in ["gpt-", "o1", "o3", "o4", "text-embedding"] {
        if lowered.starts_with(prefix) {
            return "openai".into();
        }
    }
    if lowered.starts_with("claude") {
        return "anthropic".into();
    }
    if lowered.starts_with("gemini") {
        return "gemini".into();
    }
    resolve_rate(model).provider.to_string()
}

/// Cheap provider-agnostic token estimate (~4 chars/token).
pub fn estimate_tokens(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    std::cmp::max(1, (text.chars().count() / 4) as i64)
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cached_tokens: i64,
}

impl Usage {
    pub fn total_tokens(&self) -> i64 {
        self.prompt_tokens + self.completion_tokens
    }
}

pub fn compute_cost_usd(model: &str, usage: Usage) -> f64 {
    let rate = resolve_rate(model);
    let billable_prompt = std::cmp::max(0, usage.prompt_tokens - usage.cached_tokens);
    let cached_rate = rate.cached_input.unwrap_or(rate.input);
    let cost = (billable_prompt as f64 * rate.input
        + usage.cached_tokens as f64 * cached_rate
        + usage.completion_tokens as f64 * rate.output)
        / 1_000_000.0;
    let factor = 1e8;
    (cost * factor).round() / factor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_prefix_wins() {
        assert_eq!(resolve_rate("gpt-4.1-mini-2025").output, 1.60);
        assert_eq!(resolve_rate("gpt-4.1").output, 8.00);
        assert_eq!(resolve_rate("unknown-model").output, 15.0);
        assert_eq!(resolve_rate("gpt-4o-2024-08-06").output, 10.0);
    }

    #[test]
    fn provider_inference() {
        assert_eq!(infer_provider("o3-mini"), "openai");
        assert_eq!(infer_provider("claude-3-opus"), "anthropic");
        assert_eq!(infer_provider("gemini-2.0-flash"), "gemini");
        assert_eq!(infer_provider("mystery"), "unknown");
    }

    #[test]
    fn cost_accounts_for_cached_input() {
        let usage = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            cached_tokens: 500_000,
        };
        // 0.5M input @ 2.5 + 0.5M cached @ 1.25
        assert!((compute_cost_usd("gpt-4o", usage) - 1.875).abs() < 1e-9);
    }

    #[test]
    fn token_estimates_are_stable() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abc"), 1);
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        assert_eq!(estimate_tokens("éééééééé"), 2);
    }
}
