//! Fine-grained model access control: tiers plus glob deny/allow lists.
use crate::providers::base::CanonicalRequest;
use crate::tenants::TenantConfig;
use crate::usage::{infer_provider, resolve_rate};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ModelTier {
    Cheap = 1,
    Standard = 2,
    Premium = 3,
    Reasoning = 4,
}

impl ModelTier {
    pub fn name(self) -> &'static str {
        match self {
            ModelTier::Cheap => "cheap",
            ModelTier::Standard => "standard",
            ModelTier::Premium => "premium",
            ModelTier::Reasoning => "reasoning",
        }
    }

    pub fn parse(value: Option<&str>) -> Option<ModelTier> {
        match value?.trim().to_lowercase().as_str() {
            "cheap" => Some(ModelTier::Cheap),
            "standard" => Some(ModelTier::Standard),
            "premium" => Some(ModelTier::Premium),
            "reasoning" => Some(ModelTier::Reasoning),
            _ => None,
        }
    }
}

/// Explicit tier map; longest prefix wins, mirroring price resolution.
pub fn model_tiers() -> Vec<(&'static str, ModelTier)> {
    use ModelTier::*;
    vec![
        ("gpt-4o-mini", Cheap),
        ("gpt-4.1-mini", Cheap),
        ("gpt-4o", Premium),
        ("gpt-4.1", Premium),
        ("gpt-4.5", Premium),
        ("o1", Reasoning),
        ("o3", Reasoning),
        ("o4", Reasoning),
        ("claude-3-5-haiku", Cheap),
        ("claude-3-haiku", Cheap),
        ("claude-3-5-sonnet", Premium),
        ("claude-sonnet-4", Premium),
        ("claude-opus-4", Reasoning),
        ("claude-3-opus", Reasoning),
        ("gemini-1.5-flash", Cheap),
        ("gemini-2.0-flash", Cheap),
        ("gemini-1.5-pro", Premium),
        ("gemini-2.5-pro", Premium),
    ]
}

const CHEAP_OUTPUT_PRICE: f64 = 1.0;
const PREMIUM_OUTPUT_PRICE: f64 = 10.0;

/// Resolve a model's tier, tolerating dated suffixes and unknown models.
pub fn resolve_tier(model: &str) -> ModelTier {
    let bare = model
        .rsplit_once('/')
        .map(|(_, rest)| rest)
        .unwrap_or(model);
    let table = model_tiers();
    if let Some((_, tier)) = table.iter().find(|(name, _)| *name == bare) {
        return *tier;
    }
    let mut sorted = table;
    sorted.sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
    for (name, tier) in sorted {
        if bare.starts_with(name) {
            return tier;
        }
    }
    let rate = resolve_rate(bare);
    if rate.output >= PREMIUM_OUTPUT_PRICE {
        ModelTier::Premium
    } else if rate.output <= CHEAP_OUTPUT_PRICE {
        ModelTier::Cheap
    } else {
        ModelTier::Standard
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AccessDecision {
    pub allowed: bool,
    pub reason: String,
    pub tier: Option<ModelTier>,
    pub rule: String,
}

impl AccessDecision {
    fn deny(reason: impl Into<String>, tier: ModelTier, rule: &str) -> Self {
        Self {
            allowed: false,
            reason: reason.into(),
            tier: Some(tier),
            rule: rule.into(),
        }
    }

    pub fn as_value(&self) -> Value {
        json!({
            "allowed": self.allowed,
            "reason": self.reason,
            "tier": self.tier.map(|t| t.name()),
            "rule": self.rule,
        })
    }
}

pub struct ModelAccessController;

impl ModelAccessController {
    /// Evaluate RBAC rules for a tenant/model pair; denies always win.
    pub fn evaluate(tenant: &TenantConfig, model: &str) -> AccessDecision {
        let tier = resolve_tier(model);
        // `provider/model` pins are matched against the bare model too, so an
        // existing `gpt-4o*` rule keeps working when a client pins the provider.
        let pinned = CanonicalRequest::split_model(model);
        let (pin, bare) = pinned;
        let deny_patterns = |candidate: &str| tenant.is_denied(candidate);

        if deny_patterns(model) || (bare != model && deny_patterns(bare)) {
            return AccessDecision::deny(
                format!("Model '{model}' is explicitly denied for this tenant."),
                tier,
                "deny_list",
            );
        }

        if !tenant.model_allowed(model) && !(bare != model && tenant.model_allowed(bare)) {
            return AccessDecision::deny(
                format!(
                    "Tenant '{}' is not allowed to use model '{model}'.",
                    tenant.id
                ),
                tier,
                "allow_list",
            );
        }

        let max_tier = ModelTier::parse(tenant.max_model_tier.as_deref());
        if let Some(max_tier) = max_tier {
            if tier > max_tier {
                return AccessDecision::deny(
                    format!(
                        "Model '{model}' requires tier '{}', above the tenant limit '{}'.",
                        tier.name(),
                        max_tier.name()
                    ),
                    tier,
                    "tier_ceiling",
                );
            }
        }

        if !tenant.allowed_tiers.is_empty()
            && !tenant.allowed_tiers.iter().any(|t| t == tier.name())
        {
            return AccessDecision::deny(
                format!("Tier '{}' is not enabled for this tenant.", tier.name()),
                tier,
                "tier_allow_list",
            );
        }

        // An explicit pin names the provider: fall back to inference only for
        // bare model ids, which is what least-privilege rules are written for.
        let provider = match pin {
            Some(provider) => provider.to_string(),
            None => infer_provider(model),
        };
        if !tenant.allowed_providers.is_empty()
            && !tenant.allowed_providers.iter().any(|p| p == &provider)
        {
            return AccessDecision::deny(
                format!("Provider '{provider}' is not available to this tenant."),
                tier,
                "provider_allow_list",
            );
        }

        AccessDecision {
            allowed: true,
            reason: String::new(),
            tier: Some(tier),
            rule: "allowed".into(),
        }
    }

    /// Metadata used by `/v1/models` so clients can self-select.
    pub fn describe(model: &str) -> Value {
        let rate = resolve_rate(model);
        json!({
            "tier": resolve_tier(model).name(),
            "provider": infer_provider(model),
            "pricing_per_1m": {"input": rate.input, "output": rate.output},
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tenants::TenantConfig;
    use serde_json::json;

    fn tenant(value: Value) -> TenantConfig {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn tier_resolution_matches_the_price_table() {
        let cases = [
            ("gpt-4o-mini", ModelTier::Cheap),
            ("gpt-4o", ModelTier::Premium),
            ("o3-mini", ModelTier::Reasoning),
            ("claude-3-5-sonnet-20241022", ModelTier::Premium),
            ("claude-opus-4", ModelTier::Reasoning),
            ("gemini-2.0-flash", ModelTier::Cheap),
            ("some-unknown-model", ModelTier::Premium),
            ("openai/gpt-4o", ModelTier::Premium),
        ];
        for (model, tier) in cases {
            assert_eq!(resolve_tier(model), tier, "model {model}");
        }
    }

    #[test]
    fn deny_list_beats_allow_list() {
        let tenant = tenant(json!({
            "id": "junior",
            "key_hash": crate::tenants::hash_api_key("k"),
            "denied_models": ["claude-opus-*"],
            "max_model_tier": "cheap",
        }));
        let decision = ModelAccessController::evaluate(&tenant, "claude-opus-4");
        assert!(!decision.allowed);
        assert_eq!(decision.rule, "deny_list");
    }

    #[test]
    fn tier_ceiling_reports_tier() {
        let tenant = tenant(json!({
            "id": "junior",
            "key_hash": crate::tenants::hash_api_key("k"),
            "max_model_tier": "cheap",
        }));
        let decision = ModelAccessController::evaluate(&tenant, "gpt-4o");
        assert_eq!(decision.rule, "tier_ceiling");
        assert_eq!(decision.tier, Some(ModelTier::Premium));
    }

    #[test]
    fn allow_list_and_tier_and_provider_rules() {
        let allow = tenant(json!({
            "id": "g", "key_hash": crate::tenants::hash_api_key("k"),
            "allowed_models": ["claude-*"],
        }));
        assert_eq!(
            ModelAccessController::evaluate(&allow, "gpt-4o").rule,
            "allow_list"
        );

        let tiers = tenant(json!({
            "id": "g", "key_hash": crate::tenants::hash_api_key("k"),
            "allowed_tiers": ["cheap"],
        }));
        assert_eq!(
            ModelAccessController::evaluate(&tiers, "gpt-4o").rule,
            "tier_allow_list"
        );

        let providers = tenant(json!({
            "id": "g", "key_hash": crate::tenants::hash_api_key("k"),
            "allowed_providers": ["anthropic"],
        }));
        assert_eq!(
            ModelAccessController::evaluate(&providers, "gpt-4o").rule,
            "provider_allow_list"
        );
    }

    #[test]
    fn pinned_models_are_matched_against_the_bare_id() {
        let allow = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "allowed_models": ["gpt-4o*", "claude-*"],
        }));
        // A pin must inherit the bare-model rule, not bypass it.
        let pinned = ModelAccessController::evaluate(&allow, "openai/gpt-4o");
        assert!(pinned.allowed, "pin denied by allow_list: {pinned:?}");
        assert_eq!(pinned.rule, "allowed");
        assert_eq!(pinned.tier, Some(ModelTier::Premium));
        assert!(
            ModelAccessController::evaluate(&allow, "anthropic/claude-3-5-sonnet").allowed,
            "pinned anthropic model denied"
        );

        // It must not be a wildcard: a disallowed pin stays disallowed.
        assert_eq!(
            ModelAccessController::evaluate(&allow, "gemini/gemini-2.0-flash").rule,
            "allow_list"
        );
    }

    #[test]
    fn pinned_models_cannot_bypass_deny_lists_or_tiers() {
        let deny = tenant(json!({
            "id": "junior", "key_hash": crate::tenants::hash_api_key("k"),
            "denied_models": ["claude-opus-*"],
        }));
        assert_eq!(
            ModelAccessController::evaluate(&deny, "anthropic/claude-opus-4").rule,
            "deny_list"
        );

        let ceiling = tenant(json!({
            "id": "junior", "key_hash": crate::tenants::hash_api_key("k"),
            "max_model_tier": "cheap",
        }));
        let decision = ModelAccessController::evaluate(&ceiling, "openai/gpt-4o");
        assert_eq!(decision.rule, "tier_ceiling");
        assert_eq!(decision.tier, Some(ModelTier::Premium));
    }

    #[test]
    fn pinned_prefix_decides_the_provider_rule() {
        let tenant = tenant(json!({
            "id": "g", "key_hash": crate::tenants::hash_api_key("k"),
            "allowed_providers": ["anthropic"],
        }));
        // The pin names the provider, so gpt-4o over the Anthropic route is
        // judged as Anthropic traffic rather than inferred as OpenAI.
        assert_eq!(
            ModelAccessController::evaluate(&tenant, "openai/gpt-4o").rule,
            "provider_allow_list"
        );
        assert!(
            ModelAccessController::evaluate(&tenant, "anthropic/gpt-4o").allowed,
            "the pin should select the allowed provider"
        );
    }

    #[test]
    fn default_tenant_allows_everything() {
        let tenant = tenant(json!({"id": "a", "key_hash": crate::tenants::hash_api_key("k")}));
        let decision = ModelAccessController::evaluate(&tenant, "gpt-4o");
        assert!(decision.allowed);
        assert_eq!(decision.rule, "allowed");
    }
}
