//! Provider registry and fallback-chain construction.
use super::anthropic::AnthropicAdapter;
use super::base::ProviderAdapter;
use super::gemini::GeminiAdapter;
use super::openai::OpenAIAdapter;
use crate::config::Settings;
use crate::tenants::TenantConfig;
use crate::usage::infer_provider;
use std::collections::HashMap;

/// A concrete (provider, model, credential) candidate for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderRoute {
    pub provider: String,
    pub model: String,
    pub credential: String,
}

pub struct ProviderRegistry {
    adapters: HashMap<&'static str, Box<dyn ProviderAdapter>>,
    base_urls: HashMap<&'static str, String>,
}

impl ProviderRegistry {
    pub fn new(settings: &Settings) -> Self {
        let mut adapters: HashMap<&'static str, Box<dyn ProviderAdapter>> = HashMap::new();
        adapters.insert(
            "openai",
            Box::new(OpenAIAdapter::new(&settings.openai_base_url)),
        );
        adapters.insert(
            "anthropic",
            Box::new(AnthropicAdapter::new(
                &settings.anthropic_base_url,
                &settings.anthropic_version,
            )),
        );
        adapters.insert(
            "gemini",
            Box::new(GeminiAdapter::new(&settings.gemini_base_url)),
        );
        let base_urls = HashMap::from([
            ("openai", settings.openai_base_url.clone()),
            ("anthropic", settings.anthropic_base_url.clone()),
            ("gemini", settings.gemini_base_url.clone()),
        ]);
        Self {
            adapters,
            base_urls,
        }
    }

    /// Configured upstream base URL, exposed for `/admin/health/providers`.
    pub fn base_url(&self, provider: &str) -> Option<&str> {
        self.base_urls.get(provider).map(String::as_str)
    }

    pub fn adapter(&self, provider: &str) -> Option<&dyn ProviderAdapter> {
        self.adapters.get(provider).map(|a| a.as_ref())
    }

    pub fn providers(&self) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = self.adapters.keys().copied().collect();
        names.sort_unstable();
        names
    }

    /// Return an ordered fallback chain for `model`.
    ///
    /// 1. `provider/model` pins the provider (no fallback).
    /// 2. Otherwise the inferred provider is tried first.
    /// 3. Remaining tenant preferences follow, carrying the same model id.
    pub fn resolve(&self, tenant: &TenantConfig, model: &str) -> Vec<ProviderRoute> {
        if let Some((prefix, rest)) = model.split_once('/') {
            if self.adapters.contains_key(prefix) {
                if tenant.credential_ref(prefix).is_none() {
                    return Vec::new();
                }
                return vec![ProviderRoute {
                    provider: prefix.to_string(),
                    model: rest.to_string(),
                    credential: String::new(),
                }];
            }
        }

        let primary = infer_provider(model);
        let mut order: Vec<String> = vec![primary.clone()];
        for provider in &tenant.provider_preference {
            if provider != &primary {
                order.push(provider.clone());
            }
        }

        let mut routes = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for provider in order {
            if seen.contains(&provider) || !self.adapters.contains_key(provider.as_str()) {
                continue;
            }
            seen.push(provider.clone());
            if tenant.credential_ref(&provider).is_some() {
                routes.push(ProviderRoute {
                    provider,
                    model: model.to_string(),
                    credential: String::new(),
                });
            }
        }
        routes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn settings() -> Settings {
        Settings {
            openai_base_url: "https://openai.test".into(),
            anthropic_base_url: "https://anthropic.test".into(),
            gemini_base_url: "https://gemini.test".into(),
            ..Settings::default()
        }
    }

    fn tenant(value: serde_json::Value) -> TenantConfig {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn registry_exposes_sorted_providers() {
        let registry = ProviderRegistry::new(&settings());
        assert_eq!(registry.providers(), vec!["anthropic", "gemini", "openai"]);
        assert_eq!(registry.adapter("openai").unwrap().name(), "openai");
        assert_eq!(registry.adapter("nope").map(|a| a.name()), None);
    }

    #[test]
    fn inferred_provider_first_then_preferences() {
        let registry = ProviderRegistry::new(&settings());
        let acme = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "provider_preference": ["openai", "anthropic", "gemini"],
            "credentials": {
                "openai": {"api_key": "sk-1"},
                "anthropic": {"api_key": "sk-2"},
            },
        }));
        let routes = registry.resolve(&acme, "claude-3-5-sonnet");
        assert_eq!(routes[0].provider, "anthropic");
        // openai is not in the preference order (anthropic was primary, then
        // openai, then gemini) and carries the same model id.
        assert_eq!(routes.len(), 2);
        assert!(routes.iter().all(|r| r.model == "claude-3-5-sonnet"));
    }

    #[test]
    fn explicit_prefix_pins_provider_without_fallback() {
        let registry = ProviderRegistry::new(&settings());
        let pinned_tenant = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "credentials": {"openai": {"api_key": "sk-1"}, "anthropic": {"api_key": "sk-2"}},
        }));
        let routes = registry.resolve(&pinned_tenant, "openai/gpt-4o");
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].provider, "openai");
        assert_eq!(routes[0].model, "gpt-4o");
    }

    #[test]
    fn missing_credential_removes_provider() {
        let registry = ProviderRegistry::new(&settings());
        let bare = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "provider_preference": ["openai", "gemini"],
        }));
        assert!(registry.resolve(&bare, "gpt-4o").is_empty());
        let pinned = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
        }));
        assert!(registry.resolve(&pinned, "openai/gpt-4o").is_empty());
    }
}
