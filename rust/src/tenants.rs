use crate::error::GatewayError;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use subtle::ConstantTimeEq;

/// Return the hex SHA-256 digest used for key storage and comparison.
pub fn hash_api_key(raw_key: &str) -> String {
    let digest = Sha256::digest(raw_key.trim().as_bytes());
    hex_encode(&digest)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn default_allowed_models() -> Vec<String> {
    vec!["*".into()]
}

fn default_providers() -> Vec<String> {
    vec!["openai".into(), "anthropic".into(), "gemini".into()]
}

fn default_true() -> bool {
    true
}

fn default_cache_ttl() -> i64 {
    300
}

fn default_similarity() -> f64 {
    0.92
}

/// Declarative per-tenant configuration.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TenantConfig {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub key_hash: String,
    #[serde(default = "default_true")]
    pub enabled: bool,

    #[serde(default = "default_allowed_models")]
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub monthly_budget_usd: Option<f64>,
    #[serde(default)]
    pub monthly_token_budget: Option<i64>,
    #[serde(default)]
    pub pii_redaction: Option<bool>,
    #[serde(default)]
    pub pii_categories: Vec<String>,
    #[serde(default = "default_providers")]
    pub provider_preference: Vec<String>,

    #[serde(default)]
    pub denied_models: Vec<String>,
    #[serde(default)]
    pub max_model_tier: Option<String>,
    #[serde(default)]
    pub allowed_tiers: Vec<String>,
    #[serde(default)]
    pub allowed_providers: Vec<String>,

    #[serde(default)]
    pub rate_per_second: Option<f64>,
    #[serde(default)]
    pub burst: Option<i64>,
    #[serde(default)]
    pub max_concurrent_requests: Option<i64>,

    #[serde(default = "default_true")]
    pub cache_enabled: bool,
    #[serde(default = "default_cache_ttl")]
    pub cache_ttl_seconds: i64,
    #[serde(default = "default_true")]
    pub cache_semantic: bool,
    #[serde(default = "default_similarity")]
    pub cache_similarity_threshold: f64,

    /// Profile name ("off"/"monitor"/"balanced"/"strict") or an inline mapping.
    #[serde(default)]
    pub guardrails: Option<Value>,

    #[serde(default)]
    pub audit_labels: HashMap<String, String>,

    #[serde(default)]
    pub credentials: HashMap<String, Map<String, Value>>,

    #[serde(default)]
    pub labels: HashMap<String, String>,
}

impl TenantConfig {
    pub fn model_allowed(&self, model: &str) -> bool {
        self.allowed_models.iter().any(|p| glob_match(p, model))
    }

    pub fn is_denied(&self, model: &str) -> bool {
        self.denied_models.iter().any(|p| glob_match(p, model))
    }

    /// Raw credential descriptor for async resolution.
    pub fn credential_ref(&self, provider: &str) -> Option<Map<String, Value>> {
        self.credentials
            .get(provider)
            .filter(|entry| !entry.is_empty())
            .cloned()
    }

    /// Synchronously resolve a literal or env-var credential.
    pub fn credential_for(&self, provider: &str) -> Option<String> {
        let entry = self.credentials.get(provider)?;
        if let Some(Value::String(api_key)) = entry.get("api_key") {
            if !api_key.is_empty() {
                return Some(api_key.clone());
            }
        }
        if let Some(Value::String(env_name)) = entry.get("api_key_env") {
            return std::env::var(env_name).ok();
        }
        None
    }

    /// Validate configuration invariants mirroring the Python pydantic validators.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.is_empty() || self.id.len() > 64 {
            return Err(format!("tenant id must be 1..=64 chars: {:?}", self.id));
        }
        if self.key_hash.len() != 64 || !self.key_hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!(
                "tenant '{}' key_hash must be 64 hex characters",
                self.id
            ));
        }
        for provider in &self.provider_preference {
            if !matches!(provider.as_str(), "openai" | "anthropic" | "gemini") {
                return Err(format!(
                    "tenant '{}' has unknown provider in preference: {provider}",
                    self.id
                ));
            }
        }
        if let Some(tier) = &self.max_model_tier {
            let lowered = tier.trim().to_lowercase();
            if !matches!(
                lowered.as_str(),
                "cheap" | "standard" | "premium" | "reasoning"
            ) {
                return Err(format!("tenant '{}' has invalid max_model_tier", self.id));
            }
        }
        for tier in &self.allowed_tiers {
            if !matches!(
                tier.to_lowercase().as_str(),
                "cheap" | "standard" | "premium" | "reasoning"
            ) {
                return Err(format!("tenant '{}' has unknown tier {tier}", self.id));
            }
        }
        if !(self.cache_similarity_threshold > 0.0 && self.cache_similarity_threshold <= 1.0) {
            return Err(format!(
                "tenant '{}' cache_similarity_threshold must be within (0, 1]",
                self.id
            ));
        }
        Ok(())
    }

    /// Canonicalise case-insensitive fields after parsing.
    pub fn normalise(&mut self) -> Result<(), String> {
        self.key_hash = self.key_hash.to_lowercase();
        if let Some(tier) = &self.max_model_tier {
            self.max_model_tier = Some(tier.trim().to_lowercase());
        }
        self.allowed_tiers = self
            .allowed_tiers
            .iter()
            .map(|t| t.to_lowercase())
            .collect();
        self.validate()
    }
}

/// In-memory immutable view of the tenant catalogue.
#[derive(Debug, Clone, Default)]
pub struct TenantRegistry {
    pub tenants: HashMap<String, TenantConfig>,
    pub by_key_hash: HashMap<String, TenantConfig>,
}

impl TenantRegistry {
    pub fn add(&mut self, tenant: TenantConfig) {
        self.by_key_hash
            .insert(tenant.key_hash.clone(), tenant.clone());
        self.tenants.insert(tenant.id.clone(), tenant);
    }

    /// Constant-time lookup of a tenant by presented API key.
    pub fn authenticate(&self, raw_key: Option<&str>) -> Option<TenantConfig> {
        let raw_key = raw_key?;
        if raw_key.is_empty() {
            return None;
        }
        let digest = hash_api_key(raw_key);
        let candidate = self.by_key_hash.get(&digest)?;
        if candidate
            .key_hash
            .as_bytes()
            .ct_eq(digest.as_bytes())
            .into()
        {
            if candidate.enabled {
                Some(candidate.clone())
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn get(&self, tenant_id: &str) -> Result<TenantConfig, GatewayError> {
        self.tenants
            .get(tenant_id)
            .cloned()
            .ok_or_else(|| GatewayError::not_found(format!("Tenant '{tenant_id}' not found.")))
    }

    pub fn sorted(&self) -> Vec<&TenantConfig> {
        let mut list: Vec<&TenantConfig> = self.tenants.values().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        list
    }

    /// Owned, id-ordered snapshot, usable while holding a read lock briefly.
    pub fn sorted_owned(&self) -> Vec<TenantConfig> {
        self.sorted().into_iter().cloned().collect()
    }

    /// Replace one tenant in place, re-indexing its key hash.
    pub fn replace(&mut self, tenant: TenantConfig) -> bool {
        if !self.tenants.contains_key(&tenant.id) {
            return false;
        }
        if let Some(existing) = self.tenants.get(&tenant.id) {
            self.by_key_hash.remove(&existing.key_hash);
        }
        self.by_key_hash
            .insert(tenant.key_hash.clone(), tenant.clone());
        self.tenants.insert(tenant.id.clone(), tenant);
        true
    }
}

/// Load a tenant catalogue from YAML or JSON, rejecting duplicates.
pub fn load_registry(path: &Path) -> Result<TenantRegistry, String> {
    if !path.exists() {
        return Ok(TenantRegistry::default());
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let suffix = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let value: Value = if suffix == "yaml" || suffix == "yml" {
        serde_yaml::from_str(&text).map_err(|e| e.to_string())?
    } else {
        serde_json::from_str(&text).map_err(|e| e.to_string())?
    };
    registry_from_value(value)
}

pub fn registry_from_value(value: Value) -> Result<TenantRegistry, String> {
    let tenants_value = value
        .get("tenants")
        .ok_or_else(|| "catalogue must contain a top-level 'tenants' list".to_string())?;
    let items: Vec<TenantConfig> = serde_json::from_value(tenants_value.clone())
        .map_err(|e| format!("invalid tenant entry: {e}"))?;
    let mut registry = TenantRegistry::default();
    for mut tenant in items {
        if registry.tenants.contains_key(&tenant.id) {
            return Err(format!("duplicate tenant id: {}", tenant.id));
        }
        if registry
            .by_key_hash
            .contains_key(&tenant.key_hash.to_lowercase())
        {
            return Err(format!("duplicate key_hash for tenant: {}", tenant.id));
        }
        tenant.normalise()?;
        registry.add(tenant);
    }
    Ok(registry)
}

/// Shell-style glob matching (`*`, `?`, `[seq]`) with case-sensitive semantics.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    glob_inner(&p, &t)
}

fn glob_inner(p: &[char], t: &[char]) -> bool {
    let mut pi = 0;
    let mut ti = 0;
    let mut star: Option<usize> = None;
    let mut star_t = 0;
    while ti < t.len() {
        if pi < p.len() {
            match p[pi] {
                '*' => {
                    star = Some(pi);
                    star_t = ti;
                    pi += 1;
                    continue;
                }
                '?' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                '[' => {
                    if let Some((matched, next)) = match_class(p, pi, t[ti]) {
                        if matched {
                            pi = next;
                            ti += 1;
                            continue;
                        }
                    }
                }
                c if c == t[ti] => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(star_pi) = star {
            star_t += 1;
            ti = star_t;
            pi = star_pi + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_class(p: &[char], start: usize, ch: char) -> Option<(bool, usize)> {
    let mut i = start + 1;
    let mut negate = false;
    if i < p.len() && (p[i] == '!' || p[i] == '^') {
        negate = true;
        i += 1;
    }
    let mut matched = false;
    let mut first = true;
    while i < p.len() {
        if p[i] == ']' && !first {
            return Some((matched != negate, i + 1));
        }
        first = false;
        if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
            if p[i] <= ch && ch <= p[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if p[i] == ch {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tenant(id: &str, key: &str) -> TenantConfig {
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "key_hash": hash_api_key(key),
        }))
        .unwrap()
    }

    #[test]
    fn hash_matches_python() {
        assert_eq!(
            hash_api_key("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(hash_api_key("abc").len(), 64);
        assert_eq!(hash_api_key("abc"), hash_api_key(" abc "));
    }

    #[test]
    fn glob_semantics() {
        assert!(glob_match("gpt-4o*", "gpt-4o-mini"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("claude-*", "claude-3-opus"));
        assert!(!glob_match("claude-*", "gpt-4o"));
        assert!(glob_match("gpt-4?", "gpt-4o"));
        assert!(glob_match("gpt-[45]*", "gpt-4o"));
        assert!(!glob_match("gpt-[45]*", "gpt-3.5"));
    }

    #[test]
    fn authenticate_is_constant_time_lookup() {
        let mut registry = TenantRegistry::default();
        registry.add(tenant("acme", "test-acme-key"));
        assert!(registry.authenticate(Some("test-acme-key")).is_some());
        assert!(registry.authenticate(Some(" test-acme-key ")).is_some());
        assert!(registry.authenticate(Some("wrong")).is_none());
        assert!(registry.authenticate(None).is_none());
    }

    #[test]
    fn disabled_tenant_is_rejected() {
        let mut config = tenant("acme", "k");
        config.enabled = false;
        let mut registry = TenantRegistry::default();
        registry.add(config);
        assert!(registry.authenticate(Some("k")).is_none());
    }

    #[test]
    fn duplicate_ids_and_hashes_are_rejected() {
        let key = hash_api_key("k");
        let value = json!({"tenants": [
            {"id": "a", "key_hash": key},
            {"id": "a", "key_hash": key},
        ]});
        assert!(registry_from_value(value).is_err());
        let value = json!({"tenants": [
            {"id": "a", "key_hash": key},
            {"id": "b", "key_hash": key},
        ]});
        assert!(registry_from_value(value).is_err());
    }

    #[test]
    fn invalid_tenant_config_is_rejected() {
        let value = json!({"tenants": [{"id": "a", "key_hash": "zz"}]});
        assert!(registry_from_value(value).is_err());
        let value = json!({"tenants": [{"id": "a", "key_hash": hash_api_key("k"), "max_model_tier": "gold"}]});
        assert!(registry_from_value(value).is_err());
    }
}
