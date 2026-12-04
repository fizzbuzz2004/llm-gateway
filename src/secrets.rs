//! Runtime credential resolution from external secret managers.
//!
//! Tenant configs reference secrets symbolically; values are fetched at runtime
//! and cached in memory with a TTL. Backends: `env` (default), `vault`
//! (KV v2 over plain HTTP) and `aws` (Secrets Manager, delegated to the caller's
//! HTTP client because the AWS SDK is optional).
//!
//! Failure policy: a failed refresh keeps serving the last known-good value; in
//! `strict` mode a cold miss on a non-env backend fails closed. Otherwise the
//! manager degrades to env vars. Secrets are never logged.
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const DEFAULT_CACHE_TTL_SECONDS: u64 = 300;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Backend {
    Env,
    Vault,
    Aws,
}

impl Backend {
    pub fn parse(value: &str) -> Option<Backend> {
        match value.trim().to_lowercase().as_str() {
            "env" => Some(Backend::Env),
            "vault" => Some(Backend::Vault),
            "aws" => Some(Backend::Aws),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Env => "env",
            Backend::Vault => "vault",
            Backend::Aws => "aws",
        }
    }
}

/// A symbolic reference to a credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretRef {
    pub name: String,
    pub backend: Backend,
}

impl SecretRef {
    pub fn new(name: impl Into<String>, backend: Backend) -> Self {
        Self {
            name: name.into(),
            backend,
        }
    }

    pub fn env(name: impl Into<String>) -> Self {
        Self::new(name, Backend::Env)
    }

    /// Parse a tenant `credentials.<provider>` entry.
    pub fn parse(entry: &serde_json::Map<String, serde_json::Value>) -> Option<Self> {
        let name = entry.get("secret")?.as_str()?;
        if name.is_empty() {
            return None;
        }
        let backend = entry
            .get("backend")
            .and_then(|v| v.as_str())
            .and_then(Backend::parse)
            .unwrap_or(Backend::Env);
        Some(Self::new(name, backend))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SecretError {
    #[error("secret '{name}' unavailable from {backend}")]
    Unavailable { name: String, backend: &'static str },
}

/// Backend contract.
#[async_trait::async_trait]
pub trait SecretProvider: Send + Sync {
    fn name(&self) -> &'static str;
    async fn fetch(&self, reference: &SecretRef) -> Option<String>;
    async fn close(&self);
}

pub struct EnvSecretProvider;

#[async_trait::async_trait]
impl SecretProvider for EnvSecretProvider {
    fn name(&self) -> &'static str {
        "env"
    }

    async fn fetch(&self, reference: &SecretRef) -> Option<String> {
        std::env::var(&reference.name)
            .ok()
            .filter(|v| !v.is_empty())
    }

    async fn close(&self) {}
}

/// HashiCorp Vault KV v2 reader over the HTTP API.
pub struct VaultSecretProvider {
    address: String,
    token: String,
    mount: String,
    client: reqwest::Client,
}

impl VaultSecretProvider {
    pub fn new(
        address: impl Into<String>,
        token: Option<String>,
        mount: impl Into<String>,
    ) -> Self {
        let address = address.into().trim_end_matches('/').to_string();
        let token = token
            .filter(|t| !t.is_empty())
            .or_else(|| std::env::var("VAULT_TOKEN").ok())
            .unwrap_or_default();
        Self {
            address,
            token,
            mount: mount.into(),
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap_or_default(),
        }
    }
}

#[async_trait::async_trait]
impl SecretProvider for VaultSecretProvider {
    fn name(&self) -> &'static str {
        "vault"
    }

    async fn fetch(&self, reference: &SecretRef) -> Option<String> {
        // `path#field` selects a specific key inside the secret.
        let (path, key) = match reference.name.split_once('#') {
            Some((path, key)) => (path, Some(key)),
            None => (reference.name.as_str(), None),
        };
        let url = format!(
            "{}/v1/{}/data/{}",
            self.address,
            self.mount,
            path.trim_start_matches('/')
        );
        let response = self
            .client
            .get(url)
            .header("X-Vault-Token", &self.token)
            .send()
            .await
            .ok()?;
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return None;
        }
        if !response.status().is_success() {
            return None;
        }
        let data: serde_json::Value = response.json().await.ok()?;
        let payload = data.get("data").and_then(|d| d.get("data"))?;

        if let Some(key) = key {
            return payload.get(key).map(scalar_to_string);
        }
        if let Some(api_key) = payload.get("api_key") {
            return Some(scalar_to_string(api_key));
        }
        if let serde_json::Value::Object(map) = payload {
            if map.len() == 1 {
                return map.values().next().map(scalar_to_string);
            }
        }
        None
    }

    async fn close(&self) {}
}

fn scalar_to_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[derive(Debug, Clone)]
struct CachedSecret {
    value: String,
    expires_at: Instant,
}

/// Resolves and caches credentials across backends.
pub struct SecretManager {
    providers: HashMap<Backend, Box<dyn SecretProvider>>,
    ttl_seconds: u64,
    strict: bool,
    cache: Mutex<HashMap<String, CachedSecret>>,
}

impl SecretManager {
    pub fn new(
        providers: HashMap<Backend, Box<dyn SecretProvider>>,
        ttl_seconds: u64,
        strict: bool,
    ) -> Self {
        let mut providers = providers;
        providers
            .entry(Backend::Env)
            .or_insert_with(|| Box::new(EnvSecretProvider));
        Self {
            providers,
            ttl_seconds,
            strict,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn cached(&self, key: &str) -> Option<CachedSecret> {
        let cache = self.cache.lock().unwrap();
        cache
            .get(key)
            .filter(|entry| entry.expires_at > Instant::now())
            .cloned()
    }

    fn any_cached(&self, key: &str) -> Option<CachedSecret> {
        self.cache.lock().unwrap().get(key).cloned()
    }

    /// Return the secret value, using the cache when fresh.
    pub async fn resolve(&self, reference: &SecretRef) -> Result<Option<String>, SecretError> {
        let cache_key = format!("{}:{}", reference.backend.as_str(), reference.name);
        if let Some(entry) = self.cached(&cache_key) {
            return Ok(Some(entry.value));
        }

        let fetched = match self.providers.get(&reference.backend) {
            Some(provider) => provider.fetch(reference).await,
            None => None,
        };
        if let Some(value) = fetched.filter(|v| !v.is_empty()) {
            let mut cache = self.cache.lock().unwrap();
            cache.insert(
                cache_key,
                CachedSecret {
                    value: value.clone(),
                    expires_at: Instant::now() + Duration::from_secs(self.ttl_seconds),
                },
            );
            return Ok(Some(value));
        }

        // Backend miss. A previously cached value beats dropping traffic.
        if let Some(stale) = self.any_cached(&cache_key) {
            return Ok(Some(stale.value));
        }
        if self.strict && reference.backend != Backend::Env {
            return Err(SecretError::Unavailable {
                name: reference.name.clone(),
                backend: reference.backend.as_str(),
            });
        }
        if reference.backend != Backend::Env {
            // Graceful degradation: env as a last resort.
            let env_ref = SecretRef::env(reference.name.replace('/', "_").to_uppercase());
            if let Some(provider) = self.providers.get(&Backend::Env) {
                if let Some(fallback) = provider.fetch(&env_ref).await.filter(|v| !v.is_empty()) {
                    return Ok(Some(fallback));
                }
            }
        }
        Ok(None)
    }

    pub fn stats(&self) -> serde_json::Value {
        let mut backends: Vec<&str> = self.providers.values().map(|p| p.name()).collect();
        backends.sort_unstable();
        backends.dedup();
        serde_json::json!({
            "backends": backends,
            "cached": self.cache.lock().unwrap().len(),
            "ttl_seconds": self.ttl_seconds,
            "strict": self.strict,
        })
    }

    pub fn clear(&self) {
        self.cache.lock().unwrap().clear();
    }

    pub async fn close(&self) {
        for provider in self.providers.values() {
            provider.close().await;
        }
    }
}

/// Construct a manager with the configured backends available.
pub struct SecretManagerConfig<'a> {
    pub backend: &'a str,
    pub vault_address: Option<&'a str>,
    pub vault_token: Option<&'a str>,
    pub vault_mount: &'a str,
    pub ttl_seconds: u64,
    pub strict: bool,
}

impl Default for SecretManagerConfig<'_> {
    fn default() -> Self {
        Self {
            backend: "env",
            vault_address: None,
            vault_token: None,
            vault_mount: "secret",
            ttl_seconds: DEFAULT_CACHE_TTL_SECONDS,
            strict: false,
        }
    }
}

pub fn build_secret_manager(config: SecretManagerConfig<'_>) -> SecretManager {
    let mut providers: HashMap<Backend, Box<dyn SecretProvider>> = HashMap::new();
    providers.insert(Backend::Env, Box::new(EnvSecretProvider));
    let chosen = Backend::parse(config.backend).unwrap_or(Backend::Env);
    if chosen == Backend::Vault {
        if let Some(address) = config.vault_address.filter(|a| !a.is_empty()) {
            providers.insert(
                Backend::Vault,
                Box::new(VaultSecretProvider::new(
                    address,
                    config.vault_token.map(str::to_string),
                    config.vault_mount,
                )),
            );
        }
    }
    SecretManager::new(providers, config.ttl_seconds, config.strict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingProvider {
        value: Mutex<Option<String>>,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl SecretProvider for CountingProvider {
        fn name(&self) -> &'static str {
            "vault"
        }

        async fn fetch(&self, _reference: &SecretRef) -> Option<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.value.lock().unwrap().clone()
        }

        async fn close(&self) {}
    }

    fn manager_with(provider: Box<dyn SecretProvider>, strict: bool) -> SecretManager {
        manager_with_ttl(provider, strict, 60)
    }

    fn manager_with_ttl(
        provider: Box<dyn SecretProvider>,
        strict: bool,
        ttl_seconds: u64,
    ) -> SecretManager {
        let mut providers: HashMap<Backend, Box<dyn SecretProvider>> = HashMap::new();
        providers.insert(Backend::Vault, provider);
        SecretManager::new(providers, ttl_seconds, strict)
    }

    #[test]
    fn parses_tenant_secret_refs() {
        let entry = json!({"secret": "openai/api-key", "backend": "vault"})
            .as_object()
            .unwrap()
            .clone();
        let reference = SecretRef::parse(&entry).unwrap();
        assert_eq!(reference.name, "openai/api-key");
        assert_eq!(reference.backend, Backend::Vault);

        let plain = json!({"secret": "OPENAI_KEY"}).as_object().unwrap().clone();
        assert_eq!(SecretRef::parse(&plain).unwrap().backend, Backend::Env);
        assert!(SecretRef::parse(&json!({"api_key": "x"}).as_object().unwrap().clone()).is_none());
    }

    #[tokio::test]
    async fn env_backend_reads_environment() {
        std::env::set_var("LLMGW_TEST_SECRET_A", "s3cret");
        let manager = build_secret_manager(SecretManagerConfig::default());
        let value = manager
            .resolve(&SecretRef::env("LLMGW_TEST_SECRET_A"))
            .await
            .unwrap();
        assert_eq!(value.as_deref(), Some("s3cret"));
        assert!(manager
            .resolve(&SecretRef::env("LLMGW_TEST_SECRET_MISSING"))
            .await
            .unwrap()
            .is_none());
        std::env::remove_var("LLMGW_TEST_SECRET_A");
    }

    #[tokio::test]
    async fn results_are_cached_until_ttl() {
        let calls = Arc::new(AtomicUsize::new(0));
        let manager = manager_with(
            Box::new(CountingProvider {
                value: Mutex::new(Some("v".into())),
                calls: calls.clone(),
            }),
            false,
        );
        let reference = SecretRef::new("path", Backend::Vault);
        assert_eq!(
            manager.resolve(&reference).await.unwrap().as_deref(),
            Some("v")
        );
        assert_eq!(
            manager.resolve(&reference).await.unwrap().as_deref(),
            Some("v")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(manager.stats()["cached"], 1);
        manager.clear();
        manager.resolve(&reference).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stale_value_survives_failed_refresh() {
        let calls = Arc::new(AtomicUsize::new(0));
        let value = Arc::new(Mutex::new(Some("good".to_string())));
        // TTL 0 forces a re-fetch on every call.
        let manager = manager_with_ttl(
            Box::new(StaleProvider {
                value: value.clone(),
                calls: calls.clone(),
            }),
            true,
            0,
        );
        let reference = SecretRef::new("path", Backend::Vault);
        assert_eq!(
            manager.resolve(&reference).await.unwrap().as_deref(),
            Some("good")
        );
        *value.lock().unwrap() = None;
        // TTL is 0 so the second call must re-fetch and fall back to the stale value.
        assert_eq!(
            manager.resolve(&reference).await.unwrap().as_deref(),
            Some("good")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    struct StaleProvider {
        value: Arc<Mutex<Option<String>>>,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl SecretProvider for StaleProvider {
        fn name(&self) -> &'static str {
            "vault"
        }

        async fn fetch(&self, _reference: &SecretRef) -> Option<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.value.lock().unwrap().clone()
        }

        async fn close(&self) {}
    }

    #[tokio::test]
    async fn strict_mode_fails_closed_on_cold_miss() {
        let manager = manager_with(
            Box::new(CountingProvider {
                value: Mutex::new(None),
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            true,
        );
        let error = manager
            .resolve(&SecretRef::new("missing", Backend::Vault))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("unavailable from vault"));
    }

    #[tokio::test]
    async fn non_strict_mode_degrades_to_env() {
        // The env fallback derives the name as name.replace("/", "_").upper().
        std::env::set_var("OPENAI_APIKEY", "from-env");
        let manager = manager_with(
            Box::new(CountingProvider {
                value: Mutex::new(None),
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            false,
        );
        let value = manager
            .resolve(&SecretRef::new("openai/apikey", Backend::Vault))
            .await
            .unwrap();
        assert_eq!(value.as_deref(), Some("from-env"));
        std::env::remove_var("OPENAI_APIKEY");
    }

    #[test]
    fn stats_shape() {
        let manager = build_secret_manager(SecretManagerConfig::default());
        let stats = manager.stats();
        assert_eq!(stats["backends"][0], "env");
        assert_eq!(stats["ttl_seconds"], 300);
        assert_eq!(stats["strict"], false);
    }
}
