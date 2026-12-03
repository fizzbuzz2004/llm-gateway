//! Test-facing helpers for building a fully wired application in-process.
//!
//! These are compiled into the library (not gated behind `cfg(test)`) so the
//! integration suite in `tests/` can reuse them. They mirror the Python
//! `tests/conftest.py` fixtures: a small tenant catalogue, deterministic
//! upstream shapes, and an in-process router.
//!
//! Nothing here is on the hot path: production code never calls it.
use crate::app::{app as build_app, AppState};
use crate::config::Settings;
use crate::tenants::{hash_api_key, registry_from_value, TenantConfig};
use axum::Router;
use serde_json::{json, Value};
use std::sync::Arc;

/// Credentials used by the ported test suites.
pub const ACME_KEY: &str = "test-acme-key";
pub const GLOBEX_KEY: &str = "test-globex-key";
pub const TINY_KEY: &str = "test-tiny-key";
pub const JUNIOR_KEY: &str = "test-junior-key";

/// Tenant catalogue identical in shape to the Python conftest fixture.
pub fn catalogue() -> Value {
    json!({
        "tenants": [
            {
                "id": "acme",
                "name": "Acme Test",
                "key_hash": hash_api_key(ACME_KEY),
                "allowed_models": ["gpt-4o*", "claude-*", "gemini-*"],
                "monthly_budget_usd": 10.0,
                "rate_per_second": 1000,
                "burst": 1000,
                "provider_preference": ["openai", "anthropic", "gemini"],
                "credentials": {
                    "openai": {"api_key": "sk-openai-test"},
                    "anthropic": {"api_key": "sk-anthropic-test"},
                    "gemini": {"api_key": "gemini-test"}
                }
            },
            {
                "id": "globex",
                "name": "Globex Test",
                "key_hash": hash_api_key(GLOBEX_KEY),
                "allowed_models": ["claude-*"],
                "monthly_budget_usd": 10.0,
                "pii_categories": ["email"],
                "provider_preference": ["anthropic"],
                "credentials": {"anthropic": {"api_key": "sk-anthropic-test"}}
            },
            {
                "id": "junior",
                "name": "Junior Dev (RBAC restricted)",
                "key_hash": hash_api_key(JUNIOR_KEY),
                "allowed_models": ["*"],
                "max_model_tier": "cheap",
                "denied_models": ["claude-opus-*"],
                "monthly_budget_usd": 10.0,
                "guardrails": "strict",
                "credentials": {
                    "openai": {"api_key": "sk-openai-test"},
                    "anthropic": {"api_key": "sk-anthropic-test"}
                }
            },
            {
                "id": "tiny",
                "name": "Tiny Budget",
                "key_hash": hash_api_key(TINY_KEY),
                "allowed_models": ["gpt-4o-mini"],
                "monthly_budget_usd": 0.0,
                "credentials": {"openai": {"api_key": "sk-openai-test"}}
            }
        ]
    })
}

/// Settings matching the Python test fixture (no ambient configuration).
pub fn settings() -> Settings {
    Settings {
        environment: "test".into(),
        redis_url: None,
        rate_limit_enabled: true,
        pii_salt: "test-salt".into(),
        request_timeout_seconds: 5.0,
        breaker_failure_threshold: 2,
        breaker_recovery_seconds: 0.2,
        max_retries: 0,
        cache_enabled: true,
        guardrails_enabled: true,
        guardrails_default_profile: "balanced".into(),
        siem_sink: "none".into(),
        metrics_enabled: true,
        default_max_concurrent_requests: 64,
        admin_api_key: None,
        ..Settings::default()
    }
}

/// Build a fully-wired app pointed at `upstream` for every provider.
///
/// The base URLs are set before `build_state`, so adapters hold them from the
/// start; no runtime mutation of the registry is required.
pub async fn build(upstream: &str) -> Arc<AppState> {
    build_with(upstream, |_| {}).await
}

/// Like [`build`], with a chance to adjust settings before the state is wired.
pub async fn build_with(upstream: &str, tweak: impl FnOnce(&mut Settings)) -> Arc<AppState> {
    let mut settings = settings();
    tweak(&mut settings);
    settings.tenants_file = std::path::PathBuf::from("/nonexistent/tenants.json");
    settings.openai_base_url = upstream.to_string();
    settings.anthropic_base_url = upstream.to_string();
    settings.gemini_base_url = upstream.to_string();
    let state = crate::app::build_state(settings)
        .await
        .expect("state builds without a catalogue file");
    let registry = registry_from_value(catalogue()).expect("fixture catalogue is valid");
    *state.tenants.write().unwrap() = registry;
    state
}

/// A running gateway plus helpers for mid-test mutation.
#[derive(Clone)]
pub struct Harness {
    pub state: Arc<AppState>,
}

impl Harness {
    pub async fn new(upstream: &str) -> Self {
        Self {
            state: build(upstream).await,
        }
    }

    /// Build with custom settings (e.g. a shorter upstream timeout).
    pub async fn with_settings(upstream: &str, tweak: impl FnOnce(&mut Settings)) -> Self {
        Self {
            state: build_with(upstream, tweak).await,
        }
    }

    pub fn router(&self) -> Router {
        build_app(Arc::clone(&self.state))
    }

    /// Fetch a tenant snapshot (the registry is behind a lock).
    pub fn tenant(&self, id: &str) -> TenantConfig {
        self.state
            .tenants
            .read()
            .unwrap()
            .get(id)
            .unwrap_or_else(|_| panic!("tenant {id} exists"))
    }

    /// Replace one tenant after mutating it.
    pub fn update_tenant<F: FnOnce(&mut TenantConfig)>(&self, id: &str, mutate: F) {
        let mut registry = self.state.tenants.write().unwrap();
        let mut tenant = registry
            .get(id)
            .unwrap_or_else(|_| panic!("tenant {id} exists"));
        mutate(&mut tenant);
        registry.replace(tenant);
    }
}
