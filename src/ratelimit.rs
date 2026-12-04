//! Per-tenant token-bucket rate limiting.
use crate::config::Settings;
use crate::error::rate_limited;
use crate::storage::StorageBackend;
use crate::tenants::TenantConfig;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub struct RateLimiter {
    backend: Arc<dyn StorageBackend>,
    settings: Settings,
    inflight: Mutex<HashMap<String, i64>>,
}

impl RateLimiter {
    pub fn new(backend: Arc<dyn StorageBackend>, settings: Settings) -> Self {
        Self {
            backend,
            settings,
            inflight: Mutex::new(HashMap::new()),
        }
    }

    /// Consume one token or raise HTTP 429 with a `Retry-After` of at least 1s.
    pub async fn acquire(
        &self,
        tenant: &TenantConfig,
        cost: i64,
    ) -> Result<(), crate::error::GatewayError> {
        if !self.settings.rate_limit_enabled {
            return Ok(());
        }
        let rate = tenant
            .rate_per_second
            .unwrap_or(self.settings.default_rate_per_second);
        let burst = tenant.burst.unwrap_or(self.settings.default_burst);
        let (allowed, retry_ms, _remaining) = self
            .backend
            .token_bucket(&format!("ratelimit:{}", tenant.id), burst, rate, cost)
            .await;
        if !allowed {
            return Err(rate_limited(std::cmp::max(1, retry_ms / 1000)));
        }
        Ok(())
    }

    pub fn enter(&self, tenant_id: &str) {
        let mut inflight = self.inflight.lock().unwrap();
        *inflight.entry(tenant_id.to_string()).or_insert(0) += 1;
    }

    pub fn exit(&self, tenant_id: &str) {
        let mut inflight = self.inflight.lock().unwrap();
        let remaining = inflight.get(tenant_id).copied().unwrap_or(1) - 1;
        if remaining <= 0 {
            inflight.remove(tenant_id);
        } else {
            inflight.insert(tenant_id.to_string(), remaining);
        }
    }

    pub fn inflight(&self, tenant_id: &str) -> i64 {
        self.inflight
            .lock()
            .unwrap()
            .get(tenant_id)
            .copied()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryBackend;
    use serde_json::json;

    fn tenant(value: serde_json::Value) -> TenantConfig {
        serde_json::from_value(value).unwrap()
    }

    fn limiter(rate_limit_enabled: bool) -> RateLimiter {
        let settings = Settings {
            rate_limit_enabled,
            ..Settings::default()
        };
        RateLimiter::new(Arc::new(MemoryBackend::new()), settings)
    }

    #[tokio::test]
    async fn bursts_then_rejects_with_retry_after() {
        let limiter = limiter(true);
        let t = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "rate_per_second": 1.0, "burst": 2,
        }));
        assert!(limiter.acquire(&t, 1).await.is_ok());
        assert!(limiter.acquire(&t, 1).await.is_ok());
        let error = limiter.acquire(&t, 1).await.unwrap_err();
        assert_eq!(error.status_code, 429);
        assert_eq!(error.code, "rate_limited");
        assert!(error.retry_after.unwrap() >= 1);
    }

    #[tokio::test]
    async fn disabled_rate_limit_never_rejects() {
        let limiter = limiter(false);
        let t = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"), "burst": 1,
        }));
        for _ in 0..5 {
            assert!(limiter.acquire(&t, 1).await.is_ok());
        }
    }

    #[tokio::test]
    async fn inflight_counter_never_goes_negative() {
        let limiter = limiter(true);
        limiter.enter("acme");
        limiter.enter("acme");
        assert_eq!(limiter.inflight("acme"), 2);
        limiter.exit("acme");
        limiter.exit("acme");
        limiter.exit("acme");
        assert_eq!(limiter.inflight("acme"), 0);
    }
}
