//! Budget ledger: pre-flight reservation plus post-hoc settlement.
//!
//! 1. `reserve` atomically adds an estimated cost to the tenant's monthly spend.
//!    Crossing the cap rejects with HTTP 402 before any upstream call.
//! 2. `settle` adjusts by the difference to the authoritative usage cost.
//! 3. `release` refunds the reservation when the request never reached a provider.
//!
//! Keys are month-scoped (`budget:cost:{tenant}:{YYYY-MM}`) so limits reset at
//! the start of each calendar month in UTC.
use crate::error::budget_exceeded;
use crate::storage::StorageBackend;
use crate::tenants::TenantConfig;
use std::sync::Arc;

/// `YYYY-MM` in UTC.
pub fn current_period() -> String {
    chrono::Utc::now().format("%Y-%m").to_string()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Reservation {
    pub tenant_id: String,
    pub period: String,
    pub cost_key: String,
    pub token_key: String,
    pub estimated_cost: f64,
    pub estimated_tokens: i64,
    pub track_cost: bool,
    pub track_tokens: bool,
}

impl Reservation {
    pub fn keys(&self) -> (&str, &str) {
        (&self.cost_key, &self.token_key)
    }
}

/// Tenant-scoped monthly spend and token accounting.
pub struct BudgetLedger {
    backend: Arc<dyn StorageBackend>,
    ttl_seconds: i64,
}

impl BudgetLedger {
    pub fn new(backend: Arc<dyn StorageBackend>, ttl_seconds: i64) -> Self {
        Self {
            backend,
            ttl_seconds,
        }
    }

    fn keys(&self, tenant_id: &str, period: &str) -> (String, String) {
        (
            format!("budget:cost:{tenant_id}:{period}"),
            format!("budget:tokens:{tenant_id}:{period}"),
        )
    }

    pub async fn spend_usd(&self, tenant_id: &str, period: Option<&str>) -> f64 {
        let period = period.map(str::to_string).unwrap_or_else(current_period);
        let (cost_key, _) = self.keys(tenant_id, &period);
        self.backend
            .get(&cost_key)
            .await
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
    }

    pub async fn tokens_used(&self, tenant_id: &str, period: Option<&str>) -> i64 {
        let period = period.map(str::to_string).unwrap_or_else(current_period);
        let (_, token_key) = self.keys(tenant_id, &period);
        self.backend
            .get(&token_key)
            .await
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0) as i64
    }

    /// Read-only pre-flight check for diagnostics and dry runs.
    pub async fn check(
        &self,
        tenant: &TenantConfig,
        estimated_cost: f64,
        estimated_tokens: i64,
    ) -> Result<(), crate::error::GatewayError> {
        if tenant.monthly_budget_usd.is_none() && tenant.monthly_token_budget.is_none() {
            return Ok(());
        }
        let period = current_period();
        if let Some(limit) = tenant.monthly_budget_usd {
            let spent = self.spend_usd(&tenant.id, Some(&period)).await;
            if spent + estimated_cost > limit {
                return Err(budget_exceeded(limit, spent));
            }
        }
        if let Some(limit) = tenant.monthly_token_budget {
            let used = self.tokens_used(&tenant.id, Some(&period)).await;
            if used + estimated_tokens > limit {
                return Err(budget_exceeded(limit as f64, used as f64));
            }
        }
        Ok(())
    }

    /// Atomically reserve budget; raises 402 when the tenant is out of budget.
    pub async fn reserve(
        &self,
        tenant: &TenantConfig,
        estimated_cost: f64,
        estimated_tokens: i64,
    ) -> Result<Reservation, crate::error::GatewayError> {
        let period = current_period();
        let (cost_key, token_key) = self.keys(&tenant.id, &period);
        let reservation = Reservation {
            tenant_id: tenant.id.clone(),
            period,
            cost_key: cost_key.clone(),
            token_key: token_key.clone(),
            estimated_cost,
            estimated_tokens,
            track_cost: tenant.monthly_budget_usd.is_some(),
            track_tokens: true,
        };

        if let Some(limit) = tenant.monthly_budget_usd {
            let (ok, current) = self
                .backend
                .incr_capped(&cost_key, estimated_cost, limit, Some(self.ttl_seconds))
                .await;
            if !ok {
                return Err(budget_exceeded(limit, current));
            }
        }

        // Token accounting runs for every tenant (usage reporting), but only
        // tenants with a token ceiling can be rejected by it.
        if let Some(limit) = tenant.monthly_token_budget {
            let (ok, current) = self
                .backend
                .incr_capped(
                    &token_key,
                    estimated_tokens as f64,
                    limit as f64,
                    Some(self.ttl_seconds),
                )
                .await;
            if !ok {
                if tenant.monthly_budget_usd.is_some() {
                    self.backend
                        .incr_float(&cost_key, -estimated_cost, Some(self.ttl_seconds))
                        .await;
                }
                return Err(budget_exceeded(limit as f64, current));
            }
        } else {
            self.backend
                .incr_float(&token_key, estimated_tokens as f64, Some(self.ttl_seconds))
                .await;
        }
        Ok(reservation)
    }

    /// Replace the reservation with authoritative usage figures.
    pub async fn settle(
        &self,
        reservation: Option<&Reservation>,
        actual_cost: f64,
        actual_tokens: i64,
    ) {
        let Some(reservation) = reservation else {
            return;
        };
        let delta_cost = actual_cost - reservation.estimated_cost;
        let delta_tokens = (actual_tokens - reservation.estimated_tokens) as f64;
        if delta_cost != 0.0 && reservation.track_cost {
            self.backend
                .incr_float(&reservation.cost_key, delta_cost, Some(self.ttl_seconds))
                .await;
        }
        if delta_tokens != 0.0 && reservation.track_tokens {
            self.backend
                .incr_float(&reservation.token_key, delta_tokens, Some(self.ttl_seconds))
                .await;
        }
    }

    /// Refund a reservation that produced no billable work.
    pub async fn release(&self, reservation: Option<&Reservation>) {
        let Some(reservation) = reservation else {
            return;
        };
        if reservation.estimated_cost != 0.0 && reservation.track_cost {
            self.backend
                .incr_float(
                    &reservation.cost_key,
                    -reservation.estimated_cost,
                    Some(self.ttl_seconds),
                )
                .await;
        }
        if reservation.estimated_tokens != 0 && reservation.track_tokens {
            self.backend
                .incr_float(
                    &reservation.token_key,
                    -(reservation.estimated_tokens as f64),
                    Some(self.ttl_seconds),
                )
                .await;
        }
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

    fn ledger() -> BudgetLedger {
        BudgetLedger::new(Arc::new(MemoryBackend::new()), 3600)
    }

    #[test]
    fn period_is_month_scoped_utc() {
        assert_eq!(current_period().len(), 7);
        assert_eq!(&current_period()[4..5], "-");
    }

    #[tokio::test]
    async fn reserve_rejects_when_cap_would_be_crossed() {
        let ledger = ledger();
        let t = tenant(json!({
            "id": "tiny", "key_hash": crate::tenants::hash_api_key("k"),
            "monthly_budget_usd": 0.0,
        }));
        let error = ledger.reserve(&t, 0.01, 10).await.unwrap_err();
        assert_eq!(error.status_code, 402);
        assert_eq!(error.code, "budget_exceeded");
        assert_eq!(error.details["budget_usd"], 0.0);
    }

    #[tokio::test]
    async fn reserve_then_settle_tracks_actual_cost() {
        let ledger = ledger();
        let t = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "monthly_budget_usd": 10.0,
        }));
        let reservation = ledger.reserve(&t, 1.0, 100).await.unwrap();
        assert_eq!(ledger.spend_usd("acme", None).await, 1.0);
        ledger.settle(Some(&reservation), 0.25, 40).await;
        assert!((ledger.spend_usd("acme", None).await - 0.25).abs() < 1e-9);
        assert_eq!(ledger.tokens_used("acme", None).await, 40);
    }

    #[tokio::test]
    async fn release_refunds_full_reservation() {
        let ledger = ledger();
        let t = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "monthly_budget_usd": 10.0, "monthly_token_budget": 1000,
        }));
        let reservation = ledger.reserve(&t, 2.0, 300).await.unwrap();
        ledger.release(Some(&reservation)).await;
        assert_eq!(ledger.spend_usd("acme", None).await, 0.0);
        assert_eq!(ledger.tokens_used("acme", None).await, 0);
    }

    #[tokio::test]
    async fn token_cap_failure_rolls_back_cost() {
        let ledger = ledger();
        let t = tenant(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
            "monthly_budget_usd": 10.0, "monthly_token_budget": 100,
        }));
        assert!(ledger.reserve(&t, 1.0, 50).await.is_ok());
        let error = ledger.reserve(&t, 1.0, 100).await.unwrap_err();
        assert_eq!(error.status_code, 402);
        assert_eq!(ledger.spend_usd("acme", None).await, 1.0);
        assert_eq!(ledger.tokens_used("acme", None).await, 50);
    }

    #[tokio::test]
    async fn tenants_have_independent_ledgers() {
        let ledger = ledger();
        let a = tenant(
            json!({"id": "acme", "key_hash": crate::tenants::hash_api_key("a"), "monthly_budget_usd": 5.0}),
        );
        let b = tenant(
            json!({"id": "globex", "key_hash": crate::tenants::hash_api_key("b"), "monthly_budget_usd": 5.0}),
        );
        ledger.reserve(&a, 1.0, 1).await.unwrap();
        assert_eq!(ledger.spend_usd("globex", None).await, 0.0);
        assert_eq!(ledger.spend_usd("acme", None).await, 1.0);
        let _ = b;
    }

    #[tokio::test]
    async fn unbudgeted_tenant_still_records_tokens() {
        let ledger = ledger();
        let t = tenant(json!({"id": "free", "key_hash": crate::tenants::hash_api_key("k")}));
        let reservation = ledger.reserve(&t, 0.0, 77).await.unwrap();
        assert!(!reservation.track_cost);
        assert_eq!(ledger.tokens_used("free", None).await, 77);
    }
}
