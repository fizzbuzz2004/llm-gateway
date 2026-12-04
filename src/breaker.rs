//! Circuit breaker state machine (closed → open → half-open → closed).
//!
//! Provider incidents are correlated, so continuing to queue requests at a
//! failing upstream burns tenant budget on timeouts. Once the failure threshold
//! is crossed the breaker trips open and requests fail fast with 503 +
//! `Retry-After`, letting a single probe through after the recovery window.
//!
//! State is per `(tenant, provider)` so one tenant's bad credential cannot trip
//! the breaker for everyone else.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

impl BreakerState {
    pub fn as_str(self) -> &'static str {
        match self {
            BreakerState::Closed => "closed",
            BreakerState::Open => "open",
            BreakerState::HalfOpen => "half_open",
        }
    }
}

/// Count-based breaker with a single half-open probe.
#[derive(Debug)]
pub struct CircuitBreaker {
    pub failure_threshold: u32,
    pub recovery_seconds: f64,
    pub half_open_max_calls: u32,
    state: BreakerState,
    failures: u32,
    opened_at: Instant,
    half_open_calls: u32,
    successes: u64,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: u32, recovery_seconds: f64, half_open_max_calls: u32) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            recovery_seconds: recovery_seconds.max(0.0),
            half_open_max_calls: half_open_max_calls.max(1),
            state: BreakerState::Closed,
            failures: 0,
            opened_at: Instant::now(),
            half_open_calls: 0,
            successes: 0,
        }
    }

    fn ready_to_probe(&self) -> bool {
        self.opened_at.elapsed().as_secs_f64() >= self.recovery_seconds
    }

    /// Effective state, promoting an expired open breaker to half-open.
    pub fn state(&self) -> BreakerState {
        if self.state == BreakerState::Open && self.ready_to_probe() {
            return BreakerState::HalfOpen;
        }
        self.state
    }

    pub fn retry_after(&self) -> i64 {
        let remaining = self.recovery_seconds - self.opened_at.elapsed().as_secs_f64();
        std::cmp::max(1, remaining as i64 + 1)
    }

    /// Return true when a call may proceed; may consume a half-open probe slot.
    pub fn allow_request(&mut self) -> bool {
        match self.state() {
            BreakerState::Closed => true,
            BreakerState::Open => false,
            BreakerState::HalfOpen => {
                if self.half_open_calls < self.half_open_max_calls {
                    self.half_open_calls += 1;
                    self.state = BreakerState::HalfOpen;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Probe succeeded: close and reset the counters.
    pub fn record_success(&mut self) {
        self.state = BreakerState::Closed;
        self.failures = 0;
        self.half_open_calls = 0;
        self.successes += 1;
    }

    /// Count a failure; trip once the threshold is reached.
    pub fn record_failure(&mut self) {
        self.failures += 1;
        if self.state == BreakerState::HalfOpen || self.failures >= self.failure_threshold {
            self.trip();
        }
    }

    /// A 4xx is the caller's fault: give the half-open slot back, do not trip.
    pub fn record_ignored(&mut self) {
        if self.state == BreakerState::HalfOpen {
            self.half_open_calls = self.half_open_calls.saturating_sub(1);
        }
    }

    fn trip(&mut self) {
        self.state = BreakerState::Open;
        self.opened_at = Instant::now();
        self.half_open_calls = 0;
    }

    /// Fail fast with 503 when the breaker is open.
    pub fn raise_if_open(&mut self, provider: &str) -> Result<(), crate::error::GatewayError> {
        if !self.allow_request() {
            return Err(crate::error::circuit_open(provider, self.retry_after()));
        }
        Ok(())
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let state = self.state();
        serde_json::json!({
            "state": state.as_str(),
            "failures": self.failures,
            "successes": self.successes,
            "retry_after": if state == BreakerState::Open { self.retry_after() } else { 0 },
        })
    }
}

/// Holds one breaker per `(tenant, provider)` pair.
///
/// The map is bounded by [`MAX_BREAKERS`]: tenants and providers come from the
/// operator's catalogue, but a malformed key must not be able to grow the map
/// without limit. Locking is confined to the `with` critical section, which
/// only runs in-memory state transitions — never I/O — so it cannot be held
/// across an `.await`.
pub struct BreakerRegistry {
    threshold: u32,
    recovery: f64,
    half_open: u32,
    breakers: Mutex<BTreeMap<(String, String), CircuitBreaker>>,
}

/// Ceiling on tracked `(tenant, provider)` breakers.
pub const MAX_BREAKERS: usize = 4_096;

impl BreakerRegistry {
    pub fn new(failure_threshold: u32, recovery_seconds: f64, half_open_max_calls: u32) -> Self {
        Self {
            threshold: failure_threshold.max(1),
            recovery: recovery_seconds,
            half_open: half_open_max_calls.max(1),
            breakers: Mutex::new(BTreeMap::new()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<(String, String), CircuitBreaker>> {
        // A panic in a closure must not wedge every later request.
        self.breakers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run `f` against the `(tenant, provider)` breaker under one lock.
    pub fn with<R>(
        &self,
        tenant_id: &str,
        provider: &str,
        f: impl FnOnce(&mut CircuitBreaker) -> R,
    ) -> R {
        let mut breakers = self.lock();
        if !breakers.contains_key(&(tenant_id.to_string(), provider.to_string()))
            && breakers.len() >= MAX_BREAKERS
        {
            // Shed the oldest state rather than grow without bound. Ordering is
            // by key, so this is deterministic and keeps the map bounded.
            if let Some(oldest) = breakers.keys().next().cloned() {
                breakers.remove(&oldest);
            }
        }
        let breaker = breakers
            .entry((tenant_id.to_string(), provider.to_string()))
            .or_insert_with(|| CircuitBreaker::new(self.threshold, self.recovery, self.half_open));
        f(breaker)
    }

    pub fn state(&self, tenant_id: &str, provider: &str) -> BreakerState {
        self.with(tenant_id, provider, |breaker| breaker.state())
    }

    /// Number of tracked breakers (bounded by [`MAX_BREAKERS`]).
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let breakers = self.lock();
        let mut map = serde_json::Map::new();
        for ((tenant, provider), breaker) in breakers.iter() {
            map.insert(format!("{tenant}:{provider}"), breaker.snapshot());
        }
        serde_json::Value::Object(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn trips_after_threshold_and_resets_on_success() {
        let mut breaker = CircuitBreaker::new(3, 30.0, 1);
        assert_eq!(breaker.state(), BreakerState::Closed);
        breaker.record_failure();
        breaker.record_failure();
        assert_eq!(breaker.state(), BreakerState::Closed);
        breaker.record_failure();
        assert_eq!(breaker.state(), BreakerState::Open);
        assert!(!breaker.allow_request());
        assert!(breaker.retry_after() >= 1);
        breaker.record_success();
        assert_eq!(breaker.state(), BreakerState::Closed);
        assert_eq!(breaker.failures, 0);
    }

    #[test]
    fn probe_is_admitted_after_recovery_window() {
        let mut breaker = CircuitBreaker::new(1, 0.02, 1);
        breaker.record_failure();
        assert_eq!(breaker.state(), BreakerState::Open);
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(breaker.state(), BreakerState::HalfOpen);
        assert!(breaker.allow_request());
        assert!(!breaker.allow_request());
        breaker.record_success();
        assert_eq!(breaker.state(), BreakerState::Closed);
    }

    #[test]
    fn half_open_failure_retrips() {
        let mut breaker = CircuitBreaker::new(5, 0.05, 1);
        breaker.trip();
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(breaker.state(), BreakerState::HalfOpen);
        assert!(breaker.allow_request());
        breaker.record_failure();
        assert_eq!(breaker.state(), BreakerState::Open);
    }

    #[test]
    fn ignored_failure_releases_probe_slot() {
        let mut breaker = CircuitBreaker::new(1, 0.05, 1);
        breaker.trip();
        std::thread::sleep(Duration::from_millis(80));
        assert!(breaker.allow_request());
        breaker.record_ignored();
        assert_eq!(breaker.state(), BreakerState::HalfOpen);
        assert!(breaker.allow_request());
    }

    #[test]
    fn raise_if_open_returns_503_with_retry_after() {
        let mut breaker = CircuitBreaker::new(1, 30.0, 1);
        breaker.record_failure();
        let error = breaker.raise_if_open("openai").unwrap_err();
        assert_eq!(error.status_code, 503);
        assert_eq!(error.code, "circuit_open");
        assert!(error.retry_after.unwrap() >= 1);
        assert_eq!(error.details["provider"], "openai");
    }

    #[test]
    fn registry_scopes_breakers_per_tenant_and_provider() {
        let registry = BreakerRegistry::new(1, 30.0, 1);
        registry.with("acme", "openai", |b| b.record_failure());
        assert_eq!(registry.state("acme", "openai"), BreakerState::Open);
        assert_eq!(registry.state("acme", "anthropic"), BreakerState::Closed);
        assert_eq!(registry.state("globex", "openai"), BreakerState::Closed);
        let snapshot = registry.snapshot();
        assert_eq!(snapshot["acme:openai"]["state"], "open");
        assert_eq!(snapshot["globex:openai"]["state"], "closed");
    }

    #[test]
    fn registry_stays_bounded_under_key_flood() {
        let registry = BreakerRegistry::new(3, 30.0, 1);
        assert!(registry.is_empty());
        // Simulate a flood of distinct tenant/provider keys, e.g. from a
        // malformed catalogue or spoofed tenant id.
        for index in 0..(MAX_BREAKERS + 500) {
            registry.with(&format!("tenant-{index}"), "openai", |b| b.record_failure());
        }
        assert_eq!(registry.len(), MAX_BREAKERS);
        assert!(!registry.is_empty());

        // New keys are still admitted: shedding removes an old entry rather
        // than refusing to track the one in use.
        registry.with("fresh", "openai", |b| b.record_success());
        assert_eq!(registry.len(), MAX_BREAKERS);
        assert_eq!(registry.state("fresh", "openai"), BreakerState::Closed);
    }

    #[test]
    fn registry_survives_a_poisoned_lock() {
        let registry = std::sync::Arc::new(BreakerRegistry::new(1, 30.0, 1));
        registry.with("acme", "openai", |b| b.record_failure());

        let poisoning = std::sync::Arc::clone(&registry);
        let _ = std::thread::spawn(move || {
            poisoning.with("acme", "openai", |_| panic!("simulated state corruption"));
        })
        .join();

        // Poison recovery keeps the state usable instead of failing every call.
        assert_eq!(registry.state("acme", "openai"), BreakerState::Open);
        registry.with("acme", "openai", |b| b.record_success());
        assert_eq!(registry.state("acme", "openai"), BreakerState::Closed);
    }
}
