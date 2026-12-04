//! Cluster-wide in-flight request accounting.
//!
//! Redis sorted set per tenant, scored by start time (epoch ms). Entries older
//! than the inflight timeout are pruned on every read, so a crashed replica
//! self-heals without a cleanup job. Check-and-add is one atomic script.
//! Without Redis an in-memory map keeps single-process dev identical.
use crate::storage::StorageBackend;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A request older than this is considered abandoned (stale replica / crash).
pub const INFLIGHT_TIMEOUT_SECONDS: i64 = 300;

/// Atomically prune stale entries, check the limit and register the member.
pub const ACQUIRE_LUA: &str = r#"
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local cutoff = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
local ttl = tonumber(ARGV[5])
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local current = redis.call('ZCARD', key)
if current >= limit then
  return {0, current}
end
redis.call('ZADD', key, now_ms, member)
redis.call('EXPIRE', key, ttl)
return {1, current + 1}
"#;

/// One-element array reply: bare integers decode as scalars in Redis.
pub const INFLIGHT_LUA: &str = r#"
local key = KEYS[1]
redis.call('ZREMRANGEBYSCORE', key, '-inf', tonumber(ARGV[1]))
return {redis.call('ZCARD', key)}
"#;

/// RAII slot handle: dropping the guard releases the in-flight token.
pub struct ConcurrencySlot<'a> {
    guard: &'a ConcurrencyGuard,
    tenant_id: String,
    token: Option<String>,
}

impl Drop for ConcurrencySlot<'_> {
    fn drop(&mut self) {
        // Never block a Drop: hand the release to the current runtime.
        self.release_inner();
    }
}

impl ConcurrencySlot<'_> {
    /// Explicit release, used by the request handler before it returns.
    pub fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        if self.guard.backend.supports_scripting() {
            let key = self.guard.key(&self.tenant_id);
            let backend: Arc<dyn StorageBackend> = Arc::clone(&self.guard.backend);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    backend.zrem(&key, &token).await;
                });
            }
        } else {
            self.guard.release_local(&self.tenant_id, &token);
        }
    }
}

/// Cluster-wide in-flight limiter.
pub struct ConcurrencyGuard {
    backend: Arc<dyn StorageBackend>,
    pub default_limit: i64,
    pub timeout_seconds: i64,
    local: Mutex<HashMap<String, HashMap<String, i64>>>,
}

impl ConcurrencyGuard {
    pub fn new(backend: Arc<dyn StorageBackend>, default_limit: i64) -> Self {
        Self {
            backend,
            default_limit,
            timeout_seconds: INFLIGHT_TIMEOUT_SECONDS,
            local: Mutex::new(HashMap::new()),
        }
    }

    fn key(&self, tenant_id: &str) -> String {
        format!("inflight:{tenant_id}")
    }

    fn now_ms() -> i64 {
        chrono::Utc::now().timestamp_millis()
    }

    /// Register an in-flight request; `None` means the tenant is at its limit.
    pub async fn acquire(&self, tenant_id: &str, limit: Option<i64>) -> Option<String> {
        let effective = limit.unwrap_or(self.default_limit);
        if effective <= 0 {
            return None;
        }
        let member = uuid::Uuid::new_v4().simple().to_string();
        let now_ms = Self::now_ms();
        let cutoff = now_ms - self.timeout_seconds * 1000;

        if self.backend.supports_scripting() {
            let reply = self
                .backend
                .eval_script(
                    ACQUIRE_LUA,
                    &[self.key(tenant_id)],
                    &[
                        now_ms.to_string(),
                        cutoff.to_string(),
                        effective.to_string(),
                        member.clone(),
                        self.timeout_seconds.to_string(),
                    ],
                )
                .await;
            let allowed = reply.as_vec().first().map(|v| v.as_i64()).unwrap_or(0);
            return if allowed == 1 { Some(member) } else { None };
        }

        let mut local = self.local.lock().unwrap();
        let bucket = local.entry(tenant_id.to_string()).or_default();
        bucket.retain(|_, ts| *ts >= cutoff);
        if bucket.len() as i64 >= effective {
            return None;
        }
        bucket.insert(member.clone(), now_ms);
        Some(member)
    }

    fn release_local(&self, tenant_id: &str, token: &str) {
        let mut local = self.local.lock().unwrap();
        if let Some(bucket) = local.get_mut(tenant_id) {
            bucket.remove(token);
        }
    }

    /// Release a token. Safe to call with `None` (no reservation held).
    pub async fn release(&self, tenant_id: &str, token: Option<&str>) {
        let Some(token) = token else { return };
        if self.backend.supports_scripting() {
            self.backend.zrem(&self.key(tenant_id), token).await;
        } else {
            self.release_local(tenant_id, token);
        }
    }

    /// Acquire a slot that releases automatically when dropped.
    pub async fn slot(&self, tenant_id: &str, limit: Option<i64>) -> Option<ConcurrencySlot<'_>> {
        let token = self.acquire(tenant_id, limit).await?;
        Some(ConcurrencySlot {
            guard: self,
            tenant_id: tenant_id.to_string(),
            token: Some(token),
        })
    }

    /// Current in-flight count, after pruning stale entries.
    pub async fn count(&self, tenant_id: &str) -> i64 {
        let cutoff = Self::now_ms() - self.timeout_seconds * 1000;
        if self.backend.supports_scripting() {
            let reply = self
                .backend
                .eval_script(INFLIGHT_LUA, &[self.key(tenant_id)], &[cutoff.to_string()])
                .await;
            return reply.as_vec().first().map(|v| v.as_i64()).unwrap_or(0);
        }
        let local = self.local.lock().unwrap();
        local
            .get(tenant_id)
            .map(|bucket| bucket.values().filter(|ts| **ts >= cutoff).count() as i64)
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryBackend;

    fn guard(limit: i64) -> ConcurrencyGuard {
        ConcurrencyGuard::new(Arc::new(MemoryBackend::new()), limit)
    }

    #[tokio::test]
    async fn enforces_limit_and_releases() {
        let guard = guard(2);
        let a = guard.acquire("acme", None).await;
        let b = guard.acquire("acme", None).await;
        assert!(a.is_some() && b.is_some());
        assert!(guard.acquire("acme", None).await.is_none());
        assert_eq!(guard.count("acme").await, 2);
        guard.release("acme", a.as_deref()).await;
        assert_eq!(guard.count("acme").await, 1);
        assert!(guard.acquire("acme", None).await.is_some());
    }

    #[tokio::test]
    async fn tenants_are_isolated() {
        let guard = guard(1);
        assert!(guard.acquire("acme", None).await.is_some());
        assert!(guard.acquire("acme", None).await.is_none());
        assert!(guard.acquire("globex", None).await.is_some());
    }

    #[tokio::test]
    async fn zero_limit_denies_everything() {
        let guard = guard(1);
        assert!(guard.acquire("acme", Some(0)).await.is_none());
    }

    #[tokio::test]
    async fn stale_entries_are_pruned() {
        let guard = ConcurrencyGuard::new(Arc::new(MemoryBackend::new()), 1);
        {
            let mut local = guard.local.lock().unwrap();
            let mut bucket = HashMap::new();
            bucket.insert("old".to_string(), 0i64);
            local.insert("acme".to_string(), bucket);
        }
        assert_eq!(guard.count("acme").await, 0);
        assert!(guard.acquire("acme", None).await.is_some());
    }

    #[tokio::test]
    async fn slot_releases_on_drop() {
        let guard = guard(1);
        {
            let _slot = guard.slot("acme", None).await.expect("slot");
            assert!(guard.acquire("acme", None).await.is_none());
        }
        assert_eq!(guard.count("acme").await, 0);
    }
}
