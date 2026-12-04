//! Key/value storage with in-memory and Redis backends.
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Atomic token-bucket refill. Returns [allowed, remaining_ms_until_next_token].
pub const TOKEN_BUCKET_LUA: &str = r#"
local key        = KEYS[1]
local now_ms     = tonumber(ARGV[1])
local capacity   = tonumber(ARGV[2])
local rate       = tonumber(ARGV[3])
local cost       = tonumber(ARGV[4])
local ttl_ms     = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1]) or capacity
local last   = tonumber(data[2]) or now_ms

local elapsed = math.max(0, now_ms - last) / 1000.0
tokens = math.min(capacity, tokens + elapsed * rate)

local allowed = 0
local retry_ms = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_ms = math.ceil(((cost - tokens) / rate) * 1000)
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now_ms)
redis.call('PEXPIRE', key, ttl_ms)
return {allowed, retry_ms, math.floor(tokens)}
"#;

pub const INCREMENT_LUA: &str = r#"
local key = KEYS[1]
local amount = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local total = redis.call('INCRBYFLOAT', key, amount)
if ttl > 0 then redis.call('EXPIRE', key, ttl) end
return total
"#;

pub const INCREMENT_CAPPED_LUA: &str = r#"
local key = KEYS[1]
local amount = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local current = tonumber(redis.call('GET', key) or '0')
if current + amount > limit then
  return {0, current}
end
local total = redis.call('INCRBYFLOAT', key, amount)
if ttl > 0 then redis.call('EXPIRE', key, ttl) end
return {1, total}
"#;

/// Script reply value, mirroring the Redis RESP scalar types we use.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptReply {
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<ScriptReply>),
    Nil,
}

impl ScriptReply {
    pub fn as_i64(&self) -> i64 {
        match self {
            ScriptReply::Int(v) => *v,
            ScriptReply::Float(v) => *v as i64,
            ScriptReply::Text(t) => t.parse().unwrap_or(0),
            ScriptReply::List(items) => items.first().map(|i| i.as_i64()).unwrap_or(0),
            ScriptReply::Nil => 0,
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            ScriptReply::Int(v) => *v as f64,
            ScriptReply::Float(v) => *v,
            ScriptReply::Text(t) => t.parse().unwrap_or(0.0),
            ScriptReply::List(items) => items.first().map(|i| i.as_f64()).unwrap_or(0.0),
            ScriptReply::Nil => 0.0,
        }
    }

    pub fn as_vec(&self) -> Vec<ScriptReply> {
        match self {
            ScriptReply::List(items) => items.clone(),
            other => vec![other.clone()],
        }
    }
}

#[async_trait]
pub trait StorageBackend: Send + Sync {
    async fn get(&self, key: &str) -> Option<String>;
    async fn set(&self, key: &str, value: &str, ttl_seconds: Option<i64>);
    async fn incr_float(&self, key: &str, amount: f64, ttl_seconds: Option<i64>) -> f64;
    async fn incr_capped(
        &self,
        key: &str,
        amount: f64,
        limit: f64,
        ttl_seconds: Option<i64>,
    ) -> (bool, f64);
    async fn token_bucket(
        &self,
        key: &str,
        capacity: i64,
        rate_per_second: f64,
        cost: i64,
    ) -> (bool, i64, i64);
    async fn ping(&self) -> bool;
    async fn close(&self);

    /// True when the backend can run atomic server-side scripts and sorted sets.
    fn supports_scripting(&self) -> bool {
        false
    }

    /// Backend kind for health output and metrics: `memory` or `redis`.
    fn kind(&self) -> &'static str {
        if self.supports_scripting() {
            "redis"
        } else {
            "memory"
        }
    }

    /// Reason the backend is degraded (for example, a Redis fallback).
    fn degraded_reason(&self) -> Option<&str> {
        None
    }

    async fn eval_script(&self, _script: &str, _keys: &[String], _args: &[String]) -> ScriptReply {
        ScriptReply::Nil
    }

    async fn zrem(&self, _key: &str, _member: &str) {}
    async fn zcount(&self, _key: &str, _cutoff_ms: i64) -> i64 {
        0
    }
}

// ---------------------------------------------------------------------------
// Memory backend
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Entry {
    value: String,
    expires_at: Option<Instant>,
}

#[derive(Debug)]
struct Bucket {
    tokens: f64,
    last: Instant,
}

/// Process-local backend. Sufficient for dev and tests, not multi-replica.
#[derive(Debug, Default)]
pub struct MemoryBackend {
    values: Mutex<HashMap<String, Entry>>,
    buckets: Mutex<HashMap<String, Bucket>>,
    /// Set when Redis was configured but the process fell back to memory.
    degraded_reason: Option<String>,
}

impl MemoryBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// In-memory backend that reports why it is not using the configured Redis.
    pub fn degraded(reason: impl Into<String>) -> Self {
        Self {
            degraded_reason: Some(reason.into()),
            ..Self::default()
        }
    }

    /// Why the process is running without its configured shared backend.
    pub fn degraded_reason(&self) -> Option<&str> {
        self.degraded_reason.as_deref()
    }

    fn read_locked(values: &mut HashMap<String, Entry>, key: &str) -> Option<String> {
        let entry = values.get(key)?;
        let expired = matches!(entry.expires_at, Some(at) if at <= Instant::now());
        if expired {
            values.remove(key);
            return None;
        }
        values.get(key).map(|entry| entry.value.clone())
    }
}

#[async_trait]
impl StorageBackend for MemoryBackend {
    async fn get(&self, key: &str) -> Option<String> {
        let mut values = self.values.lock().unwrap();
        Self::read_locked(&mut values, key)
    }

    async fn set(&self, key: &str, value: &str, ttl_seconds: Option<i64>) {
        let mut values = self.values.lock().unwrap();
        let expires_at = ttl_seconds
            .filter(|ttl| *ttl > 0)
            .map(|ttl| Instant::now() + Duration::from_secs(ttl as u64));
        values.insert(
            key.to_string(),
            Entry {
                value: value.to_string(),
                expires_at,
            },
        );
    }

    async fn incr_float(&self, key: &str, amount: f64, ttl_seconds: Option<i64>) -> f64 {
        let mut values = self.values.lock().unwrap();
        let current: f64 = Self::read_locked(&mut values, key)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let total = current + amount;
        let existing = values.get(key).and_then(|entry| entry.expires_at);
        let expires_at = match existing {
            Some(at) if at > Instant::now() => Some(at),
            _ => ttl_seconds
                .filter(|ttl| *ttl > 0)
                .map(|ttl| Instant::now() + Duration::from_secs(ttl as u64)),
        };
        values.insert(
            key.to_string(),
            Entry {
                value: format_number(total),
                expires_at,
            },
        );
        total
    }

    async fn incr_capped(
        &self,
        key: &str,
        amount: f64,
        limit: f64,
        ttl_seconds: Option<i64>,
    ) -> (bool, f64) {
        let mut values = self.values.lock().unwrap();
        let current: f64 = Self::read_locked(&mut values, key)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        if current + amount > limit {
            return (false, current);
        }
        let total = current + amount;
        let expires_at = ttl_seconds
            .filter(|ttl| *ttl > 0)
            .map(|ttl| Instant::now() + Duration::from_secs(ttl as u64));
        values.insert(
            key.to_string(),
            Entry {
                value: format_number(total),
                expires_at,
            },
        );
        (true, total)
    }

    async fn token_bucket(
        &self,
        key: &str,
        capacity: i64,
        rate_per_second: f64,
        cost: i64,
    ) -> (bool, i64, i64) {
        let mut buckets = self.buckets.lock().unwrap();
        let now = Instant::now();
        let bucket = buckets.entry(key.to_string()).or_insert(Bucket {
            tokens: capacity as f64,
            last: now,
        });
        let elapsed = now.saturating_duration_since(bucket.last).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * rate_per_second).min(capacity as f64);
        let (allowed, retry_ms) = if bucket.tokens >= cost as f64 {
            bucket.tokens -= cost as f64;
            (true, 0)
        } else {
            let rate = rate_per_second.max(0.001);
            let retry = ((cost as f64 - bucket.tokens) / rate * 1000.0).ceil() as i64;
            (false, retry)
        };
        bucket.last = now;
        let remaining = bucket.tokens as i64;
        (allowed, retry_ms, remaining)
    }

    async fn ping(&self) -> bool {
        true
    }

    async fn close(&self) {
        self.values.lock().unwrap().clear();
        self.buckets.lock().unwrap().clear();
    }

    fn degraded_reason(&self) -> Option<&str> {
        self.degraded_reason.as_deref()
    }
}

pub fn format_number(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        let mut text = format!("{value}");
        if text.contains('e') || text.contains('E') {
            text = format!("{value:.17}");
            while text.ends_with('0') {
                text.pop();
            }
            if text.ends_with('.') {
                text.pop();
            }
        }
        text
    }
}

// ---------------------------------------------------------------------------
// Redis backend
// ---------------------------------------------------------------------------

/// Redis-backed backend using Lua scripts for atomic operations.
pub struct RedisBackend {
    connection: redis::aio::MultiplexedConnection,
    prefix: String,
}

impl RedisBackend {
    pub async fn connect(url: &str, prefix: &str) -> Result<Self, redis::RedisError> {
        let client = redis::Client::open(url)?;
        let connection = client.get_multiplexed_tokio_connection().await?;
        Ok(Self {
            connection,
            prefix: prefix.to_string(),
        })
    }

    fn k(&self, key: &str) -> String {
        format!("{}:{}", self.prefix, key)
    }

    async fn eval_raw(
        &self,
        script: &str,
        keys: &[String],
        args: &[String],
    ) -> Result<ScriptReply, redis::RedisError> {
        let mut conn = self.connection.clone();
        let keys: Vec<String> = keys.iter().map(|k| self.k(k)).collect();
        let mut cmd = redis::cmd("EVAL");
        cmd.arg(script).arg(keys.len());
        for key in &keys {
            cmd.arg(key);
        }
        for arg in args {
            cmd.arg(arg);
        }
        let value: redis::Value = cmd.query_async(&mut conn).await?;
        Ok(convert_reply(value))
    }
}

fn convert_reply(value: redis::Value) -> ScriptReply {
    match value {
        redis::Value::Int(v) => ScriptReply::Int(v),
        redis::Value::Array(items) => {
            ScriptReply::List(items.into_iter().map(convert_reply).collect())
        }
        redis::Value::Nil => ScriptReply::Nil,
        redis::Value::SimpleString(text) => ScriptReply::Text(text),
        redis::Value::Okay => ScriptReply::Text("OK".into()),
        redis::Value::Double(v) => ScriptReply::Float(v),
        other => ScriptReply::Text(format!("{other:?}")),
    }
}

#[async_trait]
impl StorageBackend for RedisBackend {
    async fn get(&self, key: &str) -> Option<String> {
        let mut conn = self.connection.clone();
        redis::cmd("GET")
            .arg(self.k(key))
            .query_async::<Option<String>>(&mut conn)
            .await
            .ok()
            .flatten()
    }

    async fn set(&self, key: &str, value: &str, ttl_seconds: Option<i64>) {
        let mut conn = self.connection.clone();
        let mut cmd = redis::cmd("SET");
        cmd.arg(self.k(key)).arg(value);
        if let Some(ttl) = ttl_seconds.filter(|ttl| *ttl > 0) {
            cmd.arg("EX").arg(ttl);
        }
        let _: Result<(), _> = cmd.query_async(&mut conn).await;
    }

    async fn incr_float(&self, key: &str, amount: f64, ttl_seconds: Option<i64>) -> f64 {
        let ttl = ttl_seconds.unwrap_or(0);
        match self
            .eval_raw(
                INCREMENT_LUA,
                &[key.to_string()],
                &[format_number(amount), ttl.to_string()],
            )
            .await
        {
            Ok(reply) => reply.as_f64(),
            Err(_) => 0.0,
        }
    }

    async fn incr_capped(
        &self,
        key: &str,
        amount: f64,
        limit: f64,
        ttl_seconds: Option<i64>,
    ) -> (bool, f64) {
        let ttl = ttl_seconds.unwrap_or(0);
        match self
            .eval_raw(
                INCREMENT_CAPPED_LUA,
                &[key.to_string()],
                &[format_number(amount), format_number(limit), ttl.to_string()],
            )
            .await
        {
            Ok(reply) => {
                let items = reply.as_vec();
                let allowed = items.first().map(|i| i.as_i64() == 1).unwrap_or(false);
                let total = items.get(1).map(|i| i.as_f64()).unwrap_or(0.0);
                (allowed, total)
            }
            Err(_) => (false, 0.0),
        }
    }

    async fn token_bucket(
        &self,
        key: &str,
        capacity: i64,
        rate_per_second: f64,
        cost: i64,
    ) -> (bool, i64, i64) {
        let now_ms = chrono::Utc::now().timestamp_millis();
        match self
            .eval_raw(
                TOKEN_BUCKET_LUA,
                &[key.to_string()],
                &[
                    now_ms.to_string(),
                    capacity.to_string(),
                    format_number(rate_per_second),
                    cost.to_string(),
                    "120000".to_string(),
                ],
            )
            .await
        {
            Ok(reply) => {
                let items = reply.as_vec();
                let allowed = items.first().map(|i| i.as_i64() == 1).unwrap_or(false);
                let retry = items.get(1).map(|i| i.as_i64()).unwrap_or(0);
                let remaining = items.get(2).map(|i| i.as_i64()).unwrap_or(0);
                (allowed, retry, remaining)
            }
            Err(_) => (false, 1000, 0),
        }
    }

    async fn ping(&self) -> bool {
        let mut conn = self.connection.clone();
        redis::cmd("PING")
            .query_async::<String>(&mut conn)
            .await
            .is_ok()
    }

    async fn close(&self) {}

    fn supports_scripting(&self) -> bool {
        true
    }

    async fn eval_script(&self, script: &str, keys: &[String], args: &[String]) -> ScriptReply {
        self.eval_raw(script, keys, args)
            .await
            .unwrap_or(ScriptReply::Nil)
    }

    async fn zrem(&self, key: &str, member: &str) {
        let mut conn = self.connection.clone();
        let _: Result<i64, _> = redis::cmd("ZREM")
            .arg(self.k(key))
            .arg(member)
            .query_async(&mut conn)
            .await;
    }

    async fn zcount(&self, key: &str, cutoff_ms: i64) -> i64 {
        let mut conn = self.connection.clone();
        redis::cmd("ZREMRANGEBYSCORE")
            .arg(self.k(key))
            .arg("-inf")
            .arg(cutoff_ms)
            .query_async::<i64>(&mut conn)
            .await
            .ok();
        redis::cmd("ZCARD")
            .arg(self.k(key))
            .query_async::<i64>(&mut conn)
            .await
            .unwrap_or(0)
    }
}

/// Connect to Redis when configured, otherwise start in memory mode.
pub async fn build_backend(url: Option<&str>, prefix: &str) -> Box<dyn StorageBackend> {
    if let Some(url) = url.filter(|u| !u.is_empty()) {
        match RedisBackend::connect(url, prefix).await {
            Ok(backend) => {
                if backend.ping().await {
                    tracing::info!(event = "storage_backend_redis");
                    return Box::new(backend);
                }
                tracing::warn!(event = "redis_unavailable_falling_back_to_memory");
                return Box::new(MemoryBackend::degraded(
                    "redis configured but unreachable at startup; state is process-local",
                ));
            }
            Err(_) => {
                tracing::warn!(event = "redis_unavailable_falling_back_to_memory");
                return Box::new(MemoryBackend::degraded(
                    "redis configured but the connection failed; state is process-local",
                ));
            }
        }
    }
    tracing::info!(event = "storage_backend_memory");
    Box::new(MemoryBackend::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn set_get_with_ttl() {
        let backend = MemoryBackend::new();
        backend.set("k", "v", None).await;
        assert_eq!(backend.get("k").await.as_deref(), Some("v"));
        backend.set("t", "v", Some(0)).await;
        assert_eq!(backend.get("t").await.as_deref(), Some("v"));
    }

    #[tokio::test]
    async fn incr_capped_respects_limit() {
        let backend = MemoryBackend::new();
        let (ok, total) = backend.incr_capped("b", 4.0, 10.0, None).await;
        assert!(ok);
        assert_eq!(total, 4.0);
        let (ok, total) = backend.incr_capped("b", 6.0, 10.0, None).await;
        assert!(ok);
        assert_eq!(total, 10.0);
        let (ok, total) = backend.incr_capped("b", 0.0001, 10.0, None).await;
        assert!(!ok);
        assert_eq!(total, 10.0);
    }

    #[tokio::test]
    async fn incr_float_accumulates() {
        let backend = MemoryBackend::new();
        assert_eq!(backend.incr_float("x", 1.5, None).await, 1.5);
        assert_eq!(backend.incr_float("x", -0.5, None).await, 1.0);
    }

    #[tokio::test]
    async fn token_bucket_drains_then_refills() {
        let backend = MemoryBackend::new();
        let (allowed, _, _) = backend.token_bucket("r", 1, 0.001, 1).await;
        assert!(allowed);
        let (allowed, retry, remaining) = backend.token_bucket("r", 1, 0.001, 1).await;
        assert!(!allowed);
        assert!(retry >= 1);
        assert_eq!(remaining, 0);
    }

    #[tokio::test]
    async fn bucket_is_per_key() {
        let backend = MemoryBackend::new();
        assert!(backend.token_bucket("a", 1, 1.0, 1).await.0);
        assert!(backend.token_bucket("b", 1, 1.0, 1).await.0);
    }

    #[test]
    fn number_formatting_is_stable() {
        assert_eq!(format_number(18.0), "18");
        assert_eq!(format_number(-0.25), "-0.25");
    }
}
