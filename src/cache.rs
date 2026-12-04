//! Two-tier semantic caching for chat completions.
//!
//! * **Exact** — SHA-256 of the canonicalised request; safe at any temperature.
//! * **Semantic** — only when `temperature` is absent or `<= 0.2`, because at
//!   higher temperature the same prompt is *expected* to differ.
//!
//! Embeddings default to deterministic hashed unigram/bigram vectors (256 dims),
//! so no extra provider dependency or latency is introduced. Deployments that
//! already have a dense embedding model can plug one in through
//! [`EmbeddingProvider`] for better paraphrase matching; stored vectors are
//! namespaced per provider so the two spaces never mix, and any provider error
//! falls back to the built-in hashing embedder for that request.
use crate::storage::StorageBackend;
use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::Sha256;
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

/// Requests above this temperature are never served from the semantic cache.
pub const SEMANTIC_MAX_TEMPERATURE: f64 = 0.2;
/// Default cosine-similarity threshold; higher = stricter.
pub const DEFAULT_SIMILARITY_THRESHOLD: f64 = 0.92;
/// Candidate vectors compared per namespace lookup.
pub const MAX_SEMANTIC_CANDIDATES: usize = 200;
pub const DIMENSIONS: usize = 256;

fn stopwords() -> &'static HashSet<&'static str> {
    static STOPWORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    STOPWORDS.get_or_init(|| {
        [
            "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these",
            "those", "of", "to", "in", "on", "at", "for", "with", "from", "by", "as", "is", "are",
            "was", "were", "be", "been", "being", "do", "does", "did", "doing", "have", "has",
            "had", "having", "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
            "they", "them", "their", "please", "kindly", "just", "really", "about", "into", "over",
            "under", "again", "further", "once", "here", "there", "when", "where", "why", "how",
            "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no",
            "nor", "not", "only", "own", "same", "so", "too", "very", "can", "will", "would",
            "should", "could", "may", "might", "must", "shall",
        ]
        .into_iter()
        .collect()
    })
}

/// Error returned by an external embedding provider.
pub type EmbeddingError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Optional dense-embedding hook for the semantic cache.
///
/// The built-in [`HashingEmbedder`] is deliberately lexical: it is fast, local
/// and dependency-free, but it cannot match a paraphrase that shares no words
/// with the cached prompt. Supplying a provider replaces the *vector* used for
/// semantic lookups while leaving exact-match caching, thresholds, candidate
/// limits and TTLs untouched.
///
/// Embedding is asynchronous because a remote provider is a network call on the
/// request path. Returning an error simply falls back to the built-in embedder;
/// it never fails a gateway request.
#[async_trait::async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Stable identifier for the embedding space (for example a model name).
    ///
    /// It namespaces stored vectors, so two providers — or a provider and the
    /// built-in hashing space — can share a backend without cross-matching.
    fn namespace(&self) -> &str;

    /// Embed one prompt. The vector should be non-empty and finite.
    async fn embed(&self, text: &str) -> Result<Vec<f64>, EmbeddingError>;
}

/// Embedding provider backed by an OpenAI-compatible `POST /v1/embeddings`.
///
/// Requests run on the gateway's runtime with a short dedicated timeout, so a
/// slow embedding endpoint delays a cache lookup by at most
/// `CACHE_EMBEDDING_TIMEOUT_SECONDS` before the built-in hashing space takes
/// over. The HTTP client is built once and reused for pooling.
pub struct HttpEmbeddingProvider {
    client: reqwest::Client,
    url: String,
    api_key: Option<String>,
    model: String,
    dimensions: Option<usize>,
    namespace: String,
}

/// Configuration for [`HttpEmbeddingProvider`].
#[derive(Debug, Clone)]
pub struct HttpEmbeddingConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    /// Expected vector length; `0` accepts whatever the upstream returns.
    pub dimensions: usize,
    pub timeout_seconds: f64,
}

impl HttpEmbeddingConfig {
    /// Settings-derived configuration, or `None` when no endpoint is configured.
    pub fn from_settings(settings: &crate::config::Settings) -> Option<Self> {
        let base_url = settings.embedding_base_url.as_deref()?.trim();
        if base_url.is_empty() {
            return None;
        }
        Some(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key: settings
                .embedding_api_key
                .clone()
                .filter(|key| !key.trim().is_empty()),
            model: if settings.embedding_model.trim().is_empty() {
                "text-embedding-3-small".into()
            } else {
                settings.embedding_model.trim().to_string()
            },
            dimensions: settings.embedding_dimensions,
            timeout_seconds: settings.embedding_timeout_seconds,
        })
    }
}

impl HttpEmbeddingProvider {
    /// Build a provider. `dimensions` is requested upstream only when non-zero.
    pub fn new(config: HttpEmbeddingConfig) -> Result<Self, EmbeddingError> {
        let base_url = config.base_url.trim().trim_end_matches('/');
        if base_url.is_empty() {
            return Err("embedding base URL is empty".into());
        }
        if config.model.trim().is_empty() {
            return Err("embedding model is empty".into());
        }
        let timeout = if config.timeout_seconds > 0.0 && config.timeout_seconds.is_finite() {
            std::time::Duration::from_secs_f64(config.timeout_seconds)
        } else {
            std::time::Duration::from_secs(5)
        };
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|error| EmbeddingError::from(error.to_string()))?;
        let url = if base_url.ends_with("/embeddings") {
            base_url.to_string()
        } else {
            format!("{base_url}/v1/embeddings")
        };
        // The dimension is part of the space: the same model can expose several
        // widths (`dimensions` parameter), and those vectors must not mix.
        let namespace = if config.dimensions > 0 {
            format!("{}-d{}", config.model, config.dimensions)
        } else {
            config.model.clone()
        };
        Ok(Self {
            client,
            url,
            api_key: config.api_key,
            model: config.model,
            dimensions: (config.dimensions > 0).then_some(config.dimensions),
            namespace,
        })
    }

    /// Endpoint the provider posts to (exposed for diagnostics/tests).
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Parse an OpenAI embeddings response; validates shape and dimension.
    pub fn parse_response(
        body: &Value,
        dimensions: Option<usize>,
    ) -> Result<Vec<f64>, EmbeddingError> {
        let vector: Vec<f64> = body
            .get("data")
            .and_then(|data| data.as_array())
            .and_then(|items| items.first())
            .and_then(|item| item.get("embedding"))
            .and_then(|embedding| serde_json::from_value(embedding.clone()).ok())
            .ok_or("embedding response had no data[0].embedding")?;
        if vector.is_empty() {
            return Err("embedding response was empty".into());
        }
        if !vector.iter().all(|value| value.is_finite()) {
            return Err("embedding response contained non-finite values".into());
        }
        if let Some(expected) = dimensions {
            if vector.len() != expected {
                return Err(format!(
                    "embedding dimension mismatch: expected {expected}, got {}",
                    vector.len()
                )
                .into());
            }
        }
        Ok(vector)
    }

    fn payload(&self, text: &str) -> Value {
        let mut payload = serde_json::json!({
            "model": self.model,
            "input": text,
        });
        if let Some(dimensions) = self.dimensions {
            payload["dimensions"] = serde_json::json!(dimensions);
        }
        payload
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for HttpEmbeddingProvider {
    fn namespace(&self) -> &str {
        &self.namespace
    }

    async fn embed(&self, text: &str) -> Result<Vec<f64>, EmbeddingError> {
        let mut request = self.client.post(&self.url).json(&self.payload(text));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await.map_err(|error| {
            if error.is_timeout() {
                EmbeddingError::from("embedding request timed out")
            } else {
                EmbeddingError::from(error.to_string())
            }
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("embedding upstream returned {status}").into());
        }
        let body: Value = response
            .json()
            .await
            .map_err(|error| EmbeddingError::from(error.to_string()))?;
        Self::parse_response(&body, self.dimensions)
    }
}

/// One prompt embedded in a specific vector space.
struct Embedded {
    /// `None` for the built-in hashing space, which keeps its historical keys.
    namespace: Option<String>,
    vector: Vec<f64>,
}

/// Deterministic feature-hashing embedder over word unigrams and bigrams.
#[derive(Debug, Clone)]
pub struct HashingEmbedder {
    dimensions: usize,
}

impl Default for HashingEmbedder {
    fn default() -> Self {
        Self {
            dimensions: DIMENSIONS,
        }
    }
}

impl HashingEmbedder {
    pub fn new(dimensions: usize) -> Self {
        Self { dimensions }
    }

    pub fn embed(&self, text: &str) -> Vec<f64> {
        let mut vector = vec![0.0f64; self.dimensions];
        let raw_tokens = tokenize(&text.to_lowercase());
        let filtered: Vec<&String> = raw_tokens
            .iter()
            .filter(|t| !stopwords().contains(t.as_str()))
            .collect();
        let tokens: Vec<&String> = if filtered.is_empty() {
            raw_tokens.iter().collect()
        } else {
            filtered
        };
        if tokens.is_empty() {
            return vector;
        }

        let mut weighted: Vec<(String, f64)> = tokens.iter().map(|t| ((*t).clone(), 1.0)).collect();
        for pair in tokens.windows(2) {
            weighted.push((format!("{}_{}", pair[0], pair[1]), 0.6));
        }
        for (gram, weight) in weighted {
            let mut hasher = Blake2b::<U8>::new();
            hasher.update(gram.as_bytes());
            let digest = hasher.finalize();
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&digest);
            let index = (u64::from_le_bytes(bytes) as usize) % self.dimensions;
            let sign = if digest[0] & 1 == 1 { 1.0 } else { -1.0 };
            vector[index] += sign * weight;
        }
        let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            return vector;
        }
        vector.iter().map(|v| v / norm).collect()
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let nb = b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1e-12);
    dot / (na * nb)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheSettings {
    pub enabled: bool,
    pub ttl_seconds: i64,
    pub semantic: bool,
    pub similarity_threshold: f64,
    pub max_candidates: usize,
}

impl Default for CacheSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            ttl_seconds: 300,
            semantic: true,
            similarity_threshold: DEFAULT_SIMILARITY_THRESHOLD,
            max_candidates: MAX_SEMANTIC_CANDIDATES,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    #[serde(skip)]
    pub key: String,
    #[serde(default)]
    pub response: Value,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub usage: Map<String, Value>,
    #[serde(default)]
    pub cost_usd: f64,
    #[serde(default)]
    pub hits: i64,
}

impl CacheEntry {
    pub fn to_json(&self) -> String {
        serde_json::json!({
            "response": self.response,
            "model": self.model,
            "created_at": self.created_at,
            "provider": self.provider,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "hits": self.hits,
        })
        .to_string()
    }

    pub fn from_json(key: &str, raw: &str) -> Option<Self> {
        let mut entry: CacheEntry = serde_json::from_str(raw).ok()?;
        entry.key = key.to_string();
        Some(entry)
    }
}

/// Stable hash of the semantically relevant request fields.
///
/// Ephemeral fields (`stream`, `user`, request ids) are excluded so a client
/// cannot fragment its own cache, and keys are sorted so ordering is irrelevant.
pub fn canonical_request_hash(payload: &Map<String, Value>, model: &str) -> String {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(Value::Array(items)) = payload.get("messages") {
        for message in items {
            let Value::Object(map) = message else {
                continue;
            };
            let mut entry = Map::new();
            // Content precedes role so the canonical hash stays stable.
            entry.insert(
                "content".into(),
                map.get("content").cloned().unwrap_or(Value::Null),
            );
            entry.insert(
                "role".into(),
                map.get("role").cloned().unwrap_or(Value::Null),
            );
            messages.push(Value::Object(entry));
        }
    }

    let mut material = Map::new();
    material.insert(
        "max_tokens".into(),
        payload.get("max_tokens").cloned().unwrap_or(Value::Null),
    );
    material.insert("messages".into(), Value::Array(messages));
    material.insert("model".into(), Value::String(model.to_string()));
    material.insert(
        "stop".into(),
        payload.get("stop").cloned().unwrap_or(Value::Null),
    );
    material.insert(
        "system".into(),
        payload.get("system").cloned().unwrap_or(Value::Null),
    );
    material.insert(
        "temperature".into(),
        payload.get("temperature").cloned().unwrap_or(Value::Null),
    );
    material.insert(
        "top_p".into(),
        payload.get("top_p").cloned().unwrap_or(Value::Null),
    );

    let encoded = Value::Object(material).to_string();
    crate::tenants::hex_encode(&Sha256::digest(encoded.as_bytes()))
}

/// Extract the concatenated prompt text used for semantic matching.
pub fn prompt_text(payload: &Map<String, Value>) -> String {
    let mut pieces: Vec<String> = Vec::new();
    if let Some(Value::Array(messages)) = payload.get("messages") {
        for message in messages {
            let Value::Object(map) = message else {
                continue;
            };
            match map.get("content") {
                Some(Value::String(text)) => pieces.push(text.clone()),
                Some(Value::Array(blocks)) => {
                    for block in blocks {
                        if let Value::Object(block) = block {
                            if let Some(Value::String(text)) = block.get("text") {
                                pieces.push(text.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    pieces.join("\n")
}

/// Merge tenant defaults with per-request `cache` overrides.
pub fn resolve_cache_settings(
    tenant: &crate::tenants::TenantConfig,
    payload: &Map<String, Value>,
) -> CacheSettings {
    let mut settings = CacheSettings {
        enabled: tenant.cache_enabled,
        ttl_seconds: tenant.cache_ttl_seconds,
        semantic: tenant.cache_semantic,
        similarity_threshold: tenant.cache_similarity_threshold,
        max_candidates: MAX_SEMANTIC_CANDIDATES,
    };
    if let Some(Value::Object(overrides)) = payload.get("cache") {
        if let Some(value) = overrides.get("enabled") {
            settings.enabled = truthy(value);
        }
        if let Some(value) = overrides.get("ttl_seconds") {
            if let Some(ttl) = as_i64(value) {
                settings.ttl_seconds = ttl.max(0);
            }
        }
        if let Some(value) = overrides.get("semantic") {
            settings.semantic = truthy(value);
        }
    }
    settings
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::Null => false,
        Value::Number(number) => number.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn as_i64(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|f| f as i64)),
        Value::String(text) => text.trim().parse::<f64>().ok().map(|f| f as i64),
        Value::Bool(flag) => Some(*flag as i64),
        _ => None,
    }
}

/// True when the request may use the semantic tier.
pub fn semantic_eligible(payload: &Map<String, Value>) -> bool {
    match payload.get("temperature") {
        None | Some(Value::Null) => true,
        Some(value) => match value {
            Value::Number(number) => number
                .as_f64()
                .map(|f| f <= SEMANTIC_MAX_TEMPERATURE)
                .unwrap_or(false),
            Value::String(text) => text
                .trim()
                .parse::<f64>()
                .map(|f| f <= SEMANTIC_MAX_TEMPERATURE)
                .unwrap_or(false),
            _ => false,
        },
    }
}

/// Tenant-scoped exact + semantic cache.
/// Everything needed to store one completion, grouped for a readable call site.
pub struct CacheWrite<'a> {
    pub tenant_id: &'a str,
    pub payload: &'a Map<String, Value>,
    pub model: &'a str,
    pub response: Value,
    pub provider: &'a str,
    pub usage: Map<String, Value>,
    pub cost_usd: f64,
    pub settings: &'a CacheSettings,
}

pub struct SemanticCache {
    backend: Arc<dyn StorageBackend>,
    embedder: HashingEmbedder,
    /// Embedding spaces tried in order; empty means hashing only.
    providers: Vec<Arc<dyn EmbeddingProvider>>,
    /// Optional metrics sink for provider failures (kept out of `cache.rs` core).
    metrics: Option<Arc<crate::metrics::Metrics>>,
    prefix: String,
}

impl SemanticCache {
    pub fn new(backend: Arc<dyn StorageBackend>) -> Self {
        Self {
            backend,
            embedder: HashingEmbedder::default(),
            providers: Vec::new(),
            metrics: None,
            prefix: "cache".into(),
        }
    }

    pub fn with_embedder(backend: Arc<dyn StorageBackend>, embedder: HashingEmbedder) -> Self {
        Self {
            backend,
            embedder,
            providers: Vec::new(),
            metrics: None,
            prefix: "cache".into(),
        }
    }

    /// Use an external embedding provider for the semantic tier.
    ///
    /// Exact-match caching is unchanged. Vectors are stored under the
    /// provider's namespace, and a provider failure degrades to the built-in
    /// hashing embedder instead of surfacing an error to the caller.
    pub fn with_provider(
        backend: Arc<dyn StorageBackend>,
        provider: Arc<dyn EmbeddingProvider>,
    ) -> Self {
        Self {
            backend,
            embedder: HashingEmbedder::default(),
            providers: vec![provider],
            metrics: None,
            prefix: "cache".into(),
        }
    }

    /// Attach a metrics sink so fallbacks and dimension mismatches are counted.
    pub fn with_metrics(mut self, metrics: Arc<crate::metrics::Metrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Whether an external embedding provider is configured.
    pub fn uses_external_embedding(&self) -> bool {
        !self.providers.is_empty()
    }

    /// Namespace of the primary external embedding space, if any.
    pub fn embedding_namespace(&self) -> Option<&str> {
        self.providers.first().map(|provider| provider.namespace())
    }

    /// Embed `text`, trying providers in order and finally the hashing space.
    ///
    /// Every failure is logged and counted but never propagated: a cache miss
    /// is always preferable to a failed gateway request.
    async fn embed(&self, text: &str) -> Embedded {
        for provider in &self.providers {
            match provider.embed(text).await {
                Ok(vector)
                    if !vector.is_empty() && vector.iter().all(|value| value.is_finite()) =>
                {
                    self.record_embedding("ok", provider.namespace());
                    return Embedded {
                        namespace: Some(provider.namespace().to_string()),
                        vector,
                    };
                }
                Ok(vector) => {
                    tracing::warn!(
                        event = "embedding_provider_invalid",
                        namespace = %provider.namespace(),
                        len = vector.len(),
                        "embedding provider returned an unusable vector; using hashing fallback"
                    );
                    self.record_embedding("invalid", provider.namespace());
                }
                Err(error) => {
                    tracing::warn!(
                        event = "embedding_provider_failed",
                        namespace = %provider.namespace(),
                        error = %error,
                        "embedding provider failed; using hashing fallback"
                    );
                    self.record_embedding("error", provider.namespace());
                }
            }
        }
        if !self.providers.is_empty() {
            self.record_embedding("hashing", "builtin");
        }
        Embedded {
            namespace: None,
            vector: self.embedder.embed(text),
        }
    }

    fn record_embedding(&self, result: &str, space: &str) {
        if let Some(metrics) = &self.metrics {
            metrics.inc_embedding(result, space);
        }
    }

    fn exact_key(&self, tenant_id: &str, digest: &str) -> String {
        format!("{}:exact:{tenant_id}:{digest}", self.prefix)
    }

    fn index_key(&self, tenant_id: &str) -> String {
        format!("{}:index:{tenant_id}", self.prefix)
    }

    /// Vector key, namespaced by embedding space.
    ///
    /// The built-in hashing space keeps the original `vec:` layout so existing
    /// cache contents stay readable; external providers insert their namespace.
    fn vector_key(&self, namespace: Option<&str>, tenant_id: &str, digest: &str) -> String {
        match namespace {
            Some(namespace) => format!("{}:vec:{}:{tenant_id}:{digest}", self.prefix, namespace),
            None => format!("{}:vec:{tenant_id}:{digest}", self.prefix),
        }
    }

    /// Look up an exact match, then fall back to semantic similarity.
    pub async fn get(
        &self,
        tenant_id: &str,
        payload: &Map<String, Value>,
        model: &str,
        settings: &CacheSettings,
    ) -> Option<CacheEntry> {
        if !settings.enabled {
            return None;
        }
        let digest = canonical_request_hash(payload, model);

        if let Some(raw) = self.backend.get(&self.exact_key(tenant_id, &digest)).await {
            if let Some(mut entry) = CacheEntry::from_json(&digest, &raw) {
                entry.hits += 1;
                return Some(entry);
            }
        }

        if !settings.semantic || !semantic_eligible(payload) {
            return None;
        }
        let prompt = prompt_text(payload);
        if prompt.is_empty() {
            return None;
        }
        let query = self.embed(&prompt).await;

        let candidates: Vec<String> = self
            .backend
            .get(&self.index_key(tenant_id))
            .await
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();

        let mut best: Option<(f64, String)> = None;
        for candidate in candidates.iter().take(settings.max_candidates) {
            let Some(raw_vector) = self
                .backend
                .get(&self.vector_key(query.namespace.as_deref(), tenant_id, candidate))
                .await
            else {
                continue;
            };
            let Ok(vector) = serde_json::from_str::<Vec<f64>>(&raw_vector) else {
                continue;
            };
            let score = cosine_similarity(&query.vector, &vector);
            if best.as_ref().map(|(b, _)| score > *b).unwrap_or(true) {
                best = Some((score, candidate.clone()));
            }
        }

        if let Some((score, candidate)) = best {
            if score >= settings.similarity_threshold {
                let raw = self
                    .backend
                    .get(&self.exact_key(tenant_id, &candidate))
                    .await?;
                let mut entry = CacheEntry::from_json(&candidate, &raw)?;
                entry.hits += 1;
                return Some(entry);
            }
        }
        None
    }

    /// Store a completion in the exact tier and, when eligible, the semantic index.
    pub async fn store(&self, entry: CacheWrite<'_>) {
        let CacheWrite {
            tenant_id,
            payload,
            model,
            response,
            provider,
            usage,
            cost_usd,
            settings,
        } = entry;
        if !settings.enabled || settings.ttl_seconds <= 0 {
            return;
        }
        let digest = canonical_request_hash(payload, model);
        let entry = CacheEntry {
            key: digest.clone(),
            response,
            model: model.to_string(),
            created_at: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
            provider: provider.to_string(),
            usage,
            cost_usd,
            hits: 0,
        };
        self.backend
            .set(
                &self.exact_key(tenant_id, &digest),
                &entry.to_json(),
                Some(settings.ttl_seconds),
            )
            .await;

        if !settings.semantic || !semantic_eligible(payload) {
            return;
        }
        let prompt = prompt_text(payload);
        if prompt.is_empty() {
            return;
        }
        let embedded = self.embed(&prompt).await;
        self.backend
            .set(
                &self.vector_key(embedded.namespace.as_deref(), tenant_id, &digest),
                &serde_json::to_string(&embedded.vector).unwrap_or_else(|_| "[]".into()),
                Some(settings.ttl_seconds),
            )
            .await;

        let mut index: Vec<String> = self
            .backend
            .get(&self.index_key(tenant_id))
            .await
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        if !index.contains(&digest) {
            index.insert(0, digest);
        }
        index.truncate(MAX_SEMANTIC_CANDIDATES * 2);
        self.backend
            .set(
                &self.index_key(tenant_id),
                &serde_json::to_string(&index).unwrap_or_else(|_| "[]".into()),
                Some(settings.ttl_seconds),
            )
            .await;
    }

    /// Drop a tenant's index; entries expire on their own TTL.
    pub async fn invalidate(&self, tenant_id: &str) -> usize {
        let index: Vec<String> = self
            .backend
            .get(&self.index_key(tenant_id))
            .await
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        self.backend
            .set(&self.index_key(tenant_id), "[]", Some(1))
            .await;
        index.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryBackend;
    use serde_json::json;

    fn payload(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn chat(text: &str) -> Map<String, Value> {
        payload(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": text}],
        }))
    }

    fn cache() -> SemanticCache {
        SemanticCache::new(Arc::new(MemoryBackend::new()))
    }

    #[test]
    fn canonical_hash_ignores_key_order_and_ephemeral_fields() {
        let a = payload(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.1,
            "stream": true,
            "user": "abc",
        }));
        let b = payload(json!({
            "user": "zzz",
            "temperature": 0.1,
            "messages": [{"content": "hi", "role": "user"}],
            "model": "gpt-4o",
            "stream": false,
        }));
        assert_eq!(
            canonical_request_hash(&a, "gpt-4o"),
            canonical_request_hash(&b, "gpt-4o")
        );
        let c = payload(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.9,
        }));
        assert_ne!(
            canonical_request_hash(&a, "gpt-4o"),
            canonical_request_hash(&c, "gpt-4o")
        );
    }

    #[test]
    fn canonical_hash_is_sha256_hex() {
        let digest = canonical_request_hash(&chat("hello"), "gpt-4o");
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
        // Model participates in the key.
        assert_ne!(
            digest,
            canonical_request_hash(&chat("hello"), "gpt-4o-mini")
        );
    }

    #[test]
    fn embedder_is_unit_length_and_deterministic() {
        let embedder = HashingEmbedder::default();
        let vector = embedder.embed("Summarise Q3 revenue trends");
        assert_eq!(vector.len(), 256);
        let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        assert_eq!(vector, embedder.embed("Summarise Q3 revenue trends"));
    }

    #[test]
    fn embedder_captures_paraphrases() {
        let embedder = HashingEmbedder::default();
        let a = embedder.embed("summarise Q3 revenue figures please");
        let b = embedder.embed("Q3 revenue summary");
        let c = embedder.embed("write me a poem about volcanoes");
        assert!(cosine_similarity(&a, &b) > 0.5);
        assert!(cosine_similarity(&a, &c) < 0.2);
    }

    #[test]
    fn empty_embedding_is_zero_vector() {
        let embedder = HashingEmbedder::default();
        let vector = embedder.embed("");
        assert!(vector.iter().all(|v| *v == 0.0));
        assert_eq!(cosine_similarity(&vector, &vector), 0.0);
    }

    #[test]
    fn temperature_gate() {
        assert!(semantic_eligible(&chat("x")));
        assert!(semantic_eligible(&payload(json!({"temperature": 0.0}))));
        assert!(semantic_eligible(&payload(json!({"temperature": 0.2}))));
        assert!(!semantic_eligible(&payload(json!({"temperature": 0.21}))));
        assert!(!semantic_eligible(&payload(json!({"temperature": 1}))));
        assert!(!semantic_eligible(&payload(json!({"temperature": "hot"}))));
        assert!(semantic_eligible(&payload(json!({"temperature": "0.1"}))));
    }

    #[tokio::test]
    async fn exact_hit_returns_cached_response() {
        let cache = cache();
        let settings = CacheSettings::default();
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("hello"),
                model: "gpt-4o",
                response: json!({"choices": [{"message": {"content": "hi there"}}]}),
                provider: "openai",
                usage: json!({"prompt_tokens": 3, "completion_tokens": 2})
                    .as_object()
                    .unwrap()
                    .clone(),
                cost_usd: 0.0001,
                settings: &settings,
            })
            .await;
        let hit = cache.get("acme", &chat("hello"), "gpt-4o", &settings).await;
        let hit = hit.expect("exact hit");
        assert_eq!(hit.response["choices"][0]["message"]["content"], "hi there");
        assert_eq!(hit.hits, 1);
        assert_eq!(hit.provider, "openai");
    }

    #[tokio::test]
    async fn cache_is_tenant_scoped() {
        let cache = cache();
        let settings = CacheSettings::default();
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("hello"),
                model: "gpt-4o",
                response: json!({"ok": true}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        assert!(cache
            .get("acme", &chat("hello"), "gpt-4o", &settings)
            .await
            .is_some());
        assert!(cache
            .get("globex", &chat("hello"), "gpt-4o", &settings)
            .await
            .is_none());
    }

    #[tokio::test]
    async fn semantic_hit_for_paraphrase_only_when_deterministic() {
        let cache = cache();
        // Hashed bigrams score this pair at 0.5429; the default 0.92 is far
        // stricter than lexical overlap warrants.
        let settings = CacheSettings {
            similarity_threshold: 0.5,
            ..CacheSettings::default()
        };
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("summarise Q3 revenue figures please"),
                model: "gpt-4o",
                response: json!({"answer": "up 12%"}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        let hit = cache
            .get("acme", &chat("Q3 revenue summary"), "gpt-4o", &settings)
            .await;
        assert!(hit.is_some());

        let hot = payload(json!({
            "messages": [{"role": "user", "content": "Q3 revenue summary"}],
            "temperature": 0.9,
        }));
        assert!(cache.get("acme", &hot, "gpt-4o", &settings).await.is_none());
    }

    #[tokio::test]
    async fn high_temperature_still_uses_exact_cache() {
        let cache = cache();
        let settings = CacheSettings::default();
        let request = payload(json!({
            "messages": [{"role": "user", "content": "same"}],
            "temperature": 1.2,
        }));
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &request,
                model: "gpt-4o",
                response: json!({"x": 1}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        assert!(cache
            .get("acme", &request, "gpt-4o", &settings)
            .await
            .is_some());
    }

    #[tokio::test]
    async fn disabled_cache_and_zero_ttl_skip_storage() {
        let cache = cache();
        let settings = CacheSettings {
            enabled: false,
            ..CacheSettings::default()
        };
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("x"),
                model: "gpt-4o",
                response: json!({}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        assert!(cache
            .get("acme", &chat("x"), "gpt-4o", &settings)
            .await
            .is_none());

        let zero = CacheSettings {
            ttl_seconds: 0,
            ..CacheSettings::default()
        };
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("y"),
                model: "gpt-4o",
                response: json!({}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &zero,
            })
            .await;
        assert!(cache
            .get("acme", &chat("y"), "gpt-4o", &zero)
            .await
            .is_none());
    }

    #[tokio::test]
    async fn request_override_disables_cache() {
        let tenant = serde_json::from_value::<crate::tenants::TenantConfig>(json!({
            "id": "acme", "key_hash": crate::tenants::hash_api_key("k"),
        }))
        .unwrap();
        let request = payload(json!({
            "messages": [{"role": "user", "content": "x"}],
            "cache": {"enabled": false, "ttl_seconds": 60, "semantic": false},
        }));
        let settings = resolve_cache_settings(&tenant, &request);
        assert!(!settings.enabled);
        assert_eq!(settings.ttl_seconds, 60);
        assert!(!settings.semantic);
    }

    #[tokio::test]
    async fn invalidate_reports_index_size() {
        let cache = cache();
        let settings = CacheSettings::default();
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("a"),
                model: "gpt-4o",
                response: json!({}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("b"),
                model: "gpt-4o",
                response: json!({}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;
        assert_eq!(cache.invalidate("acme").await, 2);
        assert_eq!(cache.invalidate("acme").await, 0);
    }

    /// Dense provider whose similarity is driven by a shared topic tag rather
    /// than shared words — something the lexical hashing embedder cannot do.
    struct TopicEmbedder {
        /// Number of calls, to prove the hook is actually used.
        calls: std::sync::atomic::AtomicUsize,
        fail: bool,
    }

    impl TopicEmbedder {
        fn new(fail: bool) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                fail,
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl EmbeddingProvider for TopicEmbedder {
        fn namespace(&self) -> &str {
            "topic-test-v1"
        }

        async fn embed(&self, text: &str) -> Result<Vec<f64>, EmbeddingError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail {
                return Err("provider offline".into());
            }
            let lowered = text.to_lowercase();
            // Synonym-equivalence without lexical overlap.
            let topic = if lowered.contains("revenue") || lowered.contains("earnings") {
                1.0
            } else {
                0.0
            };
            Ok(vec![topic, 1.0 - topic])
        }
    }

    #[tokio::test]
    async fn provider_vectors_are_namespaced_and_default_is_unchanged() {
        let backend = Arc::new(MemoryBackend::new());
        let provider: Arc<dyn EmbeddingProvider> = Arc::new(TopicEmbedder::new(false));
        let cache =
            SemanticCache::with_provider(Arc::clone(&backend) as Arc<dyn StorageBackend>, provider);
        let settings = CacheSettings::default();
        let payload = chat("quarterly revenue totals");
        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &payload,
                model: "gpt-4o",
                response: json!({"choices": []}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;

        let digest = canonical_request_hash(&payload, "gpt-4o");
        assert!(
            backend
                .get(&format!("cache:vec:topic-test-v1:acme:{digest}"))
                .await
                .is_some(),
            "provider vector was not stored under its namespace"
        );
        assert!(
            backend
                .get(&format!("cache:vec:acme:{digest}"))
                .await
                .is_none(),
            "provider vector leaked into the hashing namespace"
        );

        // Default construction still uses the historical key layout, so an
        // unconfigured cache behaves exactly as before.
        let unconfigured = SemanticCache::new(Arc::new(MemoryBackend::new()));
        assert_eq!(
            unconfigured.vector_key(None, "acme", "abc"),
            "cache:vec:acme:abc"
        );
        assert_eq!(
            unconfigured.vector_key(Some("dense-v1"), "acme", "abc"),
            "cache:vec:dense-v1:acme:abc"
        );
    }

    #[tokio::test]
    async fn provider_failure_falls_back_to_hashing() {
        let provider = Arc::new(TopicEmbedder::new(true));
        let cache = SemanticCache::with_provider(
            Arc::new(MemoryBackend::new()),
            Arc::clone(&provider) as Arc<dyn EmbeddingProvider>,
        );
        let settings = CacheSettings::default();

        cache
            .store(CacheWrite {
                tenant_id: "acme",
                payload: &chat("summarise Q3 revenue figures please"),
                model: "gpt-4o",
                response: json!({"choices": [{"message": {"content": "summary"}}]}),
                provider: "openai",
                usage: Map::new(),
                cost_usd: 0.0,
                settings: &settings,
            })
            .await;

        // The hashing fallback still powers a lexical near-duplicate hit.
        let hit = cache
            .get(
                "acme",
                &chat("summarise Q3 revenue figures"),
                "gpt-4o",
                &settings,
            )
            .await;
        assert!(hit.is_some(), "hashing fallback did not serve the request");
        assert!(provider.calls() >= 2);
    }

    #[test]
    fn prompt_text_reads_blocks_and_strings() {
        let request = payload(json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "block"}]},
            ]
        }));
        assert_eq!(prompt_text(&request), "sys\nblock");
    }
}
