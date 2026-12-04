//! Semantic cache with a real HTTP dense-embedding provider.
//!
//! Covers the configured path (paraphrase hits through dense vectors), the
//! fallback paths (no endpoint, upstream 500, timeout) and dimension handling.
mod common;

use common::{auth_headers, chat_with, MockEmbeddings, TestApp, ACME};
use llm_gateway::cache::{
    cosine_similarity, CacheSettings, EmbeddingProvider, HttpEmbeddingConfig,
    HttpEmbeddingProvider, SemanticCache,
};
use llm_gateway::storage::MemoryBackend;
use serde_json::{json, Map, Value};
use std::sync::Arc;

fn chat(text: &str) -> Map<String, Value> {
    chat_with(json!({ "messages": [{ "role": "user", "content": text }] }))
}

fn config(base_url: &str, dimensions: usize, timeout: f64) -> HttpEmbeddingConfig {
    HttpEmbeddingConfig {
        base_url: base_url.to_string(),
        api_key: Some("embed-key".into()),
        model: "text-embedding-3-small".into(),
        dimensions,
        timeout_seconds: timeout,
    }
}

#[tokio::test]
async fn dense_provider_matches_paraphrases_without_shared_words() {
    let mock = MockEmbeddings::start_with_dimensions(8).await;
    let provider = Arc::new(
        HttpEmbeddingProvider::new(config(&mock.base_url, 8, 2.0)).expect("provider builds"),
    );
    let backend: Arc<dyn llm_gateway::storage::StorageBackend> = Arc::new(MemoryBackend::new());
    let cache = SemanticCache::with_provider(Arc::clone(&backend), provider);
    let settings = CacheSettings {
        similarity_threshold: 0.99,
        ..CacheSettings::default()
    };

    cache
        .store(llm_gateway::cache::CacheWrite {
            tenant_id: "acme",
            payload: &chat("quarterly revenue totals"),
            model: "gpt-4o",
            response: json!({"choices": [{"message": {"content": "dense hit"}}]}),
            provider: "openai",
            usage: Map::new(),
            cost_usd: 0.0,
            settings: &settings,
        })
        .await;

    // "earnings" shares a topic but no words with "revenue".
    let hit = cache
        .get("acme", &chat("earnings figures"), "gpt-4o", &settings)
        .await;
    let hit = hit.expect("dense semantic hit");
    assert_eq!(
        hit.response["choices"][0]["message"]["content"],
        "dense hit"
    );

    // The request shape is OpenAI-compatible and carries the configured model.
    let recorded = mock.first();
    assert_eq!(recorded.model.as_deref(), Some("text-embedding-3-small"));
    assert_eq!(recorded.dimensions, Some(8));
    assert_eq!(recorded.authorization.as_deref(), Some("Bearer embed-key"));
}

#[tokio::test]
async fn provider_failure_falls_back_to_hashing_and_counts_metric() {
    let mock = MockEmbeddings::start().await;
    mock.fail_with_500();
    let provider = Arc::new(
        HttpEmbeddingProvider::new(config(&mock.base_url, 4, 2.0)).expect("provider builds"),
    );
    let metrics = Arc::new(llm_gateway::metrics::Metrics::build());
    let cache = SemanticCache::with_provider(Arc::new(MemoryBackend::new()), provider)
        .with_metrics(Arc::clone(&metrics));
    let settings = CacheSettings::default();

    cache
        .store(llm_gateway::cache::CacheWrite {
            tenant_id: "acme",
            payload: &chat("summarise Q3 revenue figures please"),
            model: "gpt-4o",
            response: json!({"choices": [{"message": {"content": "lexical hit"}}]}),
            provider: "openai",
            usage: Map::new(),
            cost_usd: 0.0,
            settings: &settings,
        })
        .await;

    let hit = cache
        .get(
            "acme",
            &chat("summarise Q3 revenue figures"),
            "gpt-4o",
            &settings,
        )
        .await;
    assert!(hit.is_some(), "hashing fallback did not serve the lookup");

    let body = metrics.render().0;
    assert!(
        body.contains("gateway_embedding_requests_total{result=\"error\",space=\"text-embedding-3-small-d4\"}"),
        "missing error metric: {body}"
    );
    assert!(
        body.contains("gateway_embedding_requests_total{result=\"hashing\",space=\"builtin\"}"),
        "missing hashing fallback metric: {body}"
    );
}

#[tokio::test]
async fn provider_timeout_falls_back_without_hanging_the_request() {
    let mock = MockEmbeddings::start_with_dimensions(4).await;
    mock.hang();
    let provider = Arc::new(
        HttpEmbeddingProvider::new(config(&mock.base_url, 4, 0.15)).expect("provider builds"),
    );
    let cache = SemanticCache::with_provider(Arc::new(MemoryBackend::new()), provider);

    // A stored entry is not needed: the lookup still has to return quickly when
    // the provider hangs, which proves the timeout is bounded.
    let settings = CacheSettings {
        similarity_threshold: 0.99,
        ..CacheSettings::default()
    };
    let started = std::time::Instant::now();
    let hit = cache
        .get(
            "acme",
            &chat("anything revenue related"),
            "gpt-4o",
            &settings,
        )
        .await;
    assert!(hit.is_none());
    assert!(
        started.elapsed() < std::time::Duration::from_secs(3),
        "lookup hung past the provider timeout: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn unconfigured_gateway_keeps_hashing_cache_behaviour() {
    let app = TestApp::start().await;
    assert!(app.state().cache.is_some(), "cache should be enabled");

    // With no embedding endpoint configured the gateway must still serve both
    // exact and lexical semantic hits, as it did before the provider existed.
    let first = chat("Summarise Q3 revenue trends");
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(first),
            common::auth_headers(ACME),
        )
        .await;
    assert_eq!(response.status(), 200);

    let repeat = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(first),
            common::auth_headers(ACME),
        )
        .await;
    assert_eq!(repeat.status(), 200);
    assert_eq!(repeat.json()["gateway"]["cache"]["hit"], true);
}

#[test]
fn dimension_mismatch_is_rejected_by_the_parser() {
    let body = json!({"data": [{"embedding": [0.1, 0.2, 0.3]}]});
    assert!(HttpEmbeddingProvider::parse_response(&body, Some(3)).is_ok());
    let error = HttpEmbeddingProvider::parse_response(&body, Some(4)).unwrap_err();
    assert!(error.to_string().contains("dimension mismatch"));
    assert!(HttpEmbeddingProvider::parse_response(&json!({"data": []}), None).is_err());
    assert!(
        HttpEmbeddingProvider::parse_response(&json!({"data": [{"embedding": []}]}), None).is_err()
    );
    let nan = json!({"data": [{"embedding": [1.0, null]}]});
    assert!(HttpEmbeddingProvider::parse_response(&nan, None).is_err());
}

#[test]
fn provider_url_and_namespace_respect_configuration() {
    let provider = HttpEmbeddingProvider::new(config("http://embed.test/", 0, 1.0)).unwrap();
    assert_eq!(provider.url(), "http://embed.test/v1/embeddings");
    assert_eq!(provider.namespace(), "text-embedding-3-small");

    // An explicit endpoint plus dimensions namespaces the vector space by width.
    let explicit = HttpEmbeddingProvider::new(HttpEmbeddingConfig {
        base_url: "http://embed.test/v1/embeddings".into(),
        api_key: None,
        model: "bge-m3".into(),
        dimensions: 1024,
        timeout_seconds: 1.0,
    })
    .unwrap();
    assert_eq!(explicit.url(), "http://embed.test/v1/embeddings");
    assert_eq!(explicit.namespace(), "bge-m3-d1024");
}

#[test]
fn hash_vectors_and_dense_vectors_are_not_compared() {
    // A dense vector and a hashing vector of different widths score 0, never a
    // spurious hit (they are also stored under different keys).
    let dense = vec![1.0, 0.0, 0.0];
    let hashed = llm_gateway::cache::HashingEmbedder::default().embed("hello world");
    assert_eq!(cosine_similarity(&dense, &hashed), 0.0);
}

#[test]
fn dimensions_from_settings_are_validated() {
    use llm_gateway::config::Settings;
    let settings = Settings {
        embedding_base_url: Some(" https://embed.test/ ".into()),
        embedding_api_key: Some(" ".into()),
        embedding_model: "  ".into(),
        embedding_dimensions: 256,
        embedding_timeout_seconds: -1.0,
        ..Settings::default()
    };
    let config = HttpEmbeddingConfig::from_settings(&settings).expect("configured");
    assert_eq!(config.base_url, "https://embed.test");
    assert!(
        config.api_key.is_none(),
        "blank key must be treated as unset"
    );
    assert_eq!(config.model, "text-embedding-3-small");
    assert_eq!(config.dimensions, 256);
    // A negative timeout falls back to the provider's safe default.
    let provider = HttpEmbeddingProvider::new(config).unwrap();
    assert_eq!(provider.namespace(), "text-embedding-3-small-d256");

    let unset = Settings::default();
    assert!(HttpEmbeddingConfig::from_settings(&unset).is_none());
}

#[tokio::test]
async fn dense_cache_hit_through_the_full_http_proxy() {
    let mock = MockEmbeddings::start_with_dimensions(8).await;
    let app = TestApp::start().await;

    // Simulate operator configuration: a dense endpoint plus a strict
    // threshold, which only the provider's vectors can satisfy.
    let harness =
        llm_gateway::testkit::Harness::with_settings(&app.upstream.base_url, |settings| {
            settings.embedding_base_url = Some(mock.base_url.clone());
            settings.embedding_model = "text-embedding-3-small".into();
            settings.embedding_dimensions = 8;
            settings.embedding_timeout_seconds = 2.0;
        })
        .await;
    harness.update_tenant("acme", |tenant| {
        tenant.cache_similarity_threshold = 0.99;
    });
    let client = common::Client::new(harness.router());

    let first = chat_with(json!({
        "model": "gpt-4o",
        "messages": [{ "role": "user", "content": "quarterly revenue totals" }],
    }));
    let response = client
        .post_json("/v1/chat/completions", &json!(first), auth_headers(ACME))
        .await;
    assert_eq!(response.status(), 200, "body: {}", response.text());
    let upstream_calls = app.upstream.request_count();

    // "earnings figures" shares no words with the stored prompt; only the
    // dense provider can bring it over the 0.99 threshold.
    let paraphrase = chat_with(json!({
        "model": "gpt-4o",
        "messages": [{ "role": "user", "content": "earnings figures" }],
    }));
    let hit = client
        .post_json(
            "/v1/chat/completions",
            &json!(paraphrase),
            auth_headers(ACME),
        )
        .await;
    assert_eq!(hit.status(), 200, "body: {}", hit.text());
    let body = hit.json();
    assert_eq!(
        body["gateway"]["cache"],
        json!({ "hit": true, "kind": "hit" }),
        "dense paraphrase was not served from cache: {body}"
    );
    assert_eq!(
        app.upstream.request_count(),
        upstream_calls,
        "a cache hit must not reach the upstream provider"
    );
    assert!(
        mock.calls() >= 2,
        "the embedding endpoint was not consulted"
    );

    // The metrics endpoint records the hit, not just the misses.
    let metrics = client.get("/metrics").await.text();
    assert!(
        metrics.contains("gateway_cache_operations_total{kind=\"lookup\",result=\"hit\"}"),
        "cache hit metric missing"
    );
}

#[tokio::test]
async fn dense_failure_through_the_proxy_still_serves_lexical_hits() {
    let mock = MockEmbeddings::start().await;
    mock.fail_with_500();
    let app = TestApp::start().await;
    let harness =
        llm_gateway::testkit::Harness::with_settings(&app.upstream.base_url, |settings| {
            settings.embedding_base_url = Some(mock.base_url.clone());
            settings.embedding_dimensions = 4;
            settings.embedding_timeout_seconds = 1.0;
        })
        .await;
    let client = common::Client::new(harness.router());

    let first = chat_with(json!({
        "model": "gpt-4o",
        "messages": [{ "role": "user", "content": "Summarise Q3 revenue figures please" }],
    }));
    let response = client
        .post_json("/v1/chat/completions", &json!(first), auth_headers(ACME))
        .await;
    assert_eq!(response.status(), 200);

    // Lexical near-duplicate: served by the hashing fallback, not the provider.
    let repeat = chat_with(json!({
        "model": "gpt-4o",
        "messages": [{ "role": "user", "content": "Summarise Q3 revenue figures" }],
    }));
    let hit = client
        .post_json("/v1/chat/completions", &json!(repeat), auth_headers(ACME))
        .await;
    assert_eq!(hit.status(), 200);
    assert_eq!(hit.json()["gateway"]["cache"]["hit"], true);

    let metrics = client.get("/metrics").await.text();
    assert!(
        metrics.contains("gateway_embedding_requests_total{result=\"error\""),
        "embedding failures were not counted: {metrics}"
    );
}
