//! Observability (metrics/tracing), secret management, SIEM export and
//! distributed concurrency tests.
//!
//! Port of `tests/test_v2_observability.py`.
mod common;

use common::{auth_headers, chat_payload, chat_with, TestApp, ACME};
use llm_gateway::audit::{AuditExporter, AuditRecord, ExportSink, FileExporter, HttpExporter};
use llm_gateway::concurrency::ConcurrencyGuard;
use llm_gateway::metrics::{Metrics, RequestMetrics};
use llm_gateway::secrets::{
    EnvSecretProvider, SecretManager, SecretProvider, SecretRef, VaultSecretProvider,
};
use llm_gateway::storage::{MemoryBackend, ScriptReply, StorageBackend};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

// --------------------------------------------------------------------------- //
// Prometheus
// --------------------------------------------------------------------------- //

async fn chat(app: &TestApp) -> common::Resp {
    app.client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(ACME),
        )
        .await
}

#[tokio::test]
async fn metrics_endpoint_exposes_histograms() {
    let app = TestApp::start().await;
    let _ = chat(&app).await;

    let response = app.client.get("/metrics").await;
    assert_eq!(response.status(), 200);
    let body = response.text();
    assert!(body.contains("gateway_request_duration_seconds_bucket"));
    assert!(body.contains("gateway_requests_total"));
    assert!(body.contains("gateway_tokens_total"));
    // Tenant/model labels present, prompt content never leaked.
    assert!(body.contains("tenant=\"acme\""));
    assert!(!body.contains("Say hello"));
}

#[tokio::test]
async fn streaming_metrics() {
    let app = TestApp::start().await;
    let payload = chat_with(json!({ "stream": true }));
    let response = app
        .client
        .post_json("/v1/chat/completions", &json!(payload), auth_headers(ACME))
        .await;
    let _ = response.sse_lines();

    let body = app.client.get("/metrics").await.text();
    assert!(body.contains("gateway_time_to_first_token_seconds_bucket"));
    assert!(body.contains("stream=\"true\""));
}

#[tokio::test]
async fn error_metrics_by_code() {
    let app = TestApp::start().await;
    let _ = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers("bad"),
        )
        .await;
    let body = app.client.get("/metrics").await.text();
    assert!(body.contains("gateway_requests_total"));
}

#[tokio::test]
async fn metrics_summary_endpoint() {
    let app = TestApp::start().await;
    let _ = chat(&app).await;

    let summary = app.client.get("/admin/metrics/summary").await.json();
    assert!(summary["latency_by_tenant"].is_object());
    let acme = &summary["latency_by_tenant"]["acme"];
    assert!(acme["count"].as_u64().unwrap_or(0) >= 1);
    assert!(acme["p95"].as_f64().unwrap_or(-1.0) >= 0.0);
}

#[test]
fn metrics_singleton_is_stable() {
    let metrics = Metrics::build();
    metrics.record_request(&RequestMetrics {
        tenant: "t",
        model: "m",
        provider: "p",
        streaming: false,
        status: 200,
        latency_s: 0.1,
        cache: "miss",
        prompt_tokens: 5,
        completion_tokens: 5,
        cost_usd: 0.001,
        error_code: None,
    });
    let (body, _) = metrics.render();
    assert!(body.contains("gateway_requests_total"));
}

// --------------------------------------------------------------------------- //
// Tracing headers
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn trace_id_header_present() {
    let app = TestApp::start().await;
    let response = chat(&app).await;
    assert_eq!(response.status(), 200);
    assert!(!response.header("x-request-id").is_empty());
}

#[tokio::test]
async fn gateway_meta_includes_new_fields() {
    let app = TestApp::start().await;
    let response = chat(&app).await;
    let meta = &response.json()["gateway"];
    assert_eq!(meta["cache"]["hit"], false);
    assert!(!meta["request_id"].as_str().unwrap_or("").is_empty());
}

// --------------------------------------------------------------------------- //
// Secrets
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn env_secret_provider() {
    // The name is test-only and namespaced so parallel tests cannot collide.
    std::env::set_var("MY_TEST_SECRET", "s3cr3t");
    let provider = EnvSecretProvider;
    assert_eq!(
        provider.fetch(&SecretRef::env("MY_TEST_SECRET")).await,
        Some("s3cr3t".to_string())
    );
    assert_eq!(
        provider.fetch(&SecretRef::env("DOES_NOT_EXIST")).await,
        None
    );
    std::env::remove_var("MY_TEST_SECRET");
}

#[tokio::test]
async fn secret_manager_caches_and_expires() {
    std::env::set_var("CACHED_SECRET", "first");
    let manager = SecretManager::new(Default::default(), 60, false);
    assert_eq!(
        manager
            .resolve(&SecretRef::env("CACHED_SECRET"))
            .await
            .unwrap(),
        Some("first".to_string())
    );

    std::env::set_var("CACHED_SECRET", "second");
    // Still cached.
    assert_eq!(
        manager
            .resolve(&SecretRef::env("CACHED_SECRET"))
            .await
            .unwrap(),
        Some("first".to_string())
    );

    manager.clear();
    assert_eq!(
        manager
            .resolve(&SecretRef::env("CACHED_SECRET"))
            .await
            .unwrap(),
        Some("second".to_string())
    );
    std::env::remove_var("CACHED_SECRET");
}

/// A captured Vault request.
#[derive(Debug, Clone)]
struct Captured {
    path: String,
    token: String,
}

/// A tiny HTTP server standing in for Vault (the `httpx.MockTransport` role).
struct VaultStub {
    address: String,
    requests: Arc<Mutex<Vec<Captured>>>,
    shutdown: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
}

impl VaultStub {
    /// Start a stub that replies with `reply(request)`, or 500 when it errors.
    async fn start(reply: fn() -> Result<(u16, Value), ()>) -> Self {
        use axum::extract::{Request, State};
        use axum::response::{IntoResponse, Response};
        use axum::routing::get;
        use axum::Router;

        #[derive(Clone)]
        struct StubState {
            requests: Arc<Mutex<Vec<Captured>>>,
            reply: fn() -> Result<(u16, Value), ()>,
        }

        async fn handle(State(state): State<StubState>, request: Request) -> Response {
            state.requests.lock().unwrap().push(Captured {
                path: request.uri().path().to_string(),
                token: request
                    .headers()
                    .get("x-vault-token")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("")
                    .to_string(),
            });
            match (state.reply)() {
                Ok((status, body)) => (
                    axum::http::StatusCode::from_u16(status).unwrap(),
                    axum::Json(body),
                )
                    .into_response(),
                // A connection-level failure is best simulated by an abrupt 500.
                Err(()) => axum::http::StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        }

        let requests = Arc::new(Mutex::new(Vec::new()));
        let router = Router::new()
            .route("/{*rest}", get(handle))
            .with_state(StubState {
                requests: Arc::clone(&requests),
                reply,
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind vault stub");
        let address: SocketAddr = listener.local_addr().expect("local addr");
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        Self {
            address: format!("http://{address}"),
            requests,
            shutdown: Arc::new(Mutex::new(Some(tx))),
        }
    }

    fn captured(&self) -> Vec<Captured> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for VaultStub {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

fn kv_v2_openai() -> Result<(u16, Value), ()> {
    Ok((200, json!({"data": {"data": {"api_key": "sk-from-vault"}}})))
}

fn kv_v2_fields() -> Result<(u16, Value), ()> {
    Ok((
        200,
        json!({"data": {"data": {"key": "abc", "other": "xyz"}}}),
    ))
}

#[tokio::test]
async fn vault_provider_reads_kv_v2() {
    let stub = VaultStub::start(kv_v2_openai).await;
    let provider = VaultSecretProvider::new(&stub.address, Some("vault-token".into()), "secret");

    let value = provider
        .fetch(&SecretRef::new(
            "openai/api-key",
            llm_gateway::secrets::Backend::Vault,
        ))
        .await;
    assert_eq!(value, Some("sk-from-vault".to_string()));

    let captured = stub.captured();
    assert_eq!(captured[0].token, "vault-token");
    assert_eq!(captured[0].path, "/v1/secret/data/openai/api-key");
}

#[tokio::test]
async fn vault_provider_field_selection() {
    let stub = VaultStub::start(kv_v2_fields).await;
    let provider = VaultSecretProvider::new(&stub.address, Some("t".into()), "secret");
    let value = provider
        .fetch(&SecretRef::new(
            "p#key",
            llm_gateway::secrets::Backend::Vault,
        ))
        .await;
    assert_eq!(value, Some("abc".to_string()));
}

#[tokio::test]
async fn vault_unreachable_returns_none() {
    // A closed port: connect fails fast and the provider degrades to `None`.
    let provider = VaultSecretProvider::new("http://127.0.0.1:1", Some("t".into()), "secret");
    let value = provider
        .fetch(&SecretRef::new("x", llm_gateway::secrets::Backend::Vault))
        .await;
    assert_eq!(value, None);
}

#[tokio::test]
async fn credential_resolved_through_secret_manager() {
    // Tenant credentials using `secret:` are resolved at request time.
    std::env::set_var("OPENAI_TEST_SECRET", "sk-resolved-from-env");
    let app = TestApp::start().await;
    app.harness.update_tenant("acme", |tenant| {
        let mut entry = serde_json::Map::new();
        entry.insert("secret".into(), json!("OPENAI_TEST_SECRET"));
        tenant.credentials.insert("openai".into(), entry);
    });

    let response = chat(&app).await;
    assert_eq!(response.status(), 200);
    assert_eq!(
        app.upstream.first().headers["authorization"],
        "Bearer sk-resolved-from-env"
    );
    std::env::remove_var("OPENAI_TEST_SECRET");
}

// --------------------------------------------------------------------------- //
// SIEM export
// --------------------------------------------------------------------------- //

fn audit_record(index: usize) -> AuditRecord {
    AuditRecord::now(
        "acme",
        format!("r{index}"),
        "gpt-4o",
        "openai",
        200,
        12.5,
        10,
        5,
        15,
        0.001,
        false,
        "/v1/chat/completions",
        "ok",
        2,
    )
}

#[test]
fn audit_record_schema() {
    let payload = audit_record(1).as_dict();
    assert_eq!(payload["schema_version"], "2.0");
    assert_eq!(payload["event_type"], "llm_gateway.audit");
    assert_eq!(payload["pii_redactions"], 2);
    // No prompt/completion text is ever part of the audit schema.
    assert!(payload.get("messages").is_none());
    assert!(payload.get("content").is_none());
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let unique = format!(
        "llmgw-{}-{}-{name}",
        std::process::id(),
        chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
    );
    std::env::temp_dir().join(unique)
}

#[tokio::test]
async fn file_exporter_batches() {
    let path = temp_path("audit.ndjson");
    let exporter = AuditExporter::new(
        Some(Arc::new(FileExporter::new(&path))),
        2,
        0.05,
        1000,
        None,
    );
    for index in 0..5 {
        exporter.enqueue(audit_record(index));
    }
    // Flush repeatedly, as the Python test does; each call ships one batch.
    for _ in 0..3 {
        let _ = exporter.flush().await;
    }

    let contents = std::fs::read_to_string(&path).expect("audit file exists");
    let lines: Vec<&str> = contents.trim().lines().collect();
    assert_eq!(lines.len(), 5);
    let first: Value = serde_json::from_str(lines[0]).expect("ndjson record");
    assert_eq!(first["tenant_id"], "acme");
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn http_exporter_posts_json_batch() {
    // A local server records each POST body, like `httpx.MockTransport`.
    use axum::body::Body;
    use axum::extract::State;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::Router;

    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::clone(&captured);

    async fn handle(
        State(captured): State<Arc<Mutex<Vec<Value>>>>,
        body: Body,
    ) -> impl IntoResponse {
        let bytes = axum::body::to_bytes(body, 1024 * 1024)
            .await
            .unwrap_or_default();
        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        captured.lock().unwrap().push(value);
        axum::http::StatusCode::ACCEPTED
    }

    let router = Router::new()
        .route("/ingest", post(handle))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind siem stub");
    let address: SocketAddr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let exporter = HttpExporter::new(format!("http://{address}/ingest"), Vec::new(), false);
    exporter
        .send(&[json!({"a": 1}), json!({"b": 2})])
        .await
        .expect("siem post succeeds");

    let bodies = captured.lock().unwrap().clone();
    assert_eq!(bodies, vec![json!([{"a": 1}, {"b": 2}])]);
}

#[tokio::test]
async fn exporter_drops_when_backend_fails() {
    // Point at a port with no listener: every send fails at transport level.
    let sink = Arc::new(HttpExporter::new(
        "http://127.0.0.1:1/ingest",
        Vec::new(),
        false,
    ));
    let exporter = AuditExporter::new(Some(sink), 1, 0.1, 1000, None);
    exporter.enqueue(audit_record(0));

    assert_eq!(exporter.flush().await, 0);
    assert!(exporter.stats()["dropped"].as_u64().unwrap() >= 1);
    // The gateway must not raise; the buffer is cleared and a cooldown engages.
    assert_eq!(exporter.flush().await, 0);
    assert_eq!(exporter.stats()["buffered"], 0);
}

/// A sink that always accepts, so buffering can be tested in isolation.
struct OkSink;

#[async_trait::async_trait]
impl ExportSink for OkSink {
    fn name(&self) -> &'static str {
        "ok"
    }

    async fn send(&self, _records: &[Value]) -> Result<(), String> {
        Ok(())
    }

    async fn close(&self) {}
}

#[tokio::test]
async fn exporter_buffer_is_bounded() {
    let exporter = AuditExporter::new(Some(Arc::new(OkSink)), 100, 0.1, 3, None);
    for index in 0..10 {
        exporter.enqueue(audit_record(index));
    }
    assert_eq!(exporter.stats()["buffered"], 3);
    assert_eq!(exporter.stats()["dropped"], 7);
}

#[tokio::test]
async fn siem_disabled_by_default() {
    let app = TestApp::start().await;
    assert!(!app.state().exporter.enabled());
    app.state().exporter.enqueue(audit_record(0));
    assert_eq!(app.state().exporter.stats()["buffered"], 0);
}

#[tokio::test]
async fn siem_export_end_to_end() {
    // Configure the exporter through settings so the gateway's own audit hook
    // enqueues the record — no hand-written records.
    let upstream = common::MockUpstream::start().await;
    let path = temp_path("siem.ndjson");
    let file = path.to_string_lossy().to_string();
    let harness = llm_gateway::testkit::Harness::with_settings(&upstream.base_url, |settings| {
        settings.siem_sink = "file".into();
        settings.siem_file_path = Some(file.clone());
        settings.siem_batch_size = 1;
        settings.siem_flush_interval_seconds = 0.1;
    })
    .await;
    assert!(harness.state.exporter.enabled());

    let client = common::Client::new(harness.router());
    let response = client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(ACME),
        )
        .await;
    assert_eq!(response.status(), 200);

    assert_eq!(harness.state.exporter.flush().await, 1);
    let contents = std::fs::read_to_string(&path).expect("siem file exists");
    let record: Value = serde_json::from_str(contents.trim()).expect("ndjson record");
    assert_eq!(record["tenant_id"], "acme");
    assert_eq!(record["status_code"], 200);
    assert!(record.get("messages").is_none());
    let _ = std::fs::remove_file(&path);
}

// --------------------------------------------------------------------------- //
// Distributed concurrency
// --------------------------------------------------------------------------- //

fn guard(limit: i64) -> ConcurrencyGuard {
    ConcurrencyGuard::new(Arc::new(MemoryBackend::new()), limit)
}

#[tokio::test]
async fn concurrency_guard_enforces_limit() {
    let guard = guard(2);
    let first = guard.acquire("acme", Some(2)).await;
    let second = guard.acquire("acme", Some(2)).await;
    let third = guard.acquire("acme", Some(2)).await;
    assert!(first.is_some() && second.is_some());
    assert!(third.is_none());

    guard.release("acme", first.as_deref()).await;
    assert_eq!(guard.count("acme").await, 1);
    assert!(guard.acquire("acme", Some(2)).await.is_some());
}

#[tokio::test]
async fn concurrency_is_per_tenant() {
    let guard = guard(1);
    assert!(guard.acquire("a", Some(1)).await.is_some());
    assert!(guard.acquire("b", Some(1)).await.is_some());
}

#[tokio::test]
async fn concurrency_rejects_with_429() {
    let app = TestApp::start().await;
    app.harness
        .update_tenant("acme", |tenant| tenant.max_concurrent_requests = Some(1));

    let token = app.state().concurrency.acquire("acme", Some(1)).await;
    let response = chat(&app).await;
    assert_eq!(response.status(), 429);
    assert_eq!(response.error_code(), "concurrency_limited");
    assert_eq!(response.header("retry-after"), "1");

    app.state()
        .concurrency
        .release("acme", token.as_deref())
        .await;
}

/// Let spawned release tasks run on a current-thread runtime.
async fn settle() {
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn concurrency_slot_released_after_stream() {
    let app = TestApp::start().await;
    let payload = chat_with(json!({ "stream": true }));
    let response = app
        .client
        .post_json("/v1/chat/completions", &json!(payload), auth_headers(ACME))
        .await;
    let _ = response.sse_lines();

    // The guard releases from `Drop`, which hands work to the runtime.
    settle().await;
    assert_eq!(app.state().concurrency.count("acme").await, 0);
}

#[tokio::test]
async fn stale_entries_are_pruned() {
    let mut guard = guard(1);
    guard.timeout_seconds = 0;
    assert!(guard.acquire("acme", Some(1)).await.is_some());
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    assert_eq!(guard.count("acme").await, 0);
    assert!(guard.acquire("acme", Some(1)).await.is_some());
}

/// A backend that reports the Redis reply shape: lists, not bare scalars.
struct ScriptingBackend {
    inner: MemoryBackend,
    calls: Mutex<Vec<Vec<String>>>,
}

#[async_trait::async_trait]
impl StorageBackend for ScriptingBackend {
    async fn get(&self, key: &str) -> Option<String> {
        self.inner.get(key).await
    }

    async fn set(&self, key: &str, value: &str, ttl_seconds: Option<i64>) {
        self.inner.set(key, value, ttl_seconds).await
    }

    async fn incr_float(&self, key: &str, amount: f64, ttl_seconds: Option<i64>) -> f64 {
        self.inner.incr_float(key, amount, ttl_seconds).await
    }

    async fn incr_capped(
        &self,
        key: &str,
        amount: f64,
        limit: f64,
        ttl_seconds: Option<i64>,
    ) -> (bool, f64) {
        self.inner
            .incr_capped(key, amount, limit, ttl_seconds)
            .await
    }

    async fn token_bucket(
        &self,
        key: &str,
        capacity: i64,
        rate_per_second: f64,
        cost: i64,
    ) -> (bool, i64, i64) {
        self.inner
            .token_bucket(key, capacity, rate_per_second, cost)
            .await
    }

    async fn ping(&self) -> bool {
        true
    }

    async fn close(&self) {}

    fn supports_scripting(&self) -> bool {
        true
    }

    async fn eval_script(&self, script: &str, keys: &[String], args: &[String]) -> ScriptReply {
        self.calls
            .lock()
            .unwrap()
            .push(vec![script.to_string(), keys.join(","), args.join(",")]);
        if script.contains("ZCARD") && !script.contains("ZADD") {
            // Redis wraps a bare count in a one-element list.
            return ScriptReply::List(vec![ScriptReply::Int(3)]);
        }
        ScriptReply::List(vec![ScriptReply::Int(1), ScriptReply::Int(1)])
    }

    async fn zrem(&self, _key: &str, _member: &str) {}
}

#[tokio::test]
async fn concurrency_count_with_scripting_backend() {
    // Regression: the Redis path returns a list reply, not a bare scalar.
    let backend = Arc::new(ScriptingBackend {
        inner: MemoryBackend::new(),
        calls: Mutex::new(Vec::new()),
    });
    let guard = ConcurrencyGuard::new(backend.clone(), 5);

    assert_eq!(guard.count("acme").await, 3);
    assert!(guard.acquire("acme", Some(5)).await.is_some());
    assert!(!backend.calls.lock().unwrap().is_empty());
}
