//! Multi-replica state exposure: storage mode, degraded fallback and metrics.
mod common;

use common::TestApp;
use llm_gateway::storage::{build_backend, MemoryBackend};

#[tokio::test]
async fn health_and_readiness_report_the_memory_backend() {
    let app = TestApp::start().await;

    let health = app.client.get("/healthz").await.json();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["storage"], "ok");
    assert_eq!(
        health["storage_mode"], "memory",
        "unconfigured deployments must self-describe as process-local: {health}"
    );
    assert!(health["degraded"].is_null());

    let ready = app.client.get("/readyz").await.json();
    assert_eq!(ready["ready"], true);
    assert_eq!(ready["checks"]["storage_mode"], "memory");
    assert!(ready["degraded"].is_null());
}

#[tokio::test]
async fn metrics_expose_storage_mode_and_degraded_flag() {
    let app = TestApp::start().await;
    let body = app.client.get("/metrics").await.text();

    assert!(
        body.contains("# TYPE gateway_storage_shared gauge"),
        "missing storage gauge family: {body}"
    );
    assert!(body.contains("gateway_storage_shared 0"));
    assert!(body.contains("gateway_storage_degraded 0"));
}

#[tokio::test]
async fn unreachable_redis_is_reported_as_degraded() {
    // Port 1 is never listening, so this exercises the startup fallback path.
    let backend = build_backend(Some("redis://127.0.0.1:1"), "llmgw-test").await;
    assert_eq!(backend.kind(), "memory");
    let reason = backend
        .degraded_reason()
        .expect("a Redis fallback must explain itself");
    assert!(reason.contains("redis"), "unexpected reason: {reason}");
    assert!(backend.ping().await, "the fallback still serves requests");

    // A deliberately unconfigured backend is not degraded.
    let plain = MemoryBackend::new();
    assert!(plain.degraded_reason().is_none());
}

#[tokio::test]
async fn degraded_fallback_reaches_health_and_metrics() {
    let app = TestApp::start().await;
    let harness =
        llm_gateway::testkit::Harness::with_settings(&app.upstream.base_url, |settings| {
            // build_state will fail to connect and fall back to memory.
            settings.redis_url = Some("redis://127.0.0.1:1".into());
        })
        .await;
    let client = common::Client::new(harness.router());

    let health = client.get("/healthz").await.json();
    assert_eq!(health["status"], "ok", "a degraded replica still serves");
    assert_eq!(health["storage_mode"], "memory");
    assert!(
        health["degraded"]
            .as_str()
            .is_some_and(|reason| reason.contains("redis")),
        "degraded reason missing: {health}"
    );

    let ready = client.get("/readyz").await.json();
    assert_eq!(ready["ready"], true);

    let metrics = client.get("/metrics").await.text();
    assert!(metrics.contains("gateway_storage_shared 0"));
    assert!(metrics.contains("gateway_storage_degraded 1"));

    let summary = client.get("/admin/metrics/summary").await.json();
    assert_eq!(summary["storage_mode"], "memory");
    assert!(summary["degraded"].is_string());
}

#[tokio::test]
async fn summary_documents_shared_vs_local_state_in_redis_mode() {
    let app = TestApp::start().await;
    let summary = app.client.get("/admin/metrics/summary").await.json();
    let replicas = summary["replicas"].as_str().unwrap_or_default();
    assert!(
        replicas.contains("in-memory"),
        "memory mode must warn against scaling: {replicas}"
    );
}
