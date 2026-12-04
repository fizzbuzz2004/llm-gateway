//! Authentication, tenancy isolation and rate-limiting tests.
//!
//! Covers key handling, tenant isolation, rate limits and budgets.
mod common;

use common::{auth_headers, chat_payload, headers, TestApp};
use serde_json::json;

#[tokio::test]
async fn missing_key_is_rejected() {
    let app = TestApp::start().await;
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            Default::default(),
        )
        .await;
    assert_eq!(response.status(), 401);
    let body = response.json();
    assert_eq!(body["error"]["code"], "unauthenticated");
    assert!(body["error"]["request_id"].as_str().is_some());
}

#[tokio::test]
async fn invalid_key_is_rejected() {
    let app = TestApp::start().await;
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers("wrong-key"),
        )
        .await;
    assert_eq!(response.status(), 401);
}

#[tokio::test]
async fn bearer_token_accepted() {
    let app = TestApp::start().await;
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            headers(&[("Authorization", &format!("Bearer {}", common::ACME))]),
        )
        .await;
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.json()["choices"][0]["message"]["content"],
        "Hello from OpenAI"
    );
}

#[tokio::test]
async fn query_string_key_is_not_accepted() {
    let app = TestApp::start().await;
    let path = format!("/v1/chat/completions?api_key={}", common::ACME);
    let response = app
        .client
        .post_json(&path, &json!(chat_payload()), Default::default())
        .await;
    assert_eq!(response.status(), 401);
}

#[tokio::test]
async fn model_policy_is_enforced_per_tenant() {
    let app = TestApp::start().await;
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(common::GLOBEX),
        )
        .await;
    assert_eq!(response.status(), 403);
    assert_eq!(response.error_code(), "model_not_allowed");
}

#[tokio::test]
async fn tenant_isolation_of_usage() {
    let app = TestApp::start().await;
    app.client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(common::ACME),
        )
        .await;
    let acme = app
        .client
        .get_with("/v1/usage", auth_headers(common::ACME))
        .await;
    let globex = app
        .client
        .get_with("/v1/usage", auth_headers(common::GLOBEX))
        .await;
    assert_eq!(acme.json()["tenant_id"], "acme");
    assert!(acme.json()["tokens"].as_i64().unwrap() > 0);
    assert_eq!(globex.json()["tenant_id"], "globex");
    assert_eq!(globex.json()["tokens"], 0);
}

#[tokio::test]
async fn rate_limit_returns_429_with_retry_after() {
    let app = TestApp::start().await;
    app.harness.update_tenant("acme", |tenant| {
        tenant.rate_per_second = Some(0.001);
        tenant.burst = Some(1);
    });
    let first = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(common::ACME),
        )
        .await;
    let second = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(common::ACME),
        )
        .await;
    assert_eq!(first.status(), 200);
    assert_eq!(second.status(), 429);
    assert_eq!(second.error_code(), "rate_limited");
    let retry: i64 = second
        .header("Retry-After")
        .parse()
        .expect("numeric Retry-After");
    assert!(retry >= 1);
}

#[tokio::test]
async fn budget_exhaustion_returns_402() {
    let app = TestApp::start().await;
    let payload = common::chat_with(json!({"model": "gpt-4o-mini"}));
    let response = app
        .client
        .post_json(
            "/v1/chat/completions",
            &json!(payload),
            auth_headers(common::TINY),
        )
        .await;
    assert_eq!(response.status(), 402);
    assert_eq!(response.error_code(), "budget_exceeded");
    // No upstream call should have been made.
    assert_eq!(app.upstream.request_count(), 0);
}

#[tokio::test]
async fn models_listing_is_filtered() {
    let app = TestApp::start().await;
    let response = app
        .client
        .get_with("/v1/models", auth_headers(common::GLOBEX))
        .await;
    assert_eq!(response.status(), 200);
    let ids: Vec<String> = response.json()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap().to_string())
        .collect();
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|model| model.starts_with("claude")));
}

#[tokio::test]
async fn health_endpoints() {
    let app = TestApp::start().await;
    assert_eq!(app.client.get("/healthz").await.json()["status"], "ok");
    assert_eq!(app.client.get("/readyz").await.json()["ready"], true);
}
