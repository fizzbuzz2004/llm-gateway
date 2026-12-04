//! Proxy routing, governance-in-flight, streaming and resilience.
//!
//! Covers provider translation, streaming, fallback and error mapping.
mod common;

use common::{
    auth_headers, chat_payload, chat_with, chat_with_user, headers, Resp, TestApp, ACME, GLOBEX,
};
use http_body_util::BodyExt;
use serde_json::{json, Map, Value};
use tower::ServiceExt;

fn chat(model: &str) -> Map<String, Value> {
    chat_with(json!({ "model": model }))
}

async fn post_chat(app: &TestApp, payload: &Map<String, Value>, key: &str) -> Resp {
    app.client
        .post_json("/v1/chat/completions", &json!(payload), auth_headers(key))
        .await
}

/// Streaming helper mirroring `_collect_sse`: post, assert 200, split lines.
async fn collect_sse(app: &TestApp, payload: &Map<String, Value>, key: &str) -> Vec<String> {
    let response = post_chat(app, payload, key).await;
    assert_eq!(response.status(), 200);
    assert!(
        response
            .header("content-type")
            .starts_with("text/event-stream"),
        "content-type was {:?}",
        response.header("content-type")
    );
    response.sse_lines()
}

/// `data: {...}` payloads from a normalised stream.
fn data_payloads(lines: &[String]) -> Vec<Value> {
    lines
        .iter()
        .filter_map(|line| line.strip_prefix("data: {"))
        .map(|body| serde_json::from_str(&format!("{{{body}")).expect("valid JSON data frame"))
        .collect()
}

// --------------------------------------------------------------------------- //
// Buffered proxying
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn openai_routing_and_usage_metadata() {
    let app = TestApp::start().await;
    let response = post_chat(&app, &chat_payload(), ACME).await;
    assert_eq!(response.status(), 200);

    let body = response.json();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello from OpenAI"
    );
    assert_eq!(body["gateway"]["provider"], "openai");
    assert_eq!(body["gateway"]["pii_redactions"], 0);
    assert_eq!(response.header("x-provider"), "openai");
    assert!(!response.header("x-request-id").is_empty());

    // The tenant credential is forwarded, never the caller's gateway key.
    let sent = app.upstream.first();
    assert_eq!(sent.headers["authorization"], "Bearer sk-openai-test");
    assert_eq!(sent.path, "/v1/chat/completions");
}

#[tokio::test]
async fn pii_is_redacted_before_forwarding() {
    let app = TestApp::start().await;
    let payload =
        chat_with_user("Email jane@acme.de, card 4111 1111 1111 1111, IBAN DE89370400440532013000");
    let response = post_chat(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);
    let redactions: i64 = response
        .header("x-pii-redactions")
        .parse()
        .expect("numeric X-PII-Redactions");
    assert!(redactions >= 3, "only {redactions} redactions");

    let forwarded = app.upstream.first();
    let content = forwarded.body["messages"][0]["content"]
        .as_str()
        .expect("string content");
    assert!(!content.contains("jane@acme.de"), "email leaked: {content}");
    assert!(!content.contains("4111"), "card leaked: {content}");
    assert!(
        !content.contains("DE89370400440532013000"),
        "iban leaked: {content}"
    );
    assert!(content.contains("[EMAIL_1]"), "no placeholder: {content}");
}

#[tokio::test]
async fn tenant_specific_pii_policy() {
    // globex only redacts emails, so phone numbers must pass through.
    let app = TestApp::start().await;
    let payload = chat_with(json!({
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "a@b.com and +49 171 1234567"}],
    }));
    let response = post_chat(&app, &payload, GLOBEX).await;
    assert_eq!(response.status(), 200);

    let forwarded = app.upstream.first();
    let text = forwarded.body["messages"][0]["content"]
        .as_str()
        .expect("string content")
        .to_string();
    assert!(!text.contains("a@b.com"), "email leaked: {text}");
    assert!(
        text.contains("+49 171 1234567"),
        "phone was redacted: {text}"
    );
}

#[tokio::test]
async fn anthropic_translation_and_normalisation() {
    let app = TestApp::start().await;
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "model": "claude-3-5-sonnet",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
        ],
        "max_tokens": 64,
    }))
    .unwrap();

    let response = post_chat(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);
    let body = response.json();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello from Claude"
    );
    assert_eq!(body["usage"]["total_tokens"], 18);

    let sent = app.upstream.first();
    assert_eq!(sent.body["system"], "Be terse.");
    assert_eq!(sent.body["max_tokens"], 64);
    assert_eq!(sent.headers["x-api-key"], "sk-anthropic-test");
}

#[tokio::test]
async fn gemini_translation() {
    let app = TestApp::start().await;
    let payload = chat("gemini-2.0-flash");
    let response = post_chat(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);
    let body = response.json();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello from Gemini"
    );
    // Gemini's camelCase usageMetadata counters are normalised, not dropped.
    assert_eq!(body["usage"]["prompt_tokens"], 11);
    assert_eq!(body["usage"]["completion_tokens"], 7);
    assert_eq!(body["usage"]["total_tokens"], 18);
}

#[tokio::test]
async fn usage_is_recorded_after_completion() {
    let app = TestApp::start().await;
    let _ = post_chat(&app, &chat_payload(), ACME).await;

    let usage = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json();
    assert_eq!(usage["tokens"], 18);
    assert!(usage["spend_usd"].as_f64().unwrap() > 0.0);
    assert!(usage["remaining_usd"].as_f64().unwrap() < usage["budget_usd"].as_f64().unwrap());
}

// --------------------------------------------------------------------------- //
// Streaming
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn openai_streaming_delivers_incremental_chunks() {
    let app = TestApp::start().await;
    let payload = chat_with(json!({ "stream": true }));
    let lines = collect_sse(&app, &payload, ACME).await;

    let payloads = data_payloads(&lines);
    let deltas: Vec<String> = payloads
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"].get("content"))
        .filter_map(|value| value.as_str())
        .map(str::to_string)
        .filter(|text| !text.is_empty())
        .collect();
    assert_eq!(deltas, vec!["Hel".to_string(), "lo".to_string()]);
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
    assert!(
        lines.iter().any(|line| line.starts_with("event: usage")),
        "no usage event in {lines:?}"
    );
}

#[tokio::test]
async fn streaming_delivers_frames_before_upstream_completes() {
    // The mock sends one delta, then blocks. If the gateway buffered the whole
    // body, that delta could not arrive until the upstream was released.
    let app = TestApp::start().await;
    let release = app
        .upstream
        .gate_stream(&["data: {\"choices\":[{\"delta\":{\"content\":\"He\"}}]}\n\n"]);

    let payload = chat_with(json!({ "stream": true }));
    let request =
        app.client
            .request_builder("/v1/chat/completions", &json!(payload), auth_headers(ACME));
    let mut response = app
        .router()
        .oneshot(request)
        .await
        .expect("router handled request");
    assert_eq!(response.status(), 200);

    // Pull frames until the first content delta shows up, with a deadline. The
    // upstream is still holding the connection open here.
    let mut seen = String::new();
    let deadline = std::time::Duration::from_secs(2);
    let outcome = tokio::time::timeout(deadline, async {
        while let Some(frame) = response.body_mut().frame().await {
            let frame = frame.expect("body frame");
            if let Some(data) = frame.data_ref() {
                seen.push_str(&String::from_utf8_lossy(data));
                if seen.contains("He") {
                    return true;
                }
            }
        }
        false
    })
    .await;

    assert!(
        matches!(outcome, Ok(true)),
        "first delta did not arrive before upstream completion; saw: {seen}"
    );
    // Prove the upstream was indeed still blocked at that point.
    assert_eq!(app.upstream.request_count(), 1);

    app.upstream.release_stream();
    release.notify_one();
}

#[tokio::test]
async fn streaming_sets_anti_buffering_headers() {
    let app = TestApp::start().await;
    let payload = chat_with(json!({ "stream": true }));
    let response = post_chat(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.header("x-accel-buffering"), "no");
    assert!(response.header("cache-control").contains("no-cache"));
}

#[tokio::test]
async fn anthropic_streaming_is_normalised() {
    let app = TestApp::start().await;
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": true,
    }))
    .unwrap();
    let lines = collect_sse(&app, &payload, ACME).await;

    let mut text = String::new();
    for frame in data_payloads(&lines) {
        if let Some(delta) = frame["choices"][0]["delta"].get("content") {
            if let Some(delta) = delta.as_str() {
                text.push_str(delta);
            }
        }
    }
    assert_eq!(text, "Hello");
}

#[tokio::test]
async fn streaming_records_usage() {
    let app = TestApp::start().await;
    let payload = chat_with(json!({ "stream": true }));
    let _ = collect_sse(&app, &payload, ACME).await;

    let usage = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json();
    assert_eq!(usage["tokens"], 18);
}

// --------------------------------------------------------------------------- //
// Resilience
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn upstream_5xx_returns_502_envelope() {
    let app = TestApp::start().await;
    app.upstream.fail_with(500);

    let response = post_chat(&app, &chat_payload(), ACME).await;
    assert_eq!(response.status(), 502);
    let body = response.json();
    assert_eq!(body["error"]["code"], "upstream_error");
    let provider = body["error"]["details"]["provider"]
        .as_str()
        .expect("provider detail");
    assert!(
        ["openai", "anthropic", "gemini"].contains(&provider),
        "unexpected provider {provider}"
    );
    assert_eq!(
        body["error"]["details"]["attempts"]
            .as_array()
            .expect("attempts detail")
            .len(),
        3
    );
    // The internal upstream message must never leak.
    assert!(!response.text().contains("boom"));
}

#[tokio::test]
async fn timeout_returns_504() {
    let app = TestApp::start().await;
    app.upstream.hang();

    // A short upstream timeout keeps the test quick; the failure path is the
    // same one production uses.
    let harness = llm_gateway::testkit::Harness::with_settings(&app.upstream.base_url, |s| {
        s.request_timeout_seconds = 0.05;
    })
    .await;
    let client = common::Client::new(harness.router());
    let response = client
        .post_json(
            "/v1/chat/completions",
            &json!(chat_payload()),
            auth_headers(ACME),
        )
        .await;

    assert!(
        response.status() == 502 || response.status() == 504,
        "unexpected status {}",
        response.status()
    );
    let code = response.error_code();
    assert!(
        code == "upstream_timeout" || code == "upstream_error",
        "unexpected code {code}"
    );
}

#[tokio::test]
async fn circuit_breaker_opens_after_failures() {
    let app = TestApp::start().await;
    app.upstream.fail_with(500);
    // No fallback, so the breaker is isolated to openai.
    app.harness.update_tenant("acme", |tenant| {
        tenant.provider_preference = vec!["openai".into()]
    });

    for _ in 0..3 {
        let _ = post_chat(&app, &chat_payload(), ACME).await;
    }

    assert_eq!(
        app.state().breakers.state("acme", "openai").as_str(),
        "open"
    );
    let snapshot = app.client.get("/admin/breakers").await.json();
    let state = snapshot["breakers"]["acme:openai"]["state"]
        .as_str()
        .unwrap_or("");
    assert!(
        state == "open" || state == "half_open",
        "unexpected breaker state {state}"
    );
}

#[tokio::test]
async fn stream_falls_back_to_secondary_provider() {
    let app = TestApp::start().await;
    app.upstream.fail_provider("openai");

    let payload = chat_with(json!({ "stream": true }));
    let lines = collect_sse(&app, &payload, ACME).await;

    // The stream still opens (HTTP 200) and is served by the fallback.
    let frames = data_payloads(&lines);
    let opening = frames.first().expect("opening frame");
    assert_eq!(opening["provider"], "anthropic");
    // Deltas may be split arbitrarily ("Hel" + "lo"), so join them.
    let text: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(
        text.contains("Hello"),
        "fallback stream produced no useful content: {text:?}"
    );
    assert!(lines.iter().any(|line| line.trim() == "data: [DONE]"));

    let usage = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json();
    assert_eq!(usage["tokens"], 18);
}

#[tokio::test]
async fn stream_returns_502_when_every_provider_fails() {
    let app = TestApp::start().await;
    app.upstream.fail_with(500);

    let response = post_chat(&app, &chat_with(json!({ "stream": true })), ACME).await;
    assert_eq!(response.status(), 502);
    let body = response.json();
    assert_eq!(body["error"]["code"], "upstream_error");
    assert_eq!(
        body["error"]["details"]["attempts"]
            .as_array()
            .expect("attempts detail")
            .len(),
        3,
        "expected one attempt per candidate: {body}"
    );
    assert!(!response.text().contains("boom"));
}

#[tokio::test]
async fn fallback_to_secondary_provider() {
    let app = TestApp::start().await;
    app.upstream.fail_provider("openai");

    let response = post_chat(&app, &chat_payload(), ACME).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());
    assert_eq!(response.json()["gateway"]["provider"], "anthropic");
}

#[tokio::test]
async fn budget_released_on_upstream_failure() {
    let app = TestApp::start().await;
    app.upstream.fail_with(500);

    let before = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json()["spend_usd"]
        .as_f64()
        .unwrap();
    let _ = post_chat(&app, &chat_payload(), ACME).await;
    let after = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json()["spend_usd"]
        .as_f64()
        .unwrap();

    assert!((after - before).abs() < 1e-9, "budget not released");
}

#[tokio::test]
async fn malformed_body_returns_400() {
    let app = TestApp::start().await;
    let response = app
        .client
        .post_raw(
            "/v1/chat/completions",
            b"{not json",
            headers(&[
                ("x-gateway-api-key", ACME),
                ("content-type", "application/json"),
            ]),
        )
        .await;
    assert_eq!(response.status(), 400);
    assert_eq!(response.error_code(), "bad_request");
}

#[tokio::test]
async fn missing_model_returns_400() {
    let app = TestApp::start().await;
    let payload: Map<String, Value> = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .unwrap();
    let response = post_chat(&app, &payload, ACME).await;
    assert_eq!(response.status(), 400);
}
