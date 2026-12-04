//! SSE edge cases through the real proxy: fragmented frames, terminator
//! handling, mid-stream upstream failures, usage settlement and disconnects.
mod common;

use common::{auth_headers, chat_with, Resp, TestApp, ACME, GLOBEX};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// One OpenAI content delta, plus a frame carrying the final usage.
fn openai_frame(text: &str) -> String {
    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n")
}

fn usage_frame(prompt: i64, completion: i64) -> String {
    let frame = json!({
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    });
    format!("data: {frame}\n\n")
}

/// Rendered Prometheus body from the admin metrics endpoint.
async fn metrics(app: &TestApp) -> String {
    app.client.get("/metrics").await.text()
}

/// Value of `name{labels...}` from a Prometheus body, or 0 when absent.
fn metric_value(body: &str, prefix: &str) -> f64 {
    body.lines()
        .find(|line| line.starts_with(prefix))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
}

fn data_payloads(lines: &[String]) -> Vec<Value> {
    lines
        .iter()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect()
}

async fn post_stream(app: &TestApp, payload: &serde_json::Map<String, Value>, key: &str) -> Resp {
    app.client
        .post_json("/v1/chat/completions", &json!(payload), auth_headers(key))
        .await
}

/// Drive the response body frame by frame, stopping after `limit` frames so a
/// test can drop the body mid-stream.
async fn read_frames(
    response: axum::response::Response,
    limit: usize,
) -> (String, axum::response::Response) {
    let mut response = response;
    let mut seen = String::new();
    let mut count = 0;
    while count < limit {
        let Some(frame) = response.body_mut().frame().await else {
            break;
        };
        let Ok(frame) = frame else {
            break;
        };
        if let Some(data) = frame.data_ref() {
            seen.push_str(&String::from_utf8_lossy(data));
        }
        count += 1;
    }
    (seen, response)
}

// --------------------------------------------------------------------------- //
// Fragmentation
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn frames_split_across_tcp_chunks_are_reassembled() {
    let app = TestApp::start().await;
    let full = openai_frame("Hello") + &usage_frame(3, 2) + "data: [DONE]\n\n";
    // Split after every 7th byte: inside `data:`, inside JSON keys and string
    // values, and inside the `[DONE]` marker. Every boundary a socket can make.
    let chunks: Vec<&[u8]> = full.as_bytes().chunks(7).collect();
    assert!(chunks.len() > 5, "test should really fragment");
    app.upstream.script_bytes(&chunks);

    let payload = chat_with(json!({ "stream": true }));
    let response = post_stream(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200, "body: {}", response.text());

    let lines = response.sse_lines();
    let payloads = data_payloads(&lines);
    let text: String = payloads
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        text, "Hello",
        "split frames were not reassembled: {lines:?}"
    );
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
}

#[tokio::test]
async fn multibyte_utf8_split_between_bytes_is_decoded() {
    let app = TestApp::start().await;
    let frame = openai_frame("héllo ✓") + "data: [DONE]\n\n";
    let bytes = frame.as_bytes();
    // Find the byte offsets inside the two-byte `é` and the three-byte `✓`,
    // then cut there: a chunk boundary in the middle of a code point.
    let e_acute = frame.find('é').expect("é");
    let check = frame.find('✓').expect("✓");
    let cuts = [e_acute + 1, check + 1, check + 2];
    let mut chunks: Vec<&[u8]> = Vec::new();
    let mut previous = 0;
    for point in cuts {
        chunks.push(&bytes[previous..point]);
        previous = point;
    }
    chunks.push(&bytes[previous..]);
    app.upstream.script_bytes(&chunks);

    let payload = chat_with(json!({ "stream": true }));
    let response = post_stream(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);

    let mut text = String::new();
    for line in response.sse_lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(frame) = serde_json::from_str::<Value>(data) {
                if let Some(delta) = frame["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(delta);
                }
            }
        }
    }
    // The parser must never emit replacement characters for a split UTF-8
    // sequence; it waits for the rest of the code point.
    assert_eq!(text, "héllo ✓", "UTF-8 split was mangled");
    assert!(!text.contains('\u{FFFD}'));
}

// --------------------------------------------------------------------------- //
// Termination
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn openai_done_terminates_exactly_once() {
    let app = TestApp::start().await;
    // A well-formed stream, then junk after `[DONE]`: nothing may follow it.
    app.upstream
        .script_stream(&[&(openai_frame("Hi") + "data: [DONE]\n\n")]);

    let payload = chat_with(json!({ "stream": true }));
    let lines = post_stream(&app, &payload, ACME).await.sse_lines();
    let done: Vec<&String> = lines
        .iter()
        .filter(|line| line.as_str() == "data: [DONE]")
        .collect();
    assert_eq!(done.len(), 1, "expected one terminator: {lines:?}");
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
    assert!(
        lines.iter().any(|line| line.starts_with("event: usage")),
        "usage frame must precede [DONE]: {lines:?}"
    );
}

#[tokio::test]
async fn anthropic_message_stop_terminates_the_stream() {
    let app = TestApp::start().await;
    let body = "\
event: message_start
data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-3-5-sonnet\",\"usage\":{\"input_tokens\":4}}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Done\"}}

event: message_stop
data: {\"type\":\"message_stop\"}

";
    app.upstream.set_stream_body(body);

    let payload = chat_with(json!({
        "model": "claude-3-5-sonnet",
        "stream": true
    }));
    let response = post_stream(&app, &payload, GLOBEX).await;
    assert_eq!(response.status(), 200);
    let lines = response.sse_lines();
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
    let terminal = data_payloads(&lines)
        .into_iter()
        .find(|frame| frame["choices"][0]["finish_reason"].is_string())
        .expect("terminal frame");
    assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn anthropic_stream_without_terminator_still_completes() {
    let app = TestApp::start().await;
    // The body ends after a delta with no `message_stop`: the parser must
    // flush the trailing event and synthesise a terminal frame.
    app.upstream.script_stream(&[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-3-5-sonnet\",\"usage\":{\"input_tokens\":2}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"tail\"}}\n\n",
    ]);

    let payload = chat_with(json!({ "model": "claude-3-5-sonnet", "stream": true }));
    let response = post_stream(&app, &payload, GLOBEX).await;
    assert_eq!(response.status(), 200);
    let lines = response.sse_lines();
    let mut text = String::new();
    for frame in data_payloads(&lines) {
        if let Some(delta) = frame["choices"][0]["delta"]["content"].as_str() {
            text.push_str(delta);
        }
    }
    assert_eq!(text, "tail");
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
}

// --------------------------------------------------------------------------- //
// Mid-stream upstream failures
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn mid_stream_upstream_drop_is_reported_as_upstream_error() {
    let app = TestApp::start().await;
    app.upstream
        .abort_stream(&[&openai_frame("partial"), "data: {\"cho"]);

    // Keep the chain intact (a 502 before headers is the other, correct
    // shape) but make the fallbacks refuse, so the failure under test is a
    // break *after* the response has started.
    app.upstream.fail_provider("anthropic");
    app.upstream.fail_provider("gemini");
    let payload = chat_with(json!({ "stream": true }));
    let response = post_stream(&app, &payload, ACME).await;
    assert!(app.upstream.aborted_streams() >= 1);
    // Two shapes are correct: the abort surfaced after headers (200 + error
    // frame) or before them (502 envelope). Neither may be a 499.
    let lines = response.sse_lines();
    if response.status() == 502 {
        let envelope = response.json();
        assert_eq!(envelope["error"]["code"], "upstream_error", "{envelope}");
        let metrics_body = metrics(&app).await;
        assert!(!metrics_body.contains("status=\"499\""));
        assert_eq!(app.state().ledger.spend_usd("acme", None).await, 0.0);
        return;
    }
    assert_eq!(response.status(), 200, "unexpected status");

    let error = data_payloads(&lines)
        .into_iter()
        .find(|frame| frame["error"].is_object())
        .unwrap_or_else(|| {
            panic!(
                "no error frame; aborts={} lines={lines:#?}",
                app.upstream.aborted_streams()
            )
        });
    assert_eq!(
        error["error"]["code"], "upstream_error",
        "a dropped upstream is not a client disconnect: {error}"
    );
    assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));

    // It must not be billed as a successful or disconnected request.
    let metrics_body = metrics(&app).await;
    assert!(
        metric_value(
            &metrics_body,
            "gateway_requests_total{tenant=\"acme\",model=\"gpt-4o\",provider=\"openai\",stream=\"true\",status=\"502\"}"
        ) >= 1.0,
        "expected at least one 502 sample: {metrics_body}"
    );
    assert!(
        !metrics_body.contains("status=\"499\""),
        "upstream failure was labelled a client disconnect"
    );
    assert_eq!(
        metric_value(
            &metrics_body,
            "gateway_errors_total{tenant=\"acme\",code=\"upstream_error\"}"
        ),
        1.0
    );
}

#[tokio::test]
async fn mid_stream_upstream_drop_releases_the_budget_reservation() {
    let app = TestApp::start().await;
    app.upstream.abort_stream(&[&openai_frame("spent")]);

    let payload = chat_with(json!({ "model": "openai/gpt-4o", "stream": true }));
    let _ = post_stream(&app, &payload, ACME).await.sse_lines();

    // A broken stream refunds its pre-flight reservation rather than charging
    // for a partial answer.
    let spent = app.state().ledger.spend_usd("acme", None).await;
    assert_eq!(spent, 0.0, "broken stream was billed: {spent}");
    let tokens = app.state().ledger.tokens_used("acme", None).await;
    assert_eq!(tokens, 0, "broken stream charged tokens: {tokens}");
}

#[tokio::test]
async fn mid_stream_provider_error_frame_is_not_a_disconnect() {
    let app = TestApp::start().await;
    // OpenAI reports a mid-stream failure as a JSON `error` frame.
    app.upstream.script_stream(&[
        &openai_frame("start"),
        "data: {\"error\":{\"message\":\"overloaded\",\"type\":\"server_error\"}}\n\n",
    ]);

    let payload = chat_with(json!({ "stream": true }));
    let response = post_stream(&app, &payload, ACME).await;
    assert_eq!(response.status(), 200);
    let lines = response.sse_lines();
    let error = data_payloads(&lines)
        .into_iter()
        .find(|frame| frame["error"].is_object())
        .expect("error frame");
    assert_eq!(error["error"]["code"], "upstream_error");
    let metrics_body = metrics(&app).await;
    assert!(!metrics_body.contains("status=\"499\""));
    assert_eq!(
        app.state().ledger.spend_usd("acme", None).await,
        0.0,
        "errored stream must not settle a charge"
    );
}

// --------------------------------------------------------------------------- //
// Usage and settlement
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn final_chunk_usage_drives_settlement_and_metrics() {
    let app = TestApp::start().await;
    app.upstream.script_stream(&[
        &openai_frame("a"),
        &openai_frame("b"),
        &usage_frame(11, 7),
        "data: [DONE]\n\n",
    ]);

    let payload = chat_with(json!({ "stream": true }));
    let body = post_stream(&app, &payload, ACME).await.text();
    assert!(
        body.contains("\"prompt_tokens\":11"),
        "usage missing: {body}"
    );
    assert!(body.contains("\"completion_tokens\":7"));

    let usage = app
        .client
        .get_with("/v1/usage", auth_headers(ACME))
        .await
        .json();
    assert_eq!(usage["tokens"], 18, "ledger did not settle: {usage}");

    let metrics_body = metrics(&app).await;
    assert_eq!(
        metric_value(
            &metrics_body,
            "gateway_tokens_total{tenant=\"acme\",model=\"gpt-4o\",provider=\"openai\",kind=\"prompt\"}"
        ),
        11.0,
        "prompt tokens not recorded: {metrics_body}"
    );
    assert_eq!(
        metric_value(
            &metrics_body,
            "gateway_tokens_total{tenant=\"acme\",model=\"gpt-4o\",provider=\"openai\",kind=\"completion\"}"
        ),
        7.0
    );
}

#[tokio::test]
async fn missing_stream_usage_falls_back_to_an_estimate() {
    let app = TestApp::start().await;
    // No usage field anywhere: the gateway estimates from the prompt and the
    // text it forwarded, so a stream never settles zero tokens.
    app.upstream
        .script_stream(&[&openai_frame("hello"), "data: [DONE]\n\n"]);

    let payload = chat_with(json!({ "stream": true }));
    let body = post_stream(&app, &payload, ACME).await.text();
    let terminal = body
        .split("data: ")
        .filter_map(|frame| serde_json::from_str::<Value>(frame.trim()).ok())
        .find(|frame| frame["usage"].is_object())
        .expect("usage frame");
    let prompt = terminal["usage"]["prompt_tokens"].as_i64().unwrap();
    let completion = terminal["usage"]["completion_tokens"].as_i64().unwrap();
    assert!(prompt > 0, "estimated prompt was zero: {terminal}");
    assert!(completion > 0, "estimated completion was zero: {terminal}");
}

// --------------------------------------------------------------------------- //
// Client disconnects
// --------------------------------------------------------------------------- //

#[tokio::test]
async fn client_disconnect_mid_stream_releases_everything() {
    let app = TestApp::start().await;
    app.upstream
        .hold_stream(&[&openai_frame("first"), &openai_frame("second")]);

    let payload = chat_with(json!({ "stream": true }));
    let request =
        app.client
            .request_builder("/v1/chat/completions", &json!(payload), auth_headers(ACME));
    let response = app
        .router()
        .oneshot(request)
        .await
        .expect("router handled request");
    assert_eq!(response.status(), 200);

    // Read one frame, then drop the body, exactly like a client hanging up.
    let (seen, response) = read_frames(response, 1).await;
    assert!(seen.contains("role"), "opening frame missing: {seen}");
    drop(response);

    // Slot released by `StreamBody`'s drop (via `SlotGuard`).
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        app.state().concurrency.count("acme").await,
        0,
        "concurrency slot leaked on disconnect"
    );

    let metrics_body = metrics(&app).await;
    assert_eq!(
        metric_value(&metrics_body, "gateway_active_streams{tenant=\"acme\"}"),
        0.0,
        "active stream gauge leaked: {metrics_body}"
    );
    assert_eq!(
        metric_value(
            &metrics_body,
            "gateway_errors_total{tenant=\"acme\",code=\"client_disconnect\"}"
        ),
        1.0,
        "disconnect not recorded: {metrics_body}"
    );
}

#[tokio::test]
async fn completed_stream_leaves_no_active_gauge_or_slot() {
    let app = TestApp::start().await;

    for _ in 0..3 {
        let payload = chat_with(json!({ "stream": true }));
        let lines = post_stream(&app, &payload, ACME).await.sse_lines();
        assert_eq!(lines.last().map(String::as_str), Some("data: [DONE]"));
    }

    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    let metrics_body = metrics(&app).await;
    assert_eq!(
        metric_value(&metrics_body, "gateway_active_streams{tenant=\"acme\"}"),
        0.0,
        "gauge drifted after normal completion: {metrics_body}"
    );
    assert_eq!(app.state().concurrency.count("acme").await, 0);
    assert!(
        !metrics_body.contains("code=\"client_disconnect\""),
        "a normal stream was counted as a disconnect"
    );
}
