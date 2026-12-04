//! Programmable stand-in for OpenAI / Anthropic / Gemini.
//!
//! A real `hyper` server on an ephemeral port, so the actual `reqwest` adapter,
//! retry, breaker and SSE decoding paths are exercised end to end. The router
//! mounts all three provider shapes under one base URL: `/openai`,
//! `/anthropic`, `/gemini`.
#![allow(dead_code)]

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use serde_json::{json, Map, Value};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

/// One recorded upstream call.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub path: String,
    pub headers: HeaderMap,
    pub body: Value,
}

/// Operator-controlled behaviour for the mock.
#[derive(Debug, Clone, Default)]
pub struct Control {
    pub fail_with: Option<u16>,
    pub hang: bool,
    pub stream_body: Option<String>,
    pub fail_provider: Option<String>,
}

/// A scripted stream: chunks written one by one, so a test controls exactly
/// where TCP boundaries fall, then optionally an abrupt connection abort.
#[derive(Clone)]
pub struct GatedStream {
    /// Raw byte chunks, so a test can split a UTF-8 code point.
    pub frames: Vec<Vec<u8>>,
    /// Drop the connection after the last frame instead of ending cleanly.
    pub abort: bool,
    /// Keep the connection open after the last frame until released.
    pub hold: bool,
    pub release: Arc<tokio::sync::Notify>,
}

#[derive(Clone)]
struct MockState {
    control: Arc<Mutex<Control>>,
    requests: Arc<Mutex<Vec<Recorded>>>,
    usage: Arc<Mutex<Value>>,
    gated: Arc<Mutex<Option<GatedStream>>>,
    aborted: Arc<AtomicUsize>,
}

/// A live mock upstream; shut down when dropped.
pub struct MockUpstream {
    pub base_url: String,
    control: Arc<Mutex<Control>>,
    requests: Arc<Mutex<Vec<Recorded>>>,
    usage: Arc<Mutex<Value>>,
    gated: Arc<Mutex<Option<GatedStream>>>,
    aborted: Arc<AtomicUsize>,
    shutdown: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
}

impl MockUpstream {
    pub async fn start() -> Self {
        let control = Arc::new(Mutex::new(Control::default()));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let usage = Arc::new(Mutex::new(
            json!({"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
        ));
        let gated: Arc<Mutex<Option<GatedStream>>> = Arc::new(Mutex::new(None));
        let aborted = Arc::new(AtomicUsize::new(0));
        let state = MockState {
            control: Arc::clone(&control),
            requests: Arc::clone(&requests),
            usage: Arc::clone(&usage),
            gated: Arc::clone(&gated),
            aborted: Arc::clone(&aborted),
        };
        // All providers share one base URL, so the real adapter paths are
        // mounted directly: OpenAI /v1/chat/completions, Anthropic /v1/messages,
        // Gemini /v1beta/models/{model}:generateContent.
        let router = Router::new()
            .route("/v1/chat/completions", post(handle))
            .route("/v1/messages", post(handle))
            .route("/v1beta/models/{*rest}", post(handle))
            .with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock upstream");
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
            base_url: format!("http://{address}"),
            control,
            requests,
            usage,
            gated,
            aborted,
            shutdown: Arc::new(Mutex::new(Some(tx))),
        }
    }

    /// Stream `frames`, then block until [`release_stream`] is called.
    ///
    /// Lets a test prove the gateway forwards bytes before the upstream is
    /// finished, which a whole-body mock cannot show.
    pub fn gate_stream(&self, frames: &[&str]) -> Arc<tokio::sync::Notify> {
        self.scripted(frames, false, true)
    }

    /// Write `chunks` as separate body frames, then end the stream cleanly.
    ///
    /// Each entry is its own write, so a caller can split one SSE frame across
    /// entries and prove reassembly. Nothing is appended: include `data:
    /// [DONE]` (or a provider terminator) yourself when the test needs it.
    pub fn script_stream(&self, chunks: &[&str]) -> Arc<tokio::sync::Notify> {
        self.scripted(chunks, false, false)
    }

    /// Write `chunks`, keep the connection open, and let the test release it.
    pub fn hold_stream(&self, chunks: &[&str]) -> Arc<tokio::sync::Notify> {
        self.scripted(chunks, false, true)
    }

    /// Write `chunks`, then drop the connection with no terminator frame.
    pub fn abort_stream(&self, chunks: &[&str]) -> Arc<tokio::sync::Notify> {
        self.scripted(chunks, true, false)
    }

    fn scripted(&self, chunks: &[&str], abort: bool, hold: bool) -> Arc<tokio::sync::Notify> {
        let owned: Vec<Vec<u8>> = chunks
            .iter()
            .map(|chunk| chunk.as_bytes().to_vec())
            .collect();
        self.scripted_bytes(owned, abort, hold)
    }

    /// Write raw byte chunks, allowing a split inside a UTF-8 code point.
    pub fn script_bytes(&self, chunks: &[&[u8]]) -> Arc<tokio::sync::Notify> {
        let owned: Vec<Vec<u8>> = chunks.iter().map(|chunk| chunk.to_vec()).collect();
        self.scripted_bytes(owned, false, false)
    }

    fn scripted_bytes(
        &self,
        frames: Vec<Vec<u8>>,
        abort: bool,
        hold: bool,
    ) -> Arc<tokio::sync::Notify> {
        let release = Arc::new(tokio::sync::Notify::new());
        *self.gated.lock().unwrap() = Some(GatedStream {
            frames,
            abort,
            hold,
            release: Arc::clone(&release),
        });
        release
    }

    /// How many scripted streams were cut off mid-flight.
    pub fn aborted_streams(&self) -> usize {
        self.aborted.load(Ordering::SeqCst)
    }

    /// Let a gated stream finish its remaining frames.
    pub fn release_stream(&self) {
        if let Some(gated) = self.gated.lock().unwrap().as_ref() {
            gated.release.notify_waiters();
        }
    }

    pub fn fail_with(&self, status: u16) {
        self.control.lock().unwrap().fail_with = Some(status);
    }

    pub fn clear_failure(&self) {
        self.control.lock().unwrap().fail_with = None;
    }

    pub fn hang(&self) {
        self.control.lock().unwrap().hang = true;
    }

    pub fn fail_provider(&self, provider: &str) {
        self.control.lock().unwrap().fail_provider = Some(provider.to_string());
    }

    pub fn clear_failed_provider(&self) {
        self.control.lock().unwrap().fail_provider = None;
    }

    pub fn set_stream_body(&self, body: &str) {
        self.control.lock().unwrap().stream_body = Some(body.to_string());
    }

    pub fn set_usage(&self, value: Value) {
        *self.usage.lock().unwrap() = value;
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }

    pub fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    pub fn clear_requests(&self) {
        self.requests.lock().unwrap().clear();
    }

    pub fn first(&self) -> Recorded {
        self.requests
            .lock()
            .unwrap()
            .first()
            .cloned()
            .expect("upstream received a request")
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

fn sse_response(payload: String) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from(payload))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Write scripted chunks as separate body frames, then finish normally or drop
/// the connection mid-stream so `reqwest` sees a transport error.
fn scripted_stream(scripted: GatedStream, aborted: Arc<AtomicUsize>) -> Response {
    let frames = scripted.frames.clone();
    let abort = scripted.abort;
    let hold = scripted.hold;
    let release = Arc::clone(&scripted.release);
    if abort {
        aborted.fetch_add(1, Ordering::SeqCst);
    }
    let body = axum::body::Body::from_stream(futures_util::stream::unfold(0usize, move |index| {
        let frames = frames.clone();
        let release = Arc::clone(&release);
        async move {
            if index < frames.len() {
                return Some((
                    Ok::<_, std::io::Error>(bytes::Bytes::from(frames[index].clone())),
                    index + 1,
                ));
            }
            if index == frames.len() && hold {
                release.notified().await;
                return Some((Ok::<_, std::io::Error>(bytes::Bytes::new()), index + 1));
            }
            if abort {
                // The body errors without a terminator: hyper resets the
                // connection, like an upstream that crashes mid-response.
                return Some((
                    Err::<bytes::Bytes, _>(std::io::Error::new(
                        std::io::ErrorKind::ConnectionReset,
                        "upstream dropped the connection",
                    )),
                    index + 1,
                ));
            }
            None
        }
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn handle(State(state): State<MockState>, request: Request) -> Response {
    let path = request.uri().path().to_string();
    let headers = request.headers().clone();
    let bytes = match axum::body::to_bytes(request.into_body(), 16 * 1024 * 1024).await {
        Ok(bytes) => bytes,
        Err(_) => return StatusCode::BAD_REQUEST.into_response(),
    };
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    state.requests.lock().unwrap().push(Recorded {
        path: path.clone(),
        headers,
        body: body.clone(),
    });

    let control = state.control.lock().unwrap().clone();
    if control.hang {
        tokio::time::sleep(std::time::Duration::from_secs(120)).await;
    }
    if let Some(provider) = &control.fail_provider {
        // Map a provider name to the upstream path it serves.
        let matches = match provider.as_str() {
            "openai" => path.starts_with("/v1/chat"),
            "anthropic" => path.starts_with("/v1/messages"),
            "gemini" => path.starts_with("/v1beta"),
            other => path.contains(other),
        };
        if matches {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(json!({"error": {"message": "down"}})),
            )
                .into_response();
        }
    }
    if let Some(status) = control.fail_with {
        let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        return (status, axum::Json(json!({"error": {"message": "boom"}}))).into_response();
    }

    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt-4o")
        .to_string();
    let is_anthropic = path.starts_with("/v1/messages");
    let is_gemini = path.starts_with("/v1beta");

    if is_anthropic {
        if stream {
            if let Some(scripted) = state.gated.lock().unwrap().clone() {
                return scripted_stream(scripted, Arc::clone(&state.aborted));
            }
            return sse_response(control.stream_body.clone().unwrap_or_else(anthropic_stream));
        }
        return axum::Json(json!({
            "id": "msg_1",
            "model": model,
            "content": [{"type": "text", "text": "Hello from Claude"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 11, "output_tokens": 7},
        }))
        .into_response();
    }

    if is_gemini {
        if stream {
            if let Some(scripted) = state.gated.lock().unwrap().clone() {
                return scripted_stream(scripted, Arc::clone(&state.aborted));
            }
        }
        return axum::Json(json!({
            "candidates": [{
                "content": {"parts": [{"text": "Hello from Gemini"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": 11,
                "candidatesTokenCount": 7,
                "totalTokenCount": 18,
            },
            "modelVersion": model,
        }))
        .into_response();
    }

    // OpenAI-shaped
    if stream {
        if let Some(scripted) = state.gated.lock().unwrap().clone() {
            return scripted_stream(scripted, Arc::clone(&state.aborted));
        }
        let payload = match control.stream_body {
            Some(payload) => payload,
            None => {
                let usage = state.usage.lock().unwrap().clone();
                openai_stream(Some(usage))
            }
        };
        return sse_response(payload);
    }

    let usage = state.usage.lock().unwrap().clone();
    axum::Json(json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from OpenAI"},
            "finish_reason": "stop",
        }],
        "usage": usage,
    }))
    .into_response()
}

/// Three-frame OpenAI stream plus `[DONE]`, in the wire shape OpenAI sends.
pub fn openai_stream(usage: Option<Value>) -> String {
    let usage = usage.unwrap_or_else(
        || json!({"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
    );
    let frames = vec![
        json!({"choices": [{"delta": {"content": "Hel"}}]}),
        json!({"choices": [{"delta": {"content": "lo"}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}),
    ];
    let mut out = String::new();
    for frame in frames {
        out.push_str(&format!("data: {frame}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

/// Anthropic-shaped stream, in the wire shape Anthropic sends.
pub fn anthropic_stream() -> String {
    let frames: Vec<(&str, Value)> = vec![
        (
            "message_start",
            json!({"type": "message_start", "message": {"model": "claude-3-5-sonnet", "usage": {"input_tokens": 11}}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}}),
        ),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ];
    let mut out = String::new();
    for (name, payload) in frames {
        out.push_str(&format!("event: {name}\ndata: {payload}\n\n"));
    }
    out
}

/// Body of the OpenAI request the gateway forwarded.
pub fn forwarded_messages(record: &Recorded) -> Vec<Value> {
    record
        .body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}

/// First message's content as text (string or block array flattened).
pub fn first_content(record: &Recorded) -> String {
    forwarded_messages(record)
        .first()
        .and_then(|message| message.get("content"))
        .map(flatten)
        .unwrap_or_default()
}

fn flatten(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items.iter().map(flatten).collect(),
        Value::Object(map) => map
            .get("text")
            .map(flatten)
            .unwrap_or_else(|| map.values().map(flatten).collect()),
        _ => String::new(),
    }
}

/// Convenience: `{"model": .., "messages": [...]}` payload.
pub fn chat_payload() -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("model".into(), json!("gpt-4o"));
    payload.insert(
        "messages".into(),
        json!([{"role": "user", "content": "Say hello."}]),
    );
    payload
}
