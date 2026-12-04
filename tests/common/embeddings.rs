//! Mock OpenAI-compatible `/v1/embeddings` upstream for cache tests.
//!
//! Like the chat mock it is a real hyper server on an ephemeral port, so the
//! provider's timeout, status handling and JSON decoding are genuinely
//! exercised rather than stubbed.
#![allow(dead_code)]

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;

/// One recorded embedding call.
#[derive(Debug, Clone, Default)]
pub struct RecordedEmbedding {
    pub authorization: Option<String>,
    pub model: Option<String>,
    pub input: Option<String>,
    pub dimensions: Option<usize>,
}

#[derive(Debug, Clone, Default)]
struct Control {
    /// `1` = fail with 500, `2` = hang past any reasonable timeout.
    mode: u8,
    dimensions: usize,
}

#[derive(Clone)]
struct MockState {
    control: Arc<Mutex<Control>>,
    recorded: Arc<Mutex<Vec<RecordedEmbedding>>>,
}

pub struct MockEmbeddings {
    pub base_url: String,
    control: Arc<Mutex<Control>>,
    recorded: Arc<Mutex<Vec<RecordedEmbedding>>>,
    shutdown: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
}

impl MockEmbeddings {
    pub async fn start() -> Self {
        Self::start_with_dimensions(4).await
    }

    /// Start a mock that returns `dimensions`-long vectors.
    pub async fn start_with_dimensions(dimensions: usize) -> Self {
        let control = Arc::new(Mutex::new(Control {
            mode: 0,
            dimensions,
        }));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            control: Arc::clone(&control),
            recorded: Arc::clone(&recorded),
        };
        let router = Router::new()
            .route("/v1/embeddings", post(handle))
            .with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock embeddings");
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
            recorded,
            shutdown: Arc::new(Mutex::new(Some(tx))),
        }
    }

    pub fn fail_with_500(&self) {
        self.control.lock().unwrap().mode = 1;
    }

    pub fn hang(&self) {
        self.control.lock().unwrap().mode = 2;
    }

    pub fn calls(&self) -> usize {
        self.recorded.lock().unwrap().len()
    }

    pub fn first(&self) -> RecordedEmbedding {
        self.recorded
            .lock()
            .unwrap()
            .first()
            .cloned()
            .expect("embedding endpoint received a request")
    }
}

impl Drop for MockEmbeddings {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

/// Deterministic vector for a text: word-presence features plus a topic bit,
/// so paraphrases that share a topic (but no words) are close.
fn vector_for(text: &str, dimensions: usize) -> Vec<f64> {
    let lowered = text.to_lowercase();
    let mut vector = vec![0.0f64; dimensions.max(2)];
    if lowered.contains("revenue") || lowered.contains("earnings") || lowered.contains("sales") {
        vector[0] = 1.0;
    }
    if lowered.contains("poem") || lowered.contains("volcano") {
        vector[1] = -1.0;
    }
    let third = 2 % vector.len();
    vector[third] = 0.5;
    vector
}

async fn handle(
    State(state): State<MockState>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    let control = state.control.lock().unwrap().clone();
    state.recorded.lock().unwrap().push(RecordedEmbedding {
        authorization: headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string),
        model: body
            .get("model")
            .and_then(|value| value.as_str())
            .map(str::to_string),
        input: body
            .get("input")
            .and_then(|value| value.as_str())
            .map(str::to_string),
        dimensions: body
            .get("dimensions")
            .and_then(|value| value.as_u64())
            .map(|value| value as usize),
    });

    match control.mode {
        1 => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "embedding backend down"}})),
            )
                .into_response()
        }
        2 => tokio::time::sleep(Duration::from_secs(30)).await,
        _ => {}
    }

    let text = body
        .get("input")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    let dimensions = body
        .get("dimensions")
        .and_then(|value| value.as_u64())
        .map(|value| value as usize)
        .unwrap_or(control.dimensions);
    let vector = vector_for(text, dimensions);
    Json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": vector}],
        "model": body.get("model").cloned().unwrap_or(Value::Null),
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }))
    .into_response()
}
