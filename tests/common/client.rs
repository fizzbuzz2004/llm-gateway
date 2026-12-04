//! A tiny in-process HTTP client over the axum router.
//!
//! Uses `tower::ServiceExt::oneshot`, so requests travel the real middleware and
//! extractor stack without a socket. Streaming responses are read to completion
//! and split into lines, mirroring `httpx`'s `aiter_lines`.
#![allow(dead_code)]

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{Map, Value};
use tower::ServiceExt;

use crate::common::upstream;
pub use crate::common::upstream::MockUpstream;

/// A response with the bits assertions need.
#[derive(Debug, Clone)]
pub struct Resp {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Resp {
    pub fn status(&self) -> u16 {
        self.status.as_u16()
    }

    pub fn header(&self, name: &str) -> String {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|error| {
            panic!("response is not JSON ({error}): {}", self.text());
        })
    }

    /// Error code from the `{"error": {"code": ...}}` envelope.
    pub fn error_code(&self) -> String {
        self.json()["error"]["code"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    pub fn error(&self) -> Value {
        self.json()["error"].clone()
    }

    /// Non-empty lines of an SSE body (like `httpx`'s `aiter_lines`).
    pub fn sse_lines(&self) -> Vec<String> {
        self.text()
            .lines()
            .map(str::trim_end)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    }
}

/// Caller for one router instance.
#[derive(Clone)]
pub struct Client {
    router: Router,
}

impl Client {
    pub fn new(router: Router) -> Self {
        Self { router }
    }

    pub async fn get(&self, path: &str) -> Resp {
        self.send(self.request("GET", path, HeaderMap::new(), None))
            .await
    }

    pub async fn get_with(&self, path: &str, headers: HeaderMap) -> Resp {
        self.send(self.request("GET", path, headers, None)).await
    }

    pub async fn post_json(&self, path: &str, body: &Value, headers: HeaderMap) -> Resp {
        let bytes = serde_json::to_vec(body).expect("serialise body");
        let mut map = headers;
        map.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        self.send(self.request("POST", path, map, Some(bytes)))
            .await
    }

    pub async fn post_raw(&self, path: &str, body: &[u8], headers: HeaderMap) -> Resp {
        self.send(self.request("POST", path, headers, Some(body.to_vec())))
            .await
    }

    /// Build (but do not send) a JSON POST, for tests that poll the body.
    pub fn request_builder(&self, path: &str, body: &Value, headers: HeaderMap) -> Request<Body> {
        let bytes = serde_json::to_vec(body).expect("serialise body");
        let mut map = headers;
        map.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        self.request("POST", path, map, Some(bytes))
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        headers: HeaderMap,
        body: Option<Vec<u8>>,
    ) -> Request<Body> {
        let mut builder = Request::builder().method(method).uri(path);
        for (name, value) in &headers {
            builder = builder.header(name, value);
        }
        builder
            .body(body.map(Body::from).unwrap_or_else(Body::empty))
            .expect("build request")
    }

    async fn send(&self, request: Request<Body>) -> Resp {
        let response = self
            .router
            .clone()
            .oneshot(request)
            .await
            .expect("router handled request");
        let status = response.status();
        let headers = response.headers().clone();
        let body = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes()
            .to_vec();
        Resp {
            status,
            headers,
            body,
        }
    }
}

/// `X-Gateway-API-Key: <key>` headers.
pub fn auth_headers(key: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-gateway-api-key",
        HeaderValue::from_str(key).expect("valid key header"),
    );
    headers
}

/// One-off headers from pairs.
pub fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in pairs {
        map.insert(
            header::HeaderName::from_bytes(name.as_bytes()).expect("valid header name"),
            HeaderValue::from_str(value).expect("valid header value"),
        );
    }
    map
}

/// Merge two header maps (right wins).
pub fn merge(base: &HeaderMap, extra: HeaderMap) -> HeaderMap {
    let mut map = base.clone();
    for (name, value) in extra {
        if let Some(name) = name {
            map.insert(name, value);
        }
    }
    map
}

/// Standard chat payload.
pub fn chat_payload() -> Map<String, Value> {
    upstream::chat_payload()
}

/// Chat payload with top-level overrides applied.
pub fn chat_with(overrides: Value) -> Map<String, Value> {
    let mut payload = chat_payload();
    if let Value::Object(map) = overrides {
        for (key, value) in map {
            payload.insert(key, value);
        }
    }
    payload
}

/// Chat payload with a single user message.
pub fn chat_with_user(content: &str) -> Map<String, Value> {
    chat_with(serde_json::json!({
        "messages": [{"role": "user", "content": content}]
    }))
}
