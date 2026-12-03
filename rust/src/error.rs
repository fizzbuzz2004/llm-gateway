use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};

pub mod code {
    pub const UNAUTHENTICATED: &str = "unauthenticated";
    pub const FORBIDDEN: &str = "forbidden";
    pub const NOT_FOUND: &str = "not_found";
    pub const BAD_REQUEST: &str = "bad_request";
    pub const BUDGET_EXCEEDED: &str = "budget_exceeded";
    pub const RATE_LIMITED: &str = "rate_limited";
    pub const PAYLOAD_TOO_LARGE: &str = "payload_too_large";
    pub const PII_BLOCKED: &str = "pii_blocked";
    pub const MODEL_NOT_ALLOWED: &str = "model_not_allowed";
    pub const UPSTREAM_ERROR: &str = "upstream_error";
    pub const UPSTREAM_TIMEOUT: &str = "upstream_timeout";
    pub const UPSTREAM_UNAVAILABLE: &str = "upstream_unavailable";
    pub const GUARDRAIL_BLOCKED: &str = "guardrail_blocked";
    pub const CONCURRENCY_LIMITED: &str = "concurrency_limited";
    pub const CIRCUIT_OPEN: &str = "circuit_open";
    pub const INTERNAL_ERROR: &str = "internal_error";
}

/// Domain error carrying an HTTP status, a stable code and a safe message.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct GatewayError {
    pub status_code: u16,
    pub code: String,
    pub message: String,
    pub retry_after: Option<i64>,
    /// Structured, non-sensitive detail for clients. Boxed so the error stays
    /// small (one pointer) — it travels through every `Result` in the pipeline.
    pub details: Box<Map<String, Value>>,
}

impl GatewayError {
    pub fn new(status: u16, code: &str, message: impl Into<String>) -> Self {
        Self {
            status_code: status,
            code: code.to_string(),
            message: message.into(),
            retry_after: None,
            details: Box::new(Map::new()),
        }
    }

    pub fn with_retry(mut self, retry_after: i64) -> Self {
        self.retry_after = Some(retry_after);
        self
    }

    pub fn with_details(mut self, details: Map<String, Value>) -> Self {
        self.details = Box::new(details);
        self
    }

    /// Details as a plain map (empty when none were attached).
    pub fn details(&self) -> &Map<String, Value> {
        &self.details
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, code::BAD_REQUEST, message)
    }

    pub fn unauthorized() -> Self {
        Self::new(401, code::UNAUTHENTICATED, "Missing or invalid API key.")
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new(403, code::FORBIDDEN, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, code::NOT_FOUND, message)
    }

    pub fn payload_too_large(limit: usize) -> Self {
        Self::new(
            413,
            code::PAYLOAD_TOO_LARGE,
            format!("Request body exceeds {limit} bytes."),
        )
    }

    pub fn internal() -> Self {
        Self::new(
            500,
            code::INTERNAL_ERROR,
            "An internal gateway error occurred.",
        )
    }

    pub fn to_payload(&self, request_id: Option<&str>) -> Value {
        let mut error = Map::new();
        error.insert("code".into(), Value::String(self.code.clone()));
        error.insert("message".into(), Value::String(self.message.clone()));
        error.insert("type".into(), Value::String("gateway_error".into()));
        if let Some(id) = request_id {
            if !id.is_empty() {
                error.insert("request_id".into(), Value::String(id.to_string()));
            }
        }
        if let Some(retry) = self.retry_after {
            error.insert("retry_after".into(), json!(retry));
        }
        if !self.details.is_empty() {
            error.insert("details".into(), Value::Object((*self.details).clone()));
        }
        json!({ "error": Value::Object(error) })
    }
}

pub fn budget_exceeded(limit: f64, used: f64) -> GatewayError {
    let mut details = Map::new();
    details.insert("budget_usd".into(), json!(round(limit, 6)));
    details.insert("spent_usd".into(), json!(round(used, 6)));
    GatewayError::new(
        402,
        code::BUDGET_EXCEEDED,
        "Monthly budget exhausted for this tenant.",
    )
    .with_details(details)
}

pub fn rate_limited(retry_after: i64) -> GatewayError {
    GatewayError::new(
        429,
        code::RATE_LIMITED,
        "Rate limit exceeded. Retry after the indicated delay.",
    )
    .with_retry(retry_after)
}

pub fn upstream_error(provider: &str, status: Option<u16>) -> GatewayError {
    let mut details = Map::new();
    details.insert("provider".into(), json!(provider));
    if let Some(status) = status {
        details.insert("upstream_status".into(), json!(status));
    }
    GatewayError::new(
        502,
        code::UPSTREAM_ERROR,
        format!("Upstream provider '{provider}' returned an invalid response."),
    )
    .with_details(details)
}

pub fn upstream_timeout(provider: &str) -> GatewayError {
    let mut details = Map::new();
    details.insert("provider".into(), json!(provider));
    GatewayError::new(
        504,
        code::UPSTREAM_TIMEOUT,
        format!("Upstream provider '{provider}' timed out."),
    )
    .with_details(details)
}

pub fn circuit_open(provider: &str, retry_after: i64) -> GatewayError {
    let mut details = Map::new();
    details.insert("provider".into(), json!(provider));
    GatewayError::new(
        503,
        code::CIRCUIT_OPEN,
        format!("Provider '{provider}' is temporarily unavailable (circuit open)."),
    )
    .with_retry(retry_after)
    .with_details(details)
}

pub fn round(value: f64, places: u32) -> f64 {
    let factor = 10f64.powi(places as i32);
    (value * factor).round() / factor
}

/// Error plus the request id for rendering the envelope.
#[derive(Debug)]
pub struct ApiError {
    pub error: GatewayError,
    pub request_id: String,
}

impl ApiError {
    pub fn new(error: GatewayError, request_id: impl Into<String>) -> Self {
        Self {
            error,
            request_id: request_id.into(),
        }
    }
}

impl From<GatewayError> for ApiError {
    fn from(error: GatewayError) -> Self {
        Self::new(error, "")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.error.status_code)
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = self.error.to_payload(Some(&self.request_id));
        let mut response = (status, axum::Json(body)).into_response();
        let headers = response.headers_mut();
        if let Some(retry) = self.error.retry_after {
            if let Ok(value) = HeaderValue::from_str(&retry.to_string()) {
                headers.insert("Retry-After", value);
            }
        }
        if self.error.status_code == 429 || self.error.status_code == 402 {
            headers.insert("X-RateLimit-Remaining", HeaderValue::from_static("0"));
        }
        if !self.request_id.is_empty() {
            if let Ok(value) = HeaderValue::from_str(&self.request_id) {
                headers.insert("X-Request-Id", value);
            }
        }
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        response
    }
}
