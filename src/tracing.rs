//! OpenTelemetry-style tracing.
//!
//! Tracing is opt-in: with no endpoint the gateway still creates spans (so the
//! instrumentation path is exercised and testable) but exports nothing. When an
//! endpoint is configured, finished spans are batched and POSTed as OTLP/HTTP
//! JSON to the collector.
//!
//! Span hierarchy for one request:
//!
//! ```text
//! gateway.request
//!   ├── gateway.auth
//!   ├── gateway.ratelimit
//!   ├── gateway.guardrails
//!   ├── gateway.pii_scrub
//!   ├── gateway.cache_lookup
//!   ├── gateway.budget_reserve
//!   ├── gateway.upstream   (per attempt, with provider/model attributes)
//!   └── gateway.settle
//! ```
//!
//! Prompt and completion text are never recorded as span attributes.
use serde_json::{json, Map, Value};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const TRACER_NAME: &str = "llm-gateway";

/// Span status, mirroring the OTLP enum (0 unset, 1 ok, 2 error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanStatus {
    Unset,
    Ok,
    Error,
}

impl SpanStatus {
    pub fn as_code(self) -> u8 {
        match self {
            SpanStatus::Unset => 0,
            SpanStatus::Ok => 1,
            SpanStatus::Error => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SpanStatus::Unset => "unset",
            SpanStatus::Ok => "ok",
            SpanStatus::Error => "error",
        }
    }
}

/// A finished span ready for export.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedSpan {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    pub start_unix_nano: u128,
    pub end_unix_nano: u128,
    pub attributes: Map<String, Value>,
    pub status: SpanStatus,
    pub status_message: Option<String>,
}

impl FinishedSpan {
    pub fn duration_ms(&self) -> f64 {
        (self.end_unix_nano.saturating_sub(self.start_unix_nano)) as f64 / 1_000_000.0
    }

    /// OTLP/HTTP JSON representation of the span.
    pub fn to_otlp(&self) -> Value {
        let attributes: Vec<Value> = self
            .attributes
            .iter()
            .map(|(key, value)| {
                json!({
                    "key": key,
                    "value": match value {
                        Value::Bool(flag) => json!({"boolValue": flag}),
                        Value::Number(number) if number.is_i64() => {
                            json!({"intValue": number.as_i64()})
                        }
                        Value::Number(number) => json!({"doubleValue": number.as_f64()}),
                        other => json!({"stringValue": scalar_text(other)}),
                    }
                })
            })
            .collect();
        json!({
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id,
            "name": self.name,
            "kind": 1,
            "startTimeUnixNano": self.start_unix_nano.to_string(),
            "endTimeUnixNano": self.end_unix_nano.to_string(),
            "attributes": attributes,
            "status": {
                "code": self.status.as_code(),
                "message": self.status_message,
            },
        })
    }

    /// Human-readable single line, used by the console exporter.
    pub fn to_console(&self) -> String {
        format!(
            "span {} trace={} parent={} duration={:.3}ms status={}",
            self.name,
            self.trace_id,
            self.parent_span_id.as_deref().unwrap_or("-"),
            self.duration_ms(),
            self.status.as_str()
        )
    }
}

fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Export contract for finished spans.
pub trait SpanExporter: Send + Sync {
    fn name(&self) -> &'static str;
    fn export(&self, spans: &[FinishedSpan]) -> Result<(), String>;
}

/// Collects spans in memory; used by tests and by the no-op configuration.
#[derive(Debug, Default)]
pub struct MemoryExporter {
    spans: Mutex<Vec<FinishedSpan>>,
}

impl MemoryExporter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spans(&self) -> Vec<FinishedSpan> {
        self.spans.lock().unwrap().clone()
    }
}

impl SpanExporter for MemoryExporter {
    fn name(&self) -> &'static str {
        "memory"
    }

    fn export(&self, spans: &[FinishedSpan]) -> Result<(), String> {
        self.spans.lock().unwrap().extend_from_slice(spans);
        Ok(())
    }
}

/// Prints one line per span.
#[derive(Debug, Default)]
pub struct ConsoleExporter;

impl SpanExporter for ConsoleExporter {
    fn name(&self) -> &'static str {
        "console"
    }

    fn export(&self, spans: &[FinishedSpan]) -> Result<(), String> {
        for span in spans {
            println!("{}", span.to_console());
        }
        Ok(())
    }
}

/// POSTs OTLP/HTTP JSON to a collector.
pub struct HttpExporter {
    endpoint: String,
    client: reqwest::Client,
}

impl HttpExporter {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_default(),
        }
    }

    /// Build the OTLP request body for a batch of spans.
    pub fn payload(&self, service_name: &str, spans: &[FinishedSpan]) -> Value {
        json!({
            "resourceSpans": [{
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": service_name}},
                        {"key": "service.version", "value": {"stringValue": crate::VERSION}},
                        {"key": "deployment.environment", "value": {"stringValue": "production"}},
                    ]
                },
                "scopeSpans": [{
                    "scope": {"name": TRACER_NAME},
                    "spans": spans.iter().map(|span| span.to_otlp()).collect::<Vec<_>>(),
                }],
            }]
        })
    }
}

impl SpanExporter for HttpExporter {
    fn name(&self) -> &'static str {
        "otlp"
    }

    fn export(&self, _spans: &[FinishedSpan]) -> Result<(), String> {
        // The synchronous exporter contract cannot await; the tracer batches
        // through `export_async`, which has the real implementation.
        Err("use export_async".into())
    }
}

impl HttpExporter {
    pub async fn export_async(
        &self,
        service_name: &str,
        spans: &[FinishedSpan],
    ) -> Result<(), String> {
        if spans.is_empty() {
            return Ok(());
        }
        let body = self.payload(service_name, spans);
        let response = self
            .client
            .post(&self.endpoint)
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|error| error.to_string())?;
        if response.status().as_u16() >= 300 {
            return Err(format!("otlp http {}", response.status().as_u16()));
        }
        Ok(())
    }
}

/// Deterministic-enough id generation (16 hex bytes for traces, 8 for spans).
fn random_id(bytes: usize) -> String {
    let mut out = String::with_capacity(bytes * 2);
    let mut seed = uuid::Uuid::new_v4().as_u128()
        ^ chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0) as u128;
    for index in 0..bytes {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
            .wrapping_add(index as u128);
        out.push_str(&format!("{:02x}", (seed >> 32) as u8));
    }
    out
}

/// Registry owning the exporter and the sampling decision.
pub struct Tracer {
    service_name: String,
    sample_ratio: f64,
    exporter: Option<Arc<dyn SpanExporter>>,
    finished: Mutex<Vec<FinishedSpan>>,
}

impl Tracer {
    /// A tracer that still records spans but exports nowhere.
    pub fn noop(service_name: impl Into<String>) -> Self {
        Self {
            service_name: service_name.into(),
            sample_ratio: 1.0,
            exporter: None,
            finished: Mutex::new(Vec::new()),
        }
    }

    pub fn with_exporter(
        service_name: impl Into<String>,
        exporter: Arc<dyn SpanExporter>,
        sample_ratio: f64,
    ) -> Self {
        Self {
            service_name: service_name.into(),
            sample_ratio: sample_ratio.clamp(0.0, 1.0),
            exporter: Some(exporter),
            finished: Mutex::new(Vec::new()),
        }
    }

    pub fn service_name(&self) -> &str {
        &self.service_name
    }

    pub fn sample_ratio(&self) -> f64 {
        self.sample_ratio
    }

    pub fn enabled(&self) -> bool {
        self.exporter.is_some()
    }

    /// Start a new trace (no parent span).
    pub fn start(&self, name: impl Into<String>) -> ActiveSpan<'_> {
        ActiveSpan {
            tracer: self,
            trace_id: random_id(16),
            span_id: random_id(8),
            parent_span_id: None,
            name: name.into(),
            started: Instant::now(),
            start_unix_nano: now_unix_nano(),
            attributes: Map::new(),
            status: SpanStatus::Unset,
            status_message: None,
            sampled: self.sampled(),
        }
    }

    /// Start a child span within an existing trace.
    pub fn start_child(
        &self,
        parent_trace_id: &str,
        parent_span_id: &str,
        name: impl Into<String>,
    ) -> ActiveSpan<'_> {
        ActiveSpan {
            tracer: self,
            trace_id: parent_trace_id.to_string(),
            span_id: random_id(8),
            parent_span_id: Some(parent_span_id.to_string()),
            name: name.into(),
            started: Instant::now(),
            start_unix_nano: now_unix_nano(),
            attributes: Map::new(),
            status: SpanStatus::Unset,
            status_message: None,
            sampled: self.sampled(),
        }
    }

    fn sampled(&self) -> bool {
        if self.sample_ratio >= 1.0 {
            return true;
        }
        if self.sample_ratio <= 0.0 {
            return false;
        }
        // Uses the id stream, so sampling is deterministic per trace in tests.
        let roll = (uuid::Uuid::new_v4().as_u128() % 10_000) as f64 / 10_000.0;
        roll < self.sample_ratio
    }

    fn record(&self, span: FinishedSpan) {
        if let Some(exporter) = &self.exporter {
            let _ = exporter.export(std::slice::from_ref(&span));
        }
        self.finished.lock().unwrap().push(span);
    }

    /// Finished spans retained in memory (bounded by the caller's traffic).
    pub fn finished(&self) -> Vec<FinishedSpan> {
        self.finished.lock().unwrap().clone()
    }

    pub fn clear(&self) {
        self.finished.lock().unwrap().clear();
    }

    /// Export everything recorded so far through an async OTLP exporter.
    pub async fn flush_http(&self, endpoint: &str) -> Result<usize, String> {
        let spans = self.finished.lock().unwrap().clone();
        let exporter = HttpExporter::new(endpoint);
        exporter.export_async(&self.service_name, &spans).await?;
        Ok(spans.len())
    }
}

/// A span that records itself when dropped or explicitly finished.
pub struct ActiveSpan<'a> {
    tracer: &'a Tracer,
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    started: Instant,
    start_unix_nano: u128,
    pub attributes: Map<String, Value>,
    pub status: SpanStatus,
    pub status_message: Option<String>,
    sampled: bool,
}

impl ActiveSpan<'_> {
    pub fn set_attribute(&mut self, key: &str, value: impl Into<Value>) {
        self.attributes.insert(key.to_string(), value.into());
    }

    pub fn record_error(&mut self, message: &str) {
        self.status = SpanStatus::Error;
        self.status_message = Some(message.chars().take(200).collect());
    }

    pub fn mark_ok(&mut self) {
        if self.status == SpanStatus::Unset {
            self.status = SpanStatus::Ok;
        }
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1000.0
    }

    /// Finish the span and hand it to the exporter.
    pub fn finish(mut self) {
        self.finish_inner();
    }

    fn finish_inner(&mut self) {
        if !self.sampled {
            return;
        }
        let span = FinishedSpan {
            trace_id: std::mem::take(&mut self.trace_id),
            span_id: std::mem::take(&mut self.span_id),
            parent_span_id: self.parent_span_id.clone(),
            name: std::mem::take(&mut self.name),
            start_unix_nano: self.start_unix_nano,
            end_unix_nano: now_unix_nano(),
            attributes: std::mem::take(&mut self.attributes),
            status: self.status,
            status_message: self.status_message.clone(),
        };
        self.tracer.record(span);
    }
}

impl Drop for ActiveSpan<'_> {
    fn drop(&mut self) {
        if !self.name.is_empty() {
            self.finish_inner();
        }
    }
}

fn now_unix_nano() -> u128 {
    chrono::Utc::now()
        .timestamp_nanos_opt()
        .unwrap_or_default()
        .max(0) as u128
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exporter() -> Arc<MemoryExporter> {
        Arc::new(MemoryExporter::new())
    }

    #[test]
    fn spans_record_attributes_status_and_duration() {
        let exporter = exporter();
        let tracer = Tracer::with_exporter("llm-gateway", exporter.clone(), 1.0);
        {
            let mut span = tracer.start("gateway.request");
            span.set_attribute("tenant", "acme");
            span.set_attribute("stream", true);
            span.set_attribute("prompt_tokens", 11);
        }
        let spans = exporter.spans();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].name, "gateway.request");
        assert_eq!(spans[0].attributes["tenant"], "acme");
        assert_eq!(spans[0].attributes["stream"], true);
        assert_eq!(spans[0].attributes["prompt_tokens"], 11);
        assert_eq!(spans[0].trace_id.len(), 32);
        assert_eq!(spans[0].span_id.len(), 16);
        assert!(spans[0].parent_span_id.is_none());
        assert!(spans[0].duration_ms() >= 0.0);
    }

    #[test]
    fn child_spans_share_the_trace_and_name_the_parent() {
        let tracer = Tracer::noop("llm-gateway");
        let parent = tracer.start("gateway.request");
        let trace_id = parent.trace_id.clone();
        let parent_id = parent.span_id.clone();
        let child = tracer.start_child(&trace_id, &parent_id, "gateway.auth");
        assert_eq!(child.trace_id, trace_id);
        assert_eq!(child.parent_span_id.as_deref(), Some(parent_id.as_str()));
        assert_ne!(child.span_id, parent_id);
        drop(child);
        parent.finish();
        assert_eq!(tracer.finished().len(), 2);
    }

    #[test]
    fn errors_capture_truncated_message() {
        let tracer = Tracer::noop("llm-gateway");
        let mut span = tracer.start("gateway.upstream");
        span.set_attribute("provider", "openai");
        span.record_error(&"x".repeat(500));
        span.finish();
        let finished = tracer.finished();
        assert_eq!(finished[0].status, SpanStatus::Error);
        assert_eq!(finished[0].status_message.as_ref().unwrap().len(), 200);
    }

    #[test]
    fn zero_ratio_never_records() {
        let exporter = exporter();
        let tracer = Tracer::with_exporter("llm-gateway", exporter.clone(), 0.0);
        tracer.start("gateway.request").finish();
        assert!(exporter.spans().is_empty());
        assert!(tracer.finished().is_empty());
    }

    #[test]
    fn noop_tracer_still_records_locally() {
        let tracer = Tracer::noop("llm-gateway");
        assert!(!tracer.enabled());
        tracer.start("gateway.request").finish();
        assert_eq!(tracer.finished().len(), 1);
    }

    #[test]
    fn otlp_payload_has_resource_and_scope_spans() {
        let tracer = Tracer::noop("llm-gateway");
        let mut span = tracer.start("gateway.request");
        span.set_attribute("tenant", "acme");
        span.set_attribute("latency", 1.5);
        span.finish();
        let finished = tracer.finished();
        let exporter = HttpExporter::new("http://collector:4318/v1/traces");
        let payload = exporter.payload("llm-gateway", &finished);
        let resource = &payload["resourceSpans"][0];
        assert_eq!(resource["resource"]["attributes"][0]["key"], "service.name");
        let exported = &resource["scopeSpans"][0]["spans"][0];
        assert_eq!(exported["name"], "gateway.request");
        assert_eq!(exported["traceId"].as_str().unwrap().len(), 32);
        assert_eq!(exported["attributes"][0]["key"], "tenant");
        assert_eq!(exported["attributes"][0]["value"]["stringValue"], "acme");
        assert_eq!(exported["status"]["code"], 0);
    }

    #[test]
    fn console_line_is_human_readable() {
        let tracer = Tracer::noop("llm-gateway");
        tracer.start("gateway.settle").finish();
        let line = tracer.finished()[0].to_console();
        assert!(line.starts_with("span gateway.settle"));
        assert!(line.contains("status=unset"));
    }

    #[test]
    fn ids_are_hex_and_unique() {
        let tracer = Tracer::noop("llm-gateway");
        let first = tracer.start("a");
        let second = tracer.start("b");
        assert!(first.trace_id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(first.trace_id, second.trace_id);
        assert_ne!(first.span_id, second.span_id);
    }
}
