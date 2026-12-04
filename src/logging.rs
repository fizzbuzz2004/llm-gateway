//! Structured JSON logging with per-request correlation.
//!
//! Every log line is a single JSON object on stdout so it ships straight to
//! Loki/ELK/Datadog. Two kinds are emitted:
//!
//! * `request` — one audit line per completed or failed request.
//! * `event`   — operational events (startup, circuit changes, config load).
//!
//! Prompts, completions and credentials are never logged.
use serde_json::{Map, Value};
use std::sync::{Arc, Mutex};

/// Ambient correlation identifiers, propagated per request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LogContext {
    pub request_id: Option<String>,
    pub tenant_id: Option<String>,
}

impl LogContext {
    pub fn new(request_id: impl Into<String>, tenant_id: Option<String>) -> Self {
        Self {
            request_id: Some(request_id.into()),
            tenant_id,
        }
    }
}

/// A structured log line: level, event name and fields.
#[derive(Debug, Clone, PartialEq)]
pub struct LogRecord {
    pub level: &'static str,
    pub logger: String,
    pub event: String,
    pub fields: Map<String, Value>,
}

impl LogRecord {
    pub fn new(level: &'static str, logger: &str, event: impl Into<String>) -> Self {
        Self {
            level,
            logger: logger.to_string(),
            event: event.into(),
            fields: Map::new(),
        }
    }

    pub fn field(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.fields.insert(key.to_string(), value.into());
        self
    }

    /// Render the canonical compact JSON line, including correlation ids.
    pub fn render(&self, context: &LogContext) -> String {
        let mut payload = Map::new();
        payload.insert(
            "ts".into(),
            Value::String(
                chrono::Utc::now()
                    .format("%Y-%m-%dT%H:%M:%S%.3fZ")
                    .to_string(),
            ),
        );
        payload.insert("level".into(), Value::String(self.level.into()));
        payload.insert("logger".into(), Value::String(self.logger.clone()));
        payload.insert("event".into(), Value::String(self.event.clone()));
        if let Some(request_id) = &context.request_id {
            payload.insert("request_id".into(), Value::String(request_id.clone()));
        }
        if let Some(tenant_id) = &context.tenant_id {
            payload.insert("tenant_id".into(), Value::String(tenant_id.clone()));
        }
        for (key, value) in &self.fields {
            payload.insert(key.clone(), value.clone());
        }
        Value::Object(payload).to_string()
    }
}

/// Sink abstraction so tests can capture lines instead of writing to stdout.
pub trait LogSink: Send + Sync {
    fn write(&self, line: &str);
}

#[derive(Debug, Default)]
pub struct StdoutSink;

impl LogSink for StdoutSink {
    fn write(&self, line: &str) {
        println!("{line}");
    }
}

/// Test-friendly sink retaining every rendered line.
#[derive(Debug, Default)]
pub struct MemorySink {
    lines: Mutex<Vec<String>>,
}

impl MemorySink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lines(&self) -> Vec<String> {
        self.lines.lock().unwrap().clone()
    }
}

impl LogSink for MemorySink {
    fn write(&self, line: &str) {
        self.lines.lock().unwrap().push(line.to_string());
    }
}

/// Emits structured records to a sink (stdout by default).
#[derive(Clone)]
pub struct Logger {
    logger: String,
    sink: Arc<dyn LogSink>,
}

impl Logger {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            logger: name.into(),
            sink: Arc::new(StdoutSink),
        }
    }

    pub fn with_sink(name: impl Into<String>, sink: Arc<dyn LogSink>) -> Self {
        Self {
            logger: name.into(),
            sink,
        }
    }

    pub fn event(
        &self,
        context: &LogContext,
        event: impl Into<String>,
        fields: Map<String, Value>,
    ) {
        let mut record = LogRecord::new("info", &self.logger, event);
        record.fields = fields;
        self.sink.write(&record.render(context));
    }

    pub fn warn(&self, context: &LogContext, event: impl Into<String>, fields: Map<String, Value>) {
        let mut record = LogRecord::new("warning", &self.logger, event);
        record.fields = fields;
        self.sink.write(&record.render(context));
    }
}

/// Canonical audit line required for enterprise trails.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditLine {
    pub tenant_id: String,
    pub model: String,
    pub provider: String,
    pub status_code: i64,
    pub latency_ms: f64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
    pub cost_usd: f64,
    pub streaming: bool,
    pub route: String,
    pub pii_redactions: i64,
    pub cache_hit: bool,
    pub outcome: String,
}

impl AuditLine {
    /// Render as a `request` log record with the documented field set.
    pub fn render(&self, context: &LogContext) -> String {
        let mut record = LogRecord::new("info", "llm_gateway.audit", "request");
        record
            .fields
            .insert("tenant_id".into(), Value::String(self.tenant_id.clone()));
        record
            .fields
            .insert("model".into(), Value::String(self.model.clone()));
        record
            .fields
            .insert("provider".into(), Value::String(self.provider.clone()));
        record
            .fields
            .insert("status_code".into(), Value::from(self.status_code));
        record.fields.insert(
            "latency_ms".into(),
            Value::from(crate::error::round(self.latency_ms, 2)),
        );
        record
            .fields
            .insert("prompt_tokens".into(), Value::from(self.prompt_tokens));
        record.fields.insert(
            "completion_tokens".into(),
            Value::from(self.completion_tokens),
        );
        record
            .fields
            .insert("total_tokens".into(), Value::from(self.total_tokens));
        record.fields.insert(
            "cost_usd".into(),
            Value::from(crate::error::round(self.cost_usd, 8)),
        );
        record
            .fields
            .insert("streaming".into(), Value::from(self.streaming));
        record
            .fields
            .insert("route".into(), Value::String(self.route.clone()));
        record
            .fields
            .insert("pii_redactions".into(), Value::from(self.pii_redactions));
        record
            .fields
            .insert("cache_hit".into(), Value::from(self.cache_hit));
        record
            .fields
            .insert("outcome".into(), Value::String(self.outcome.clone()));
        record.render(context)
    }
}

/// Map a configured level to a canonical uppercase name.
pub fn normalise_level(value: &str) -> &'static str {
    match value.trim().to_lowercase().as_str() {
        "debug" => "DEBUG",
        "info" => "INFO",
        "warning" | "warn" => "WARNING",
        "error" => "ERROR",
        "critical" | "fatal" => "CRITICAL",
        _ => "INFO",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rendered_line_is_single_json_object_with_correlation() {
        let context = LogContext::new("req-1", Some("acme".into()));
        let line = LogRecord::new("info", "llm_gateway.bootstrap", "gateway_started")
            .field("environment", json!("test"))
            .render(&context);
        let parsed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["event"], "gateway_started");
        assert_eq!(parsed["request_id"], "req-1");
        assert_eq!(parsed["tenant_id"], "acme");
        assert_eq!(parsed["level"], "info");
        assert!(parsed["ts"].as_str().unwrap().ends_with('Z'));
        assert!(!line.contains('\n'));
    }

    #[test]
    fn audit_line_rounds_and_omits_prompt_text() {
        let line = AuditLine {
            tenant_id: "acme".into(),
            model: "gpt-4o".into(),
            provider: "openai".into(),
            status_code: 200,
            latency_ms: 12.3456,
            prompt_tokens: 5,
            completion_tokens: 3,
            total_tokens: 8,
            cost_usd: 0.0001234,
            streaming: false,
            route: "/v1/chat/completions".into(),
            pii_redactions: 2,
            cache_hit: false,
            outcome: "ok".into(),
        }
        .render(&LogContext::default());
        let parsed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["latency_ms"], 12.35);
        assert_eq!(parsed["cost_usd"], 0.0001234);
        assert_eq!(parsed["pii_redactions"], 2);
        assert!(parsed.get("messages").is_none());
        assert!(parsed.get("content").is_none());
    }

    #[test]
    fn memory_sink_captures_lines() {
        let sink = Arc::new(MemorySink::new());
        let logger = Logger::with_sink("test", sink.clone());
        let mut fields = Map::new();
        fields.insert("path".into(), json!("/healthz"));
        logger.event(&LogContext::default(), "probe", fields);
        logger.warn(&LogContext::default(), "slow", Map::new());
        let lines = sink.lines();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"event\":\"probe\""));
        assert!(lines[1].contains("\"level\":\"warning\""));
    }

    #[test]
    fn environment_level_parsing() {
        assert_eq!(normalise_level("debug"), "DEBUG");
        assert_eq!(normalise_level("Warning"), "WARNING");
        assert_eq!(normalise_level("nonsense"), "INFO");
    }
}
