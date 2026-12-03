//! Audit records and bounded, non-blocking SIEM export.
//!
//! Audit records always go to stdout. Optionally they are batched to a SIEM:
//! `http` (JSON array, or Splunk HEC envelope), `file` (NDJSON) or `s3`.
//!
//! A slow SIEM must never exhaust memory or block requests: the buffer is
//! bounded and overflow is dropped and counted. Records carry metadata only —
//! prompts and completions are never enqueued.
use crate::metrics::Metrics;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const MAX_BUFFER: usize = 10_000;
pub const MAX_BACKOFF_SECONDS: f64 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sink {
    None,
    Http,
    S3,
    File,
}

impl Sink {
    pub fn parse(value: &str) -> Sink {
        match value.trim().to_lowercase().as_str() {
            "http" => Sink::Http,
            "s3" => Sink::S3,
            "file" => Sink::File,
            _ => Sink::None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Sink::None => "none",
            Sink::Http => "http",
            Sink::S3 => "s3",
            Sink::File => "file",
        }
    }
}

/// Normalised audit event. Fields stay flat for SIEM extraction.
#[derive(Debug, Clone)]
pub struct AuditRecord {
    pub timestamp: String,
    pub tenant_id: String,
    pub request_id: String,
    pub trace_id: Option<String>,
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
    pub outcome: String,
    pub pii_redactions: i64,
    pub guardrail_blocks: i64,
    pub cache_hit: bool,
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl AuditRecord {
    /// Build a record stamped with the current UTC time (RFC 3339).
    #[allow(clippy::too_many_arguments)]
    pub fn now(
        tenant_id: impl Into<String>,
        request_id: impl Into<String>,
        model: impl Into<String>,
        provider: impl Into<String>,
        status_code: i64,
        latency_ms: f64,
        prompt_tokens: i64,
        completion_tokens: i64,
        total_tokens: i64,
        cost_usd: f64,
        streaming: bool,
        route: impl Into<String>,
        outcome: impl Into<String>,
        pii_redactions: i64,
    ) -> Self {
        Self {
            timestamp: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true),
            tenant_id: tenant_id.into(),
            request_id: request_id.into(),
            trace_id: None,
            model: model.into(),
            provider: provider.into(),
            status_code,
            latency_ms,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost_usd,
            streaming,
            route: route.into(),
            outcome: outcome.into(),
            pii_redactions,
            guardrail_blocks: 0,
            cache_hit: false,
            extra: serde_json::Map::new(),
        }
    }

    pub fn as_dict(&self) -> serde_json::Value {
        let mut payload = serde_json::json!({
            "timestamp": self.timestamp,
            "event_type": "llm_gateway.audit",
            "schema_version": "2.0",
            "tenant_id": self.tenant_id,
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "model": self.model,
            "provider": self.provider,
            "status_code": self.status_code,
            "latency_ms": crate::error::round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": crate::error::round(self.cost_usd, 8),
            "streaming": self.streaming,
            "route": self.route,
            "outcome": self.outcome,
            "pii_redactions": self.pii_redactions,
            "guardrail_blocks": self.guardrail_blocks,
            "cache_hit": self.cache_hit,
        });
        if !self.extra.is_empty() {
            if let serde_json::Value::Object(map) = &mut payload {
                map.insert(
                    "extra".into(),
                    serde_json::Value::Object(self.extra.clone()),
                );
            }
        }
        payload
    }
}

/// Backend contract for SIEM delivery.
#[async_trait::async_trait]
pub trait ExportSink: Send + Sync {
    fn name(&self) -> &'static str;
    async fn send(&self, records: &[serde_json::Value]) -> Result<(), String>;
    async fn close(&self);
}

/// POST batches as a JSON array, or as a Splunk HEC envelope.
pub struct HttpExporter {
    url: String,
    headers: Vec<(String, String)>,
    splunk_hec: bool,
    client: reqwest::Client,
}

impl HttpExporter {
    pub fn new(url: impl Into<String>, headers: Vec<(String, String)>, splunk_hec: bool) -> Self {
        Self {
            url: url.into(),
            headers,
            splunk_hec,
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap_or_default(),
        }
    }
}

#[async_trait::async_trait]
impl ExportSink for HttpExporter {
    fn name(&self) -> &'static str {
        "http"
    }

    async fn send(&self, records: &[serde_json::Value]) -> Result<(), String> {
        let body = if self.splunk_hec {
            serde_json::json!({
                "event": records,
                "sourcetype": "_json",
                "source": "llm-gateway",
            })
        } else {
            serde_json::Value::Array(records.to_vec())
        };
        let mut request = self.client.post(&self.url).json(&body);
        for (key, value) in &self.headers {
            request = request.header(key, value);
        }
        let response = request.send().await.map_err(|e| e.to_string())?;
        if response.status().as_u16() >= 300 {
            return Err(format!("siem http {}", response.status().as_u16()));
        }
        Ok(())
    }

    async fn close(&self) {}
}

/// Append newline-delimited JSON — useful for tests and local SIEM agents.
pub struct FileExporter {
    path: std::path::PathBuf,
}

impl FileExporter {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        let path = path.into();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        Self { path }
    }
}

#[async_trait::async_trait]
impl ExportSink for FileExporter {
    fn name(&self) -> &'static str {
        "file"
    }

    async fn send(&self, records: &[serde_json::Value]) -> Result<(), String> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        for record in records {
            writeln!(file, "{record}").map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    async fn close(&self) {}
}

/// Write NDJSON batch objects to S3 — configuration is validated here, while
/// the upload itself requires an S3 client the application provides.
pub struct S3Exporter {
    bucket: String,
    prefix: String,
}

impl S3Exporter {
    pub fn new(bucket: impl Into<String>, prefix: &str) -> Self {
        Self {
            bucket: bucket.into(),
            prefix: format!("{}/", prefix.trim_end_matches('/')),
        }
    }

    pub fn object_key(&self, now: chrono::DateTime<chrono::Utc>) -> String {
        format!(
            "{}{}/audit-{}-{:03}.ndjson",
            self.prefix,
            now.format("%Y/%m/%d"),
            now.format("%Y%m%dT%H%M%S"),
            now.timestamp_subsec_millis()
        )
    }
}

#[async_trait::async_trait]
impl ExportSink for S3Exporter {
    fn name(&self) -> &'static str {
        "s3"
    }

    async fn send(&self, records: &[serde_json::Value]) -> Result<(), String> {
        // Object key construction is deterministic and testable; the upload is
        // intentionally delegated so no AWS SDK is required at build time.
        let key = self.object_key(chrono::Utc::now());
        let _body = records
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        Err(format!(
            "s3 exporter requires an injected client (bucket {} key {})",
            self.bucket, key
        ))
    }

    async fn close(&self) {}
}

/// Buffers audit records and flushes them in batches.
pub struct AuditExporter {
    exporter: Option<Arc<dyn ExportSink>>,
    batch_size: usize,
    flush_interval: f64,
    max_buffer: usize,
    buffer: Mutex<VecDeque<serde_json::Value>>,
    failures: Mutex<u32>,
    cooldown_until: Mutex<Instant>,
    exported: Mutex<u64>,
    dropped: Mutex<u64>,
    metrics: Option<Arc<Metrics>>,
}

impl AuditExporter {
    pub fn new(
        exporter: Option<Arc<dyn ExportSink>>,
        batch_size: usize,
        flush_interval: f64,
        max_buffer: usize,
        metrics: Option<Arc<Metrics>>,
    ) -> Self {
        Self {
            exporter,
            batch_size: batch_size.max(1),
            flush_interval: flush_interval.max(0.1),
            max_buffer: max_buffer.max(1),
            buffer: Mutex::new(VecDeque::new()),
            failures: Mutex::new(0),
            cooldown_until: Mutex::new(Instant::now()),
            exported: Mutex::new(0),
            dropped: Mutex::new(0),
            metrics,
        }
    }

    pub fn enabled(&self) -> bool {
        self.exporter.is_some()
    }

    pub fn flush_interval(&self) -> f64 {
        self.flush_interval
    }

    /// Non-blocking enqueue; drops and counts when the buffer is full.
    pub fn enqueue(&self, record: AuditRecord) {
        let Some(exporter) = &self.exporter else {
            return;
        };
        let mut buffer = self.buffer.lock().unwrap();
        if buffer.len() >= self.max_buffer {
            drop(buffer);
            *self.dropped.lock().unwrap() += 1;
            if let Some(metrics) = &self.metrics {
                metrics.inc_siem_dropped(exporter.name(), 1);
            }
            return;
        }
        buffer.push_back(record.as_dict());
    }

    /// Send buffered records. Returns the number exported.
    pub async fn flush(&self) -> usize {
        let Some(exporter) = &self.exporter else {
            return 0;
        };
        if Instant::now() < *self.cooldown_until.lock().unwrap() {
            return 0;
        }
        let batch: Vec<serde_json::Value> = {
            let buffer = self.buffer.lock().unwrap();
            buffer.iter().take(self.batch_size).cloned().collect()
        };
        if batch.is_empty() {
            return 0;
        }
        match exporter.send(&batch).await {
            Ok(()) => {
                {
                    let mut buffer = self.buffer.lock().unwrap();
                    for _ in 0..batch.len() {
                        buffer.pop_front();
                    }
                }
                *self.failures.lock().unwrap() = 0;
                *self.exported.lock().unwrap() += batch.len() as u64;
                if let Some(metrics) = &self.metrics {
                    metrics.inc_siem_exported(exporter.name(), batch.len() as i64);
                }
                batch.len()
            }
            Err(_) => {
                let failures = {
                    let mut failures = self.failures.lock().unwrap();
                    *failures += 1;
                    *failures
                };
                let backoff = 2f64.powf(failures.min(6) as f64).min(MAX_BACKOFF_SECONDS);
                *self.cooldown_until.lock().unwrap() =
                    Instant::now() + Duration::from_secs_f64(backoff);
                {
                    let mut buffer = self.buffer.lock().unwrap();
                    for _ in 0..batch.len() {
                        buffer.pop_front();
                    }
                }
                *self.dropped.lock().unwrap() += batch.len() as u64;
                if let Some(metrics) = &self.metrics {
                    metrics.inc_siem_dropped(exporter.name(), batch.len() as i64);
                }
                0
            }
        }
    }

    /// Drain everything currently buffered (best-effort at shutdown).
    pub async fn drain(&self) {
        while !self.buffer.lock().unwrap().is_empty() {
            if self.flush().await == 0 {
                break;
            }
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "enabled": self.enabled(),
            "sink": self.exporter.as_ref().map(|e| e.name()),
            "buffered": self.buffer.lock().unwrap().len(),
            "exported": *self.exported.lock().unwrap(),
            "dropped": *self.dropped.lock().unwrap(),
            "consecutive_failures": *self.failures.lock().unwrap(),
        })
    }
}

/// Settings-driven exporter construction.
pub struct ExporterConfig<'a> {
    pub sink: &'a str,
    pub url: Option<&'a str>,
    pub headers: Vec<(String, String)>,
    pub file_path: Option<&'a str>,
    pub s3_bucket: Option<&'a str>,
    pub s3_prefix: &'a str,
    pub splunk_hec: bool,
    pub batch_size: usize,
    pub flush_interval: f64,
}

impl Default for ExporterConfig<'_> {
    fn default() -> Self {
        Self {
            sink: "none",
            url: None,
            headers: Vec::new(),
            file_path: None,
            s3_bucket: None,
            s3_prefix: "llm-gateway/audit/",
            splunk_hec: false,
            batch_size: 100,
            flush_interval: 5.0,
        }
    }
}

pub fn build_exporter(config: ExporterConfig<'_>, metrics: Option<Arc<Metrics>>) -> AuditExporter {
    let exporter: Option<Arc<dyn ExportSink>> = match Sink::parse(config.sink) {
        Sink::Http => config.url.filter(|u| !u.is_empty()).map(|url| {
            Arc::new(HttpExporter::new(url, config.headers, config.splunk_hec))
                as Arc<dyn ExportSink>
        }),
        Sink::File => config
            .file_path
            .filter(|p| !p.is_empty())
            .map(|path| Arc::new(FileExporter::new(path)) as Arc<dyn ExportSink>),
        Sink::S3 => config.s3_bucket.filter(|b| !b.is_empty()).map(|bucket| {
            Arc::new(S3Exporter::new(bucket, config.s3_prefix)) as Arc<dyn ExportSink>
        }),
        Sink::None => None,
    };
    AuditExporter::new(
        exporter,
        config.batch_size,
        config.flush_interval,
        MAX_BUFFER,
        metrics,
    )
}

/// Emit an audit line to stdout as structured JSON.
pub fn log_audit(record: &AuditRecord) {
    tracing::info!(
        event = "llm_gateway.audit",
        payload = %record.as_dict()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn record() -> AuditRecord {
        AuditRecord::now(
            "acme", "req-1", "gpt-4o", "openai", 200, 12.3456, 5, 3, 8, 0.000123, false, "openai",
            "ok", 0,
        )
    }

    struct FlakySink {
        attempts: Arc<AtomicUsize>,
        fail_first: usize,
        sent: Arc<Mutex<Vec<usize>>>,
    }

    #[async_trait::async_trait]
    impl ExportSink for FlakySink {
        fn name(&self) -> &'static str {
            "http"
        }

        async fn send(&self, records: &[serde_json::Value]) -> Result<(), String> {
            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            if attempt < self.fail_first {
                return Err("boom".into());
            }
            self.sent.lock().unwrap().push(records.len());
            Ok(())
        }

        async fn close(&self) {}
    }

    #[test]
    fn record_shape_and_rounding() {
        let dict = record().as_dict();
        assert_eq!(dict["event_type"], "llm_gateway.audit");
        assert_eq!(dict["schema_version"], "2.0");
        assert_eq!(dict["latency_ms"], 12.35);
        assert_eq!(dict["cost_usd"], 0.000123);
        assert_eq!(dict["tenant_id"], "acme");
        assert!(dict.get("extra").is_none());
        assert!(dict["timestamp"].as_str().unwrap().ends_with('Z'));
    }

    #[test]
    fn extra_labels_are_nested() {
        let mut record = record();
        record
            .extra
            .insert("team".into(), serde_json::json!("payments"));
        let dict = record.as_dict();
        assert_eq!(dict["extra"]["team"], "payments");
    }

    #[test]
    fn sink_parsing() {
        assert_eq!(Sink::parse("SPLUNK_HTTP"), Sink::None);
        assert_eq!(Sink::parse("http"), Sink::Http);
        assert_eq!(Sink::parse("file"), Sink::File);
        assert_eq!(Sink::parse("none"), Sink::None);
    }

    #[test]
    fn s3_keys_are_partitioned_by_date() {
        let exporter = S3Exporter::new("bucket", "llm-gateway/audit");
        let now = chrono::DateTime::parse_from_rfc3339("2026-03-04T05:06:07.089Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let key = exporter.object_key(now);
        assert_eq!(
            key,
            "llm-gateway/audit/2026/03/04/audit-20260304T050607-089.ndjson"
        );
    }

    #[tokio::test]
    async fn batches_are_flushed_and_counted() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let exporter = AuditExporter::new(
            Some(Arc::new(FlakySink {
                attempts: Arc::new(AtomicUsize::new(0)),
                fail_first: 0,
                sent: sent.clone(),
            })),
            2,
            5.0,
            MAX_BUFFER,
            None,
        );
        exporter.enqueue(record());
        exporter.enqueue(record());
        exporter.enqueue(record());
        assert_eq!(exporter.flush().await, 2);
        assert_eq!(*sent.lock().unwrap(), vec![2]);
        assert_eq!(exporter.stats()["buffered"], 1);
        assert_eq!(exporter.stats()["exported"], 2);
    }

    #[tokio::test]
    async fn failures_back_off_and_drop() {
        let exporter = AuditExporter::new(
            Some(Arc::new(FlakySink {
                attempts: Arc::new(AtomicUsize::new(0)),
                fail_first: 10,
                sent: Arc::new(Mutex::new(Vec::new())),
            })),
            2,
            5.0,
            MAX_BUFFER,
            None,
        );
        exporter.enqueue(record());
        exporter.enqueue(record());
        assert_eq!(exporter.flush().await, 0);
        assert_eq!(exporter.stats()["dropped"], 2);
        assert_eq!(exporter.stats()["consecutive_failures"], 1);
        // Cooldown suppresses the next attempt.
        exporter.enqueue(record());
        assert_eq!(exporter.flush().await, 0);
        assert_eq!(exporter.stats()["buffered"], 1);
    }

    #[test]
    fn buffer_is_bounded() {
        let exporter = AuditExporter::new(
            Some(Arc::new(FlakySink {
                attempts: Arc::new(AtomicUsize::new(0)),
                fail_first: 0,
                sent: Arc::new(Mutex::new(Vec::new())),
            })),
            10,
            5.0,
            2,
            None,
        );
        for _ in 0..5 {
            exporter.enqueue(record());
        }
        assert_eq!(exporter.stats()["buffered"], 2);
        assert_eq!(exporter.stats()["dropped"], 3);
    }

    #[test]
    fn none_sink_is_disabled() {
        let exporter = build_exporter(ExporterConfig::default(), None);
        assert!(!exporter.enabled());
        exporter.enqueue(record());
        assert_eq!(exporter.stats()["buffered"], 0);
    }

    #[tokio::test]
    async fn file_sink_appends_ndjson() {
        let path =
            std::env::temp_dir().join(format!("llmgw-audit-{}.ndjson", uuid::Uuid::new_v4()));
        let exporter = build_exporter(
            ExporterConfig {
                sink: "file",
                file_path: Some(path.to_str().unwrap()),
                ..ExporterConfig::default()
            },
            None,
        );
        exporter.enqueue(record());
        exporter.enqueue(record());
        assert_eq!(exporter.flush().await, 2);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.contains("\"tenant_id\":\"acme\""));
        let _ = std::fs::remove_file(path);
    }
}
