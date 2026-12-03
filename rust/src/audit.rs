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

/// Write NDJSON batch objects to S3 with SigV4 signing.
///
/// Deliberately dependency-light: one `PUT` per batch, signed with the same
/// `hmac`/`sha2` pair the PII pseudonymiser already uses, so no AWS SDK is
/// pulled in. Credentials come from the standard environment variables, and
/// `AWS_ENDPOINT_URL` (or `S3_ENDPOINT_URL`) points the same code at MinIO or
/// LocalStack.
pub struct S3Exporter {
    bucket: String,
    prefix: String,
    region: String,
    endpoint: String,
    access_key: String,
    secret_key: String,
    session_token: Option<String>,
    client: reqwest::Client,
}

impl S3Exporter {
    /// Build an exporter from the ambient AWS environment.
    pub fn from_env(bucket: impl Into<String>, prefix: &str) -> Result<Self, String> {
        let access_key = std::env::var("AWS_ACCESS_KEY_ID")
            .ok()
            .filter(|v| !v.is_empty())
            .ok_or("s3 exporter requires AWS_ACCESS_KEY_ID")?;
        let secret_key = std::env::var("AWS_SECRET_ACCESS_KEY")
            .ok()
            .filter(|v| !v.is_empty())
            .ok_or("s3 exporter requires AWS_SECRET_ACCESS_KEY")?;
        let region = std::env::var("AWS_REGION")
            .ok()
            .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "eu-central-1".into());
        let endpoint = std::env::var("AWS_ENDPOINT_URL")
            .ok()
            .or_else(|| std::env::var("S3_ENDPOINT_URL").ok())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| format!("https://s3.{region}.amazonaws.com"));
        Ok(Self {
            bucket: bucket.into(),
            prefix: format!("{}/", prefix.trim_end_matches('/')),
            region,
            endpoint: endpoint.trim_end_matches('/').to_string(),
            access_key,
            secret_key,
            session_token: std::env::var("AWS_SESSION_TOKEN")
                .ok()
                .filter(|v| !v.is_empty()),
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap_or_default(),
        })
    }

    /// Explicit constructor, mainly for tests and custom deployments.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bucket: impl Into<String>,
        prefix: &str,
        region: impl Into<String>,
        endpoint: impl Into<String>,
        access_key: impl Into<String>,
        secret_key: impl Into<String>,
        session_token: Option<String>,
    ) -> Self {
        Self {
            bucket: bucket.into(),
            prefix: format!("{}/", prefix.trim_end_matches('/')),
            region: region.into(),
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            access_key: access_key.into(),
            secret_key: secret_key.into(),
            session_token,
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap_or_default(),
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

    /// Path-style URL; also what MinIO and LocalStack expect.
    fn url(&self, key: &str) -> String {
        format!("{}/{}/{}", self.endpoint, self.bucket, key)
    }
}

/// Percent-encode one S3 path segment for the canonical request.
fn uri_encode(value: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        let keep = byte.is_ascii_alphanumeric()
            || matches!(byte, b'-' | b'_' | b'.' | b'~')
            || (!encode_slash && byte == b'/');
        if keep {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac_sha256(key: &[u8], message: &str) -> Vec<u8> {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("hmac accepts any key length");
    mac.update(message.as_bytes());
    mac.finalize().into_bytes().to_vec()
}

fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(data))
}

/// SigV4 signing inputs shared by the request builder and the unit tests.
struct SigningRequest<'a> {
    method: &'a str,
    url: &'a str,
    region: &'a str,
    access_key: &'a str,
    secret_key: &'a str,
    session_token: Option<&'a str>,
    payload: &'a [u8],
    /// Extra headers to sign and send, e.g. content-type and SSE.
    headers: &'a [(&'a str, &'a str)],
    now: chrono::DateTime<chrono::Utc>,
}

/// Compute the `Authorization` header (and `x-amz-date`) for one request.
fn sigv4_headers(request: &SigningRequest<'_>) -> Vec<(String, String)> {
    let amz_date = request.now.format("%Y%m%dT%H%M%SZ").to_string();
    let date = request.now.format("%Y%m%d").to_string();

    // Canonical URI/query come from the already-encoded URL.
    let without_scheme = request
        .url
        .split_once("://")
        .map_or(request.url, |(_, rest)| rest);
    let path_and_query = without_scheme
        .find('/')
        .map_or("/", |i| &without_scheme[i..]);
    let (raw_path, raw_query) = path_and_query
        .split_once('?')
        .map_or((path_and_query, ""), |(p, q)| (p, q));
    let canonical_uri = raw_path
        .split('/')
        .map(|segment| uri_encode(segment, false))
        .collect::<Vec<_>>()
        .join("/");
    let canonical_uri = if canonical_uri.is_empty() {
        "/".to_string()
    } else {
        canonical_uri
    };
    let canonical_query = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
        .map(|(k, v)| format!("{}={}", uri_encode(k, true), uri_encode(v, true)))
        .collect::<Vec<_>>()
        .join("&");

    let payload_hash = sha256_hex(request.payload);
    let mut signed: Vec<(String, String)> = vec![
        ("host".into(), host_of(request.url)),
        ("x-amz-content-sha256".into(), payload_hash.clone()),
        ("x-amz-date".into(), amz_date.clone()),
    ];
    for (name, value) in request.headers {
        signed.push((name.to_ascii_lowercase(), (*value).to_string()));
    }
    if let Some(token) = request.session_token {
        signed.push(("x-amz-security-token".into(), token.to_string()));
    }
    signed.sort_by(|a, b| a.0.cmp(&b.0));

    let canonical_headers: String = signed
        .iter()
        .map(|(name, value)| {
            format!(
                "{name}:{}
",
                value.trim()
            )
        })
        .collect();
    let signed_headers = signed
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        request.method,
        canonical_uri,
        canonical_query,
        canonical_headers,
        signed_headers,
        payload_hash
    );
    let scope = format!("{date}/{}/s3/aws4_request", request.region);
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let key = format!("AWS4{}", request.secret_key);
    let date_key = hmac_sha256(key.as_bytes(), &date);
    let region_key = hmac_sha256(&date_key, request.region);
    let service_key = hmac_sha256(&region_key, "s3");
    let signing_key = hmac_sha256(&service_key, "aws4_request");
    let signature = hex(&hmac_sha256(&signing_key, &string_to_sign));

    let mut out: Vec<(String, String)> = signed
        .into_iter()
        .filter(|(name, _)| name.starts_with("x-amz-"))
        .collect();
    out.push((
        "authorization".into(),
        format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
            request.access_key
        ),
    ));
    out
}

fn host_of(url: &str) -> String {
    url.split_once("://")
        .map_or(url, |(_, rest)| rest)
        .split('/')
        .next()
        .unwrap_or("")
        .to_string()
}

#[async_trait::async_trait]
impl ExportSink for S3Exporter {
    fn name(&self) -> &'static str {
        "s3"
    }

    async fn send(&self, records: &[serde_json::Value]) -> Result<(), String> {
        let key = self.object_key(chrono::Utc::now());
        let body = records
            .iter()
            .map(|record| record.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let url = self.url(&key);
        let headers = [
            ("content-type", "application/x-ndjson"),
            ("x-amz-server-side-encryption", "AES256"),
        ];
        let signing = SigningRequest {
            method: "PUT",
            url: &url,
            region: &self.region,
            access_key: &self.access_key,
            secret_key: &self.secret_key,
            session_token: self.session_token.as_deref(),
            payload: body.as_bytes(),
            headers: &headers,
            now: chrono::Utc::now(),
        };
        let mut request = self.client.put(&url).body(body.clone());
        for (name, value) in headers {
            request = request.header(name, value);
        }
        for (name, value) in sigv4_headers(&signing) {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("s3 put {}", response.status().as_u16()));
        }
        Ok(())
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
        // Misconfiguration is logged and treated as "no sink" rather than
        // silently dropping or failing every batch at request time.
        Sink::S3 => {
            config.s3_bucket.filter(|b| !b.is_empty()).and_then(
                |bucket| match S3Exporter::from_env(bucket, config.s3_prefix) {
                    Ok(exporter) => Some(Arc::new(exporter) as Arc<dyn ExportSink>),
                    Err(error) => {
                        tracing::warn!(event = "siem_s3_disabled", error = %error);
                        None
                    }
                },
            )
        }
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

    fn s3() -> S3Exporter {
        S3Exporter::new(
            "audit-bucket",
            "llm-gateway/audit",
            "eu-central-1",
            "https://s3.eu-central-1.amazonaws.com",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            None,
        )
    }

    #[test]
    fn s3_keys_are_partitioned_by_date() {
        let exporter = s3();
        let now = chrono::DateTime::parse_from_rfc3339("2026-03-04T05:06:07.089Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let key = exporter.object_key(now);
        assert_eq!(
            key,
            "llm-gateway/audit/2026/03/04/audit-20260304T050607-089.ndjson"
        );
    }

    /// AWS's own published SigV4 test vector (GET Object, us-east-1).
    /// If this signature matches, the canonicalisation is correct.
    #[test]
    fn sigv4_matches_aws_published_test_vector() {
        let url = "https://examplebucket.s3.amazonaws.com/test.txt";
        let headers = [("range", "bytes=0-9")];
        let signing = SigningRequest {
            method: "GET",
            url,
            region: "us-east-1",
            access_key: "AKIAIOSFODNN7EXAMPLE",
            secret_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            session_token: None,
            payload: b"",
            headers: &headers,
            now: chrono::DateTime::parse_from_rfc3339("2013-05-24T00:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc),
        };
        let out = sigv4_headers(&signing);
        let authorization = out
            .iter()
            .find(|(name, _)| name == "authorization")
            .map(|(_, value)| value.clone())
            .expect("authorization header");
        assert_eq!(
            authorization,
            concat!(
                "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, ",
                "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, ",
                "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
            )
        );
        // The date header must match the timestamp that was signed.
        assert!(out
            .iter()
            .any(|(name, value)| name == "x-amz-date" && value == "20130524T000000Z"));
    }

    #[test]
    fn sigv4_session_token_is_signed_and_sent() {
        let signing = SigningRequest {
            method: "PUT",
            url: "https://audit-bucket.s3.eu-central-1.amazonaws.com/a/b.ndjson",
            region: "eu-central-1",
            access_key: "AKIA",
            secret_key: "secret",
            session_token: Some("session-token"),
            payload: b"{}",
            headers: &[],
            now: chrono::Utc::now(),
        };
        let out = sigv4_headers(&signing);
        assert!(out
            .iter()
            .any(|(name, value)| name == "x-amz-security-token" && value == "session-token"));
        let authorization = &out
            .iter()
            .find(|(name, _)| name == "authorization")
            .unwrap()
            .1;
        assert!(authorization.contains("x-amz-security-token"));
    }

    /// Exercise the real `PUT` against a local S3 stand-in: verify the path,
    /// the SigV4 header, SSE-S3, content type and NDJSON body on the wire.
    #[tokio::test]
    async fn s3_upload_puts_ndjson_with_sigv4_and_sse() {
        use std::sync::Mutex as StdMutex;

        #[derive(Clone, Default)]
        struct Captured {
            path: String,
            headers: Vec<(String, String)>,
            body: String,
        }

        let captured = Arc::new(StdMutex::new(Captured::default()));
        let sink = Arc::clone(&captured);
        let app = axum::Router::new().route(
            "/{bucket}/{*key}",
            axum::routing::put(
                move |uri: axum::http::Uri, headers: axum::http::HeaderMap, body: String| {
                    let sink = Arc::clone(&sink);
                    async move {
                        let mut slot = sink.lock().unwrap();
                        slot.path = uri.path().to_string();
                        slot.headers = headers
                            .iter()
                            .map(|(name, value)| {
                                (
                                    name.as_str().to_string(),
                                    value.to_str().unwrap_or_default().to_string(),
                                )
                            })
                            .collect();
                        slot.body = body;
                        axum::http::StatusCode::OK
                    }
                },
            ),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let exporter = S3Exporter::new(
            "audit-bucket",
            "llm-gateway/audit",
            "eu-central-1",
            format!("http://{address}"),
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            None,
        );
        let records = vec![
            serde_json::json!({"id": 1, "action": "request"}),
            serde_json::json!({"id": 2, "action": "request"}),
        ];
        exporter.send(&records).await.expect("upload succeeds");

        let captured = captured.lock().unwrap();
        assert!(
            captured
                .path
                .starts_with("/audit-bucket/llm-gateway/audit/"),
            "unexpected path: {}",
            captured.path
        );
        assert!(captured.path.ends_with(".ndjson"));
        let header = |name: &str| {
            captured
                .headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.clone())
        };
        assert_eq!(
            header("content-type").as_deref(),
            Some("application/x-ndjson")
        );
        assert_eq!(
            header("x-amz-server-side-encryption").as_deref(),
            Some("AES256")
        );
        let authorization = header("authorization").expect("signed request");
        assert!(authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/"));
        assert!(authorization.contains("/eu-central-1/s3/aws4_request"));
        assert!(authorization.contains("SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-server-side-encryption"));
        assert_eq!(
            captured.body.trim_end(),
            "{\"id\":1,\"action\":\"request\"}\n{\"id\":2,\"action\":\"request\"}"
        );
        // Exactly one PUT, to one object.
        assert_eq!(captured.body.lines().count(), 2);
    }

    #[tokio::test]
    async fn s3_upload_surfaces_failed_status() {
        let app = axum::Router::new().route(
            "/{bucket}/{*key}",
            axum::routing::put(|| async { axum::http::StatusCode::FORBIDDEN }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let exporter = S3Exporter::new(
            "b",
            "p",
            "eu-central-1",
            format!("http://{address}"),
            "key",
            "secret",
            None,
        );
        let error = exporter
            .send(&[serde_json::json!({"id": 1})])
            .await
            .expect_err("403 must fail the batch");
        assert!(error.contains("403"), "unexpected error: {error}");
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
