//! Prometheus metrics with bounded labels, hand-written for exact name parity.
//!
//! Label values that a client can influence are *canonicalised* before they
//! reach a series, because Prometheus stores one time series per distinct label
//! set: a caller sending `{"model": "<random uuid>"}` on every request would
//! otherwise create unbounded series and eventually OOM the scraper. Model
//! names collapse onto the price table (or `other`); every other label comes
//! from operator config or a fixed enum. As a defence in depth, a metric also
//! stops creating new series past [`MAX_SERIES_PER_METRIC`] and folds the
//! overflow into a single `overflow` series so totals stay accurate.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::usage::canonical_model_name;

pub const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
pub const TTFT_BUCKETS: &[f64] = &[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];

/// Hard ceiling on distinct series per metric.
///
/// With canonicalised model labels this should never be reached: it exists so a
/// future call site cannot accidentally reopen the cardinality hole.
pub const MAX_SERIES_PER_METRIC: usize = 1_000;
/// Label value used once a metric is at its series ceiling.
pub const OVERFLOW_LABEL: &str = "overflow";
/// Label value for a model the price table does not recognise.
pub const OTHER_MODEL_LABEL: &str = "other";
/// Longest label value kept verbatim; anything longer is truncated.
const MAX_LABEL_LEN: usize = 64;

const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

#[derive(Debug, Default, Clone)]
struct Metric {
    help: String,
    kind: &'static str,
    label_names: Vec<&'static str>,
    series: BTreeMap<Vec<String>, Series>,
    buckets: &'static [f64],
    /// Samples recorded after the series ceiling was reached.
    overflowed: u64,
}

#[derive(Debug, Clone, Default)]
struct Series {
    value: f64,
    /// Histogram cumulative bucket counts plus sum/count.
    bucket_counts: Vec<f64>,
    sum: f64,
    count: f64,
}

/// Map an arbitrary model string onto a bounded label value.
///
/// Dated snapshots collapse to their table entry (`gpt-4o-2024-08-06` →
/// `gpt-4o`) and anything unknown becomes `other`, so the label set is bounded
/// by the price table rather than by client input.
pub fn model_label(model: &str) -> Cow<'_, str> {
    match canonical_model_name(model) {
        Some(name) => Cow::Borrowed(name),
        None => Cow::Borrowed(OTHER_MODEL_LABEL),
    }
}

/// Clamp a label value so a stray long string cannot bloat the exposition.
fn clamp_label(value: &str) -> Cow<'_, str> {
    if value.len() <= MAX_LABEL_LEN && !value.chars().any(|c| c.is_control()) {
        return Cow::Borrowed(value);
    }
    let clamped: String = value
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_LABEL_LEN)
        .collect();
    Cow::Owned(clamped)
}

/// Label set for the series that absorbs everything past the ceiling.
///
/// The first label (always the tenant) is preserved so per-tenant visibility
/// survives with no extra cardinality; the rest collapse to `overflow`.
fn fold_to_overflow(label_names: &[&str], labels: &[&str]) -> Vec<String> {
    let tenant = clamp_label(labels.first().copied().unwrap_or(OVERFLOW_LABEL)).into_owned();
    label_names
        .iter()
        .enumerate()
        .map(|(index, _)| {
            if index == 0 {
                tenant.clone()
            } else {
                OVERFLOW_LABEL.to_string()
            }
        })
        .collect()
}

/// One completed request, as consumed by [`Metrics::record_request`].
///
/// A struct keeps the eleven correlated fields together and makes call sites
/// self-documenting rather than a wall of positional arguments.
#[derive(Debug, Clone, Copy)]
pub struct RequestMetrics<'a> {
    pub tenant: &'a str,
    pub model: &'a str,
    pub provider: &'a str,
    pub streaming: bool,
    pub status: u16,
    pub latency_s: f64,
    pub cache: &'a str,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cost_usd: f64,
    pub error_code: Option<&'a str>,
}

/// Container for every metric the gateway emits.
#[derive(Debug, Default)]
pub struct Metrics {
    inner: Mutex<BTreeMap<&'static str, Metric>>,
}

impl Metrics {
    pub fn build() -> Self {
        let metrics = Metrics::default();
        {
            let mut inner = metrics.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut add = |name: &'static str,
                           help: &str,
                           kind: &'static str,
                           labels: Vec<&'static str>,
                           buckets: &'static [f64]| {
                inner.insert(
                    name,
                    Metric {
                        help: help.to_string(),
                        kind,
                        label_names: labels,
                        series: BTreeMap::new(),
                        buckets,
                        overflowed: 0,
                    },
                );
            };
            add(
                "gateway_requests_total",
                "Total proxied requests.",
                "counter",
                vec!["tenant", "model", "provider", "stream", "status"],
                &[],
            );
            add(
                "gateway_errors_total",
                "Requests that ended in an error, by stable error code.",
                "counter",
                vec!["tenant", "code"],
                &[],
            );
            add(
                "gateway_request_duration_seconds",
                "End-to-end gateway latency.",
                "histogram",
                vec!["tenant", "model", "stream", "cache"],
                LATENCY_BUCKETS,
            );
            add(
                "gateway_time_to_first_token_seconds",
                "Time from request receipt to first streamed token.",
                "histogram",
                vec!["tenant", "provider"],
                TTFT_BUCKETS,
            );
            add(
                "gateway_active_streams",
                "Streams currently open.",
                "gauge",
                vec!["tenant"],
                &[],
            );
            add(
                "gateway_inflight_requests",
                "Requests currently being processed.",
                "gauge",
                vec!["tenant"],
                &[],
            );
            add(
                "gateway_tokens_total",
                "Tokens consumed, by direction.",
                "counter",
                vec!["tenant", "model", "provider", "kind"],
                &[],
            );
            add(
                "gateway_cost_usd_total",
                "Estimated upstream spend in USD.",
                "counter",
                vec!["tenant", "model", "provider"],
                &[],
            );
            add(
                "gateway_provider_fallbacks_total",
                "Times a request moved past the first-choice provider.",
                "counter",
                vec!["tenant", "from_provider", "to_provider"],
                &[],
            );
            add(
                "gateway_cache_operations_total",
                "Cache lookups and stores.",
                "counter",
                vec!["kind", "result"],
                &[],
            );
            add(
                "gateway_embedding_requests_total",
                "Semantic-cache embedding attempts by outcome and vector space.",
                "counter",
                vec!["result", "space"],
                &[],
            );
            add(
                "gateway_storage_shared",
                "1 when state is shared via Redis, 0 when it is process-local memory.",
                "gauge",
                vec![],
                &[],
            );
            add(
                "gateway_storage_degraded",
                "1 when Redis was configured but the process fell back to memory.",
                "gauge",
                vec![],
                &[],
            );
            add(
                "gateway_guardrail_blocks_total",
                "Requests blocked by a guardrail.",
                "counter",
                vec!["tenant", "category", "action"],
                &[],
            );
            add(
                "gateway_pii_redactions_total",
                "PII spans redacted, by category.",
                "counter",
                vec!["tenant", "category"],
                &[],
            );
            add(
                "gateway_budget_rejections_total",
                "Requests rejected with HTTP 402.",
                "counter",
                vec!["tenant"],
                &[],
            );
            add(
                "gateway_rate_limit_rejections_total",
                "Requests rejected with HTTP 429.",
                "counter",
                vec!["tenant"],
                &[],
            );
            add(
                "gateway_circuit_breaker_state",
                "Breaker state: 0 closed, 1 half-open, 2 open.",
                "gauge",
                vec!["tenant", "provider"],
                &[],
            );
            add(
                "gateway_upstream_duration_seconds",
                "Time spent waiting on the upstream provider.",
                "histogram",
                vec!["provider", "model"],
                LATENCY_BUCKETS,
            );
            add(
                "gateway_secret_resolutions_total",
                "Credential lookups by backend.",
                "counter",
                vec!["backend", "result"],
                &[],
            );
            add(
                "gateway_siem_exported_total",
                "Audit records shipped to the SIEM.",
                "counter",
                vec!["sink"],
                &[],
            );
            add(
                "gateway_siem_dropped_total",
                "Audit records dropped (buffer full or export failure).",
                "counter",
                vec!["sink"],
                &[],
            );
        }
        metrics
    }

    /// Resolve label values for `name`, enforcing the series ceiling.
    ///
    /// Returns `None` only when the metric is unknown. Past the ceiling the
    /// label values that a client can influence are folded into a single
    /// `overflow` series, so totals stay additive instead of silently dropping
    /// samples. Gauges are exempt: their keys come from operator config.
    fn label_key(&self, metric: &mut Metric, labels: &[&str]) -> Option<Vec<String>> {
        let normalized: Vec<String> = labels
            .iter()
            .map(|label| clamp_label(label).into_owned())
            .collect();
        if metric.series.contains_key(&normalized) || metric.kind == "gauge" {
            return Some(normalized);
        }
        if metric.series.len() >= MAX_SERIES_PER_METRIC {
            metric.overflowed = metric.overflowed.saturating_add(1);
            return Some(fold_to_overflow(&metric.label_names, labels));
        }
        Some(normalized)
    }

    fn with_series<F: FnOnce(&mut Series)>(&self, name: &str, labels: &[&str], f: F) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(metric) = inner.get_mut(name) else {
            return;
        };
        let Some(key) = self.label_key(metric, labels) else {
            return;
        };
        let buckets_len = metric.buckets.len();
        let entry = metric.series.entry(key).or_insert_with(|| Series {
            bucket_counts: vec![0.0; buckets_len],
            ..Default::default()
        });
        f(entry);
    }

    fn inc(&self, name: &str, labels: &[&str], value: f64) {
        self.with_series(name, labels, |series| series.value += value);
    }

    fn set(&self, name: &str, labels: &[&str], value: f64) {
        self.with_series(name, labels, |series| series.value = value);
    }

    fn observe(&self, name: &str, labels: &[&str], value: f64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(metric) = inner.get_mut(name) else {
            return;
        };
        if metric.kind != "histogram" {
            return;
        }
        let buckets = metric.buckets;
        let Some(key) = self.label_key(metric, labels) else {
            return;
        };
        let entry = metric.series.entry(key).or_insert_with(|| Series {
            bucket_counts: vec![0.0; buckets.len()],
            ..Default::default()
        });
        if entry.bucket_counts.len() != buckets.len() {
            entry.bucket_counts = vec![0.0; buckets.len()];
        }
        for (index, bound) in buckets.iter().enumerate() {
            if value <= *bound {
                entry.bucket_counts[index] += 1.0;
            }
        }
        entry.sum += value;
        entry.count += 1.0;
    }

    pub fn record_request(&self, sample: &RequestMetrics<'_>) {
        let model = model_label(sample.model);
        let stream = if sample.streaming { "true" } else { "false" };
        let provider = if sample.provider.is_empty() {
            "none"
        } else {
            sample.provider
        };
        self.inc(
            "gateway_requests_total",
            &[
                sample.tenant,
                &model,
                provider,
                stream,
                &sample.status.to_string(),
            ],
            1.0,
        );
        self.observe(
            "gateway_request_duration_seconds",
            &[sample.tenant, &model, stream, sample.cache],
            sample.latency_s,
        );
        if let Some(code) = sample.error_code {
            self.inc("gateway_errors_total", &[sample.tenant, code], 1.0);
        }
        if sample.prompt_tokens > 0 {
            self.inc(
                "gateway_tokens_total",
                &[sample.tenant, &model, provider, "prompt"],
                sample.prompt_tokens as f64,
            );
        }
        if sample.completion_tokens > 0 {
            self.inc(
                "gateway_tokens_total",
                &[sample.tenant, &model, provider, "completion"],
                sample.completion_tokens as f64,
            );
        }
        if sample.cost_usd != 0.0 {
            self.inc(
                "gateway_cost_usd_total",
                &[sample.tenant, &model, provider],
                sample.cost_usd,
            );
        }
    }

    pub fn set_breaker_state(&self, tenant: &str, provider: &str, state: &str) {
        let value = match state {
            "closed" => 0.0,
            "half_open" => 1.0,
            "open" => 2.0,
            _ => 0.0,
        };
        self.set("gateway_circuit_breaker_state", &[tenant, provider], value);
    }

    pub fn inc_guardrail_block(&self, tenant: &str, category: &str, action: &str) {
        self.inc(
            "gateway_guardrail_blocks_total",
            &[tenant, category, action],
            1.0,
        );
    }

    pub fn inc_pii_redaction(&self, tenant: &str, category: &str, count: i64) {
        if count > 0 {
            self.inc(
                "gateway_pii_redactions_total",
                &[tenant, category],
                count as f64,
            );
        }
    }

    pub fn inc_cache_operation(&self, kind: &str, result: &str) {
        self.inc("gateway_cache_operations_total", &[kind, result], 1.0);
    }

    /// Publish whether cross-replica state is shared (1) or local (0).
    pub fn set_storage_backend(&self, redis: bool) {
        self.set("gateway_storage_shared", &[], if redis { 1.0 } else { 0.0 });
    }

    /// Publish whether the process is running in a degraded fallback mode.
    pub fn set_degraded(&self, degraded: u8) {
        self.set("gateway_storage_degraded", &[], degraded as f64);
    }

    /// Embedding attempts for the semantic cache, by outcome and vector space.
    ///
    /// `result` is `ok`, `error` (upstream failure/timeout), `invalid` (bad
    /// vector or dimension mismatch) or `hashing` (fallback served the lookup).
    pub fn inc_embedding(&self, result: &str, space: &str) {
        self.inc("gateway_embedding_requests_total", &[result, space], 1.0);
    }

    pub fn inc_fallback(&self, tenant: &str, from: &str, to: &str) {
        self.inc("gateway_provider_fallbacks_total", &[tenant, from, to], 1.0);
    }

    pub fn inc_budget_rejection(&self, tenant: &str) {
        self.inc("gateway_budget_rejections_total", &[tenant], 1.0);
    }

    /// Concurrency rejections use `code="concurrency_limit"` on `gateway_errors_total`.
    pub fn inc_concurrency_rejection(&self, tenant: &str) {
        self.inc("gateway_errors_total", &[tenant, "concurrency_limit"], 1.0);
    }

    pub fn inc_rate_limit_rejection(&self, tenant: &str) {
        self.inc("gateway_rate_limit_rejections_total", &[tenant], 1.0);
    }

    pub fn inc_secret_resolution(&self, backend: &str, result: &str) {
        self.inc("gateway_secret_resolutions_total", &[backend, result], 1.0);
    }

    pub fn inc_siem_exported(&self, sink: &str, count: i64) {
        self.inc("gateway_siem_exported_total", &[sink], count as f64);
    }

    pub fn inc_siem_dropped(&self, sink: &str, count: i64) {
        self.inc("gateway_siem_dropped_total", &[sink], count as f64);
    }

    pub fn observe_ttft(&self, tenant: &str, provider: &str, seconds: f64) {
        self.observe(
            "gateway_time_to_first_token_seconds",
            &[
                tenant,
                if provider.is_empty() {
                    "none"
                } else {
                    provider
                },
            ],
            seconds,
        );
    }

    pub fn observe_upstream(&self, provider: &str, model: &str, seconds: f64) {
        let model = model_label(model);
        self.observe(
            "gateway_upstream_duration_seconds",
            &[provider, &model],
            seconds,
        );
    }

    /// Count a stream the client abandoned before the upstream finished.
    pub fn record_client_disconnect(&self, tenant: &str) {
        self.inc("gateway_errors_total", &[tenant, "client_disconnect"], 1.0);
    }

    pub fn inc_active_stream(&self, tenant: &str, delta: f64) {
        self.inc("gateway_active_streams", &[tenant], delta);
    }

    /// Decrement the open-stream gauge, never below zero.
    ///
    /// The gauge is a count, not a signed balance: a missed increment (for
    /// example a stream dropped before its first poll) must not leave a
    /// negative value that later masks real leaks.
    pub fn dec_active_stream(&self, tenant: &str) {
        self.with_series("gateway_active_streams", &[tenant], |series| {
            series.value = (series.value - 1.0).max(0.0);
        });
    }

    pub fn set_inflight(&self, tenant: &str, value: f64) {
        self.set("gateway_inflight_requests", &[tenant], value);
    }

    /// Render the Prometheus text exposition payload.
    pub fn render(&self) -> (String, &'static str) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = String::new();
        for (name, metric) in inner.iter() {
            out.push_str(&format!("# HELP {name} {}\n", metric.help));
            out.push_str(&format!("# TYPE {name} {}\n", metric.kind));
            if metric.overflowed > 0 {
                // Visible rather than silent: the series ceiling was hit.
                out.push_str(&format!(
                    "# NOTE {name} folded {} samples into the overflow series\n",
                    metric.overflowed
                ));
            }
            for (labels, series) in &metric.series {
                let pairs: Vec<String> = metric
                    .label_names
                    .iter()
                    .zip(labels.iter())
                    .map(|(key, value)| format!("{}=\"{}\"", key, escape(value)))
                    .collect();
                let label_text = if pairs.is_empty() {
                    String::new()
                } else {
                    format!("{{{}}}", pairs.join(","))
                };
                match metric.kind {
                    "histogram" => {
                        for (index, bound) in metric.buckets.iter().enumerate() {
                            let cumulative = series.bucket_counts[index];
                            let mut bucket_pairs = pairs.clone();
                            bucket_pairs.push(format!("le=\"{}\"", format_bound(*bound)));
                            out.push_str(&format!(
                                "{name}_bucket{{{}}} {}\n",
                                bucket_pairs.join(","),
                                format_value(cumulative)
                            ));
                        }
                        let mut inf_pairs = pairs.clone();
                        inf_pairs.push("le=\"+Inf\"".to_string());
                        out.push_str(&format!(
                            "{name}_bucket{{{}}} {}\n",
                            inf_pairs.join(","),
                            format_value(series.count)
                        ));
                        out.push_str(&format!(
                            "{name}_sum{label_text} {}\n",
                            format_value(series.sum)
                        ));
                        out.push_str(&format!(
                            "{name}_count{label_text} {}\n",
                            format_value(series.count)
                        ));
                    }
                    _ => {
                        out.push_str(&format!(
                            "{name}{label_text} {}\n",
                            format_value(series.value)
                        ));
                    }
                }
            }
        }
        (out, CONTENT_TYPE)
    }
}

fn format_bound(bound: f64) -> String {
    if bound == bound.trunc() {
        format!("{bound:.1}")
    } else {
        format!("{bound}")
    }
}

fn format_value(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_contains_help_type_and_buckets() {
        let metrics = Metrics::build();
        metrics.record_request(&RequestMetrics {
            tenant: "acme",
            model: "gpt-4o",
            provider: "openai",
            streaming: false,
            status: 200,
            latency_s: 0.12,
            cache: "miss",
            prompt_tokens: 11,
            completion_tokens: 7,
            cost_usd: 0.001,
            error_code: None,
        });
        let (body, content_type) = metrics.render();
        assert_eq!(content_type, CONTENT_TYPE);
        assert!(body.contains("# TYPE gateway_requests_total counter"));
        assert!(body.contains("gateway_request_duration_seconds_bucket{tenant=\"acme\",model=\"gpt-4o\",stream=\"false\",cache=\"miss\",le=\"0.1\"}"));
        assert!(body.contains("gateway_request_duration_seconds_count"));
        assert!(body.contains("gateway_tokens_total{tenant=\"acme\",model=\"gpt-4o\",provider=\"openai\",kind=\"prompt\"} 11"));
        assert!(!body.contains("Say hello"));
    }

    #[test]
    fn breaker_state_mapping() {
        let metrics = Metrics::build();
        metrics.set_breaker_state("acme", "openai", "open");
        metrics.set_breaker_state("acme", "gemini", "half_open");
        let body = metrics.render().0;
        assert!(
            body.contains("gateway_circuit_breaker_state{tenant=\"acme\",provider=\"openai\"} 2")
        );
        assert!(
            body.contains("gateway_circuit_breaker_state{tenant=\"acme\",provider=\"gemini\"} 1")
        );
    }

    #[test]
    fn histogram_buckets_are_cumulative() {
        let metrics = Metrics::build();
        metrics.observe(
            "gateway_request_duration_seconds",
            &["t", "m", "false", "miss"],
            0.06,
        );
        metrics.observe(
            "gateway_request_duration_seconds",
            &["t", "m", "false", "miss"],
            0.2,
        );
        let body = metrics.render().0;
        assert!(body.contains("le=\"0.05\"} 0"));
        assert!(body.contains("le=\"0.1\"} 1"));
        assert!(body.contains("le=\"0.25\"} 2"));
        assert!(body.contains("gateway_request_duration_seconds_count{") && body.contains("} 2"));
    }

    fn sample(model: &str) -> RequestMetrics<'_> {
        RequestMetrics {
            tenant: "acme",
            model,
            provider: "openai",
            streaming: false,
            status: 200,
            latency_s: 0.01,
            cache: "miss",
            prompt_tokens: 1,
            completion_tokens: 1,
            cost_usd: 0.0,
            error_code: None,
        }
    }

    #[test]
    fn unknown_and_dated_models_collapse_to_bounded_labels() {
        assert_eq!(model_label("gpt-4o-2024-08-06"), "gpt-4o");
        assert_eq!(
            model_label("claude-3-5-sonnet-20241022"),
            "claude-3-5-sonnet"
        );
        assert_eq!(model_label("totally-made-up-model"), OTHER_MODEL_LABEL);
        assert_eq!(model_label(""), OTHER_MODEL_LABEL);

        let metrics = Metrics::build();
        metrics.record_request(&sample("gpt-4o-2024-08-06"));
        metrics.record_request(&sample("unknown-model-xyz"));
        let body = metrics.render().0;
        assert!(body.contains("model=\"gpt-4o\""));
        assert!(body.contains("model=\"other\""));
        assert!(!body.contains("2024-08-06"));
        assert!(!body.contains("unknown-model-xyz"));
    }

    #[test]
    fn client_supplied_model_names_cannot_explode_cardinality() {
        let metrics = Metrics::build();
        // A caller rotating model names must not create one series per request.
        for index in 0..5_000 {
            metrics.record_request(&sample(&format!("attacker-model-{index}")));
        }
        let body = metrics.render().0;
        let request_series = body
            .lines()
            .filter(|line| line.starts_with("gateway_requests_total{"))
            .count();
        assert!(
            request_series <= MAX_SERIES_PER_METRIC,
            "unbounded series count: {request_series}"
        );
        // Everything landed on the single `other` series, so the total is exact.
        assert!(body.contains(
            "gateway_requests_total{tenant=\"acme\",model=\"other\",provider=\"openai\",stream=\"false\",status=\"200\"} 5000"
        ));
        assert!(!body.contains("attacker-model-"));
    }

    #[test]
    fn series_ceiling_folds_overflow_and_keeps_totals() {
        let metrics = Metrics::build();
        // Fill with distinct labels via the internal path, bypassing model
        // canonicalisation to exercise the ceiling itself.
        for index in 0..(MAX_SERIES_PER_METRIC + 25) {
            metrics.inc(
                "gateway_errors_total",
                &["acme", &format!("code-{index}")],
                1.0,
            );
        }
        let body = metrics.render().0;
        let series = body
            .lines()
            .filter(|line| line.starts_with("gateway_errors_total{"))
            .count();
        assert_eq!(series, MAX_SERIES_PER_METRIC + 1, "overflow series missing");
        assert!(body.contains("# NOTE gateway_errors_total folded 25 samples"));
        assert!(body.contains("gateway_errors_total{tenant=\"acme\",code=\"overflow\"} 25"));
    }

    #[test]
    fn long_and_control_character_labels_are_clamped() {
        let metrics = Metrics::build();
        let long = "x".repeat(MAX_LABEL_LEN + 50);
        metrics.inc("gateway_errors_total", &["acme", &long], 1.0);
        metrics.inc("gateway_errors_total", &["acme", "bad\nlabel\u{0}"], 1.0);
        let body = metrics.render().0;
        assert!(!body.contains(&long));
        assert!(!body.contains("bad\nlabel"));
        assert!(body.contains(&format!("code=\"{}\"", "x".repeat(MAX_LABEL_LEN))));
    }

    #[test]
    fn label_values_are_escaped() {
        let metrics = Metrics::build();
        metrics.inc("gateway_errors_total", &["t\"x", "bad"], 1.0);
        assert!(metrics.render().0.contains("tenant=\"t\\\"x\""));
    }
}
