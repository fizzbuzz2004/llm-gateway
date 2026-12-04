//! Prometheus metrics with bounded labels, hand-written for exact name parity.
use std::collections::BTreeMap;
use std::sync::Mutex;

pub const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
pub const TTFT_BUCKETS: &[f64] = &[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];

const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

#[derive(Debug, Default)]
struct Metric {
    help: String,
    kind: &'static str,
    label_names: Vec<&'static str>,
    series: BTreeMap<Vec<String>, Series>,
    buckets: &'static [f64],
}

#[derive(Debug, Clone, Default)]
struct Series {
    value: f64,
    /// Histogram cumulative bucket counts plus sum/count.
    bucket_counts: Vec<f64>,
    sum: f64,
    count: f64,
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
            let mut inner = metrics.inner.lock().unwrap();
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

    fn with_series<F: FnOnce(&mut Series)>(&self, name: &str, labels: &[&str], f: F) {
        let mut inner = self.inner.lock().unwrap();
        let Some(metric) = inner.get_mut(name) else {
            return;
        };
        let key: Vec<String> = labels.iter().map(|l| l.to_string()).collect();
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
        let mut inner = self.inner.lock().unwrap();
        let Some(metric) = inner.get_mut(name) else {
            return;
        };
        if metric.kind != "histogram" {
            return;
        }
        let buckets = metric.buckets;
        let key: Vec<String> = labels.iter().map(|l| l.to_string()).collect();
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
                sample.model,
                provider,
                stream,
                &sample.status.to_string(),
            ],
            1.0,
        );
        self.observe(
            "gateway_request_duration_seconds",
            &[sample.tenant, sample.model, stream, sample.cache],
            sample.latency_s,
        );
        if let Some(code) = sample.error_code {
            self.inc("gateway_errors_total", &[sample.tenant, code], 1.0);
        }
        if sample.prompt_tokens > 0 {
            self.inc(
                "gateway_tokens_total",
                &[sample.tenant, sample.model, provider, "prompt"],
                sample.prompt_tokens as f64,
            );
        }
        if sample.completion_tokens > 0 {
            self.inc(
                "gateway_tokens_total",
                &[sample.tenant, sample.model, provider, "completion"],
                sample.completion_tokens as f64,
            );
        }
        if sample.cost_usd != 0.0 {
            self.inc(
                "gateway_cost_usd_total",
                &[sample.tenant, sample.model, provider],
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
        self.observe(
            "gateway_upstream_duration_seconds",
            &[provider, model],
            seconds,
        );
    }

    pub fn inc_active_stream(&self, tenant: &str, delta: f64) {
        self.inc("gateway_active_streams", &[tenant], delta);
    }

    pub fn set_inflight(&self, tenant: &str, value: f64) {
        self.set("gateway_inflight_requests", &[tenant], value);
    }

    /// Render the Prometheus text exposition payload.
    pub fn render(&self) -> (String, &'static str) {
        let inner = self.inner.lock().unwrap();
        let mut out = String::new();
        for (name, metric) in inner.iter() {
            out.push_str(&format!("# HELP {name} {}\n", metric.help));
            out.push_str(&format!("# TYPE {name} {}\n", metric.kind));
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

    #[test]
    fn label_values_are_escaped() {
        let metrics = Metrics::build();
        metrics.inc("gateway_errors_total", &["t\"x", "bad"], 1.0);
        assert!(metrics.render().0.contains("tenant=\"t\\\"x\""));
    }
}
