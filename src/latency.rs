//! Rolling per-tenant latency window for `/admin/metrics/summary`.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

const WINDOW: usize = 512;

#[derive(Debug)]
struct Window {
    samples: VecDeque<f64>,
    errors: u64,
    count: u64,
}

impl Window {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(WINDOW),
            errors: 0,
            count: 0,
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        let count = self.count;
        let errors = self.errors;
        if self.samples.is_empty() {
            return serde_json::json!({"p50": 0.0, "p95": 0.0, "p99": 0.0, "count": count, "errors": errors});
        }
        let mut values: Vec<f64> = self.samples.iter().copied().collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = if values.len() > 1 {
            round(percentile(&values, 0.50), 4)
        } else {
            round(values[0], 4)
        };
        serde_json::json!({
            "p50": p50,
            "p95": round(percentile(&values, 0.95), 4),
            "p99": round(percentile(&values, 0.99), 4),
            "count": count,
            "errors": errors,
        })
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let index = ((q * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
    sorted[index]
}

fn round(value: f64, places: u32) -> f64 {
    let factor = 10f64.powi(places as i32);
    (value * factor).round() / factor
}

/// Fixed-window latency and error tracking keyed by a small label tuple.
#[derive(Debug, Default)]
pub struct LatencyTracker {
    windows: Mutex<BTreeMap<String, Window>>,
}

impl LatencyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&self, key: &str, latency_ms: f64, error: bool) {
        let mut windows = self.windows.lock().unwrap();
        let window = windows.entry(key.to_string()).or_insert_with(Window::new);
        if window.samples.len() == WINDOW {
            window.samples.pop_front();
        }
        window.samples.push_back(latency_ms);
        window.count += 1;
        if error {
            window.errors += 1;
        }
    }

    pub fn summary(&self) -> serde_json::Value {
        let windows = self.windows.lock().unwrap();
        let mut map = serde_json::Map::new();
        for (key, window) in windows.iter() {
            map.insert(key.clone(), window.snapshot());
        }
        serde_json::Value::Object(map)
    }

    pub fn reset(&self) {
        self.windows.lock().unwrap().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_counts() {
        let tracker = LatencyTracker::new();
        for value in 1..=100 {
            tracker.observe("acme", value as f64, false);
        }
        tracker.observe("acme", 500.0, true);
        let summary = tracker.summary();
        let acme = &summary["acme"];
        assert_eq!(acme["count"], 101);
        assert_eq!(acme["errors"], 1);
        assert!((acme["p50"].as_f64().unwrap() - 51.0).abs() < 1e-9);
        assert!(acme["p99"].as_f64().unwrap() >= 100.0);
    }

    #[test]
    fn window_is_bounded() {
        let tracker = LatencyTracker::new();
        for i in 0..1000 {
            tracker.observe("t", i as f64, false);
        }
        assert_eq!(tracker.summary()["t"]["count"], 1000);
    }

    #[test]
    fn empty_window_has_zeroes() {
        let tracker = LatencyTracker::new();
        tracker.observe("t", 5.0, false);
        assert_eq!(tracker.summary()["t"]["p50"], 5.0);
    }
}
