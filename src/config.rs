use std::path::PathBuf;

/// Typed, validated gateway settings sourced from `GATEWAY_*` environment variables.
#[derive(Debug, Clone)]
pub struct Settings {
    pub app_name: String,
    pub environment: String,
    pub debug: bool,
    pub log_level: String,
    pub host: String,
    pub port: u16,
    pub request_timeout_seconds: f64,
    pub connect_timeout_seconds: f64,

    pub tenants_file: PathBuf,

    pub redis_url: Option<String>,
    pub redis_prefix: String,
    pub usage_ttl_seconds: u64,

    pub rate_limit_enabled: bool,
    pub default_burst: i64,
    pub default_rate_per_second: f64,

    pub pii_redaction_enabled: bool,
    pub pii_block_instead_of_redact: bool,
    pub pii_policy_file: Option<PathBuf>,
    pub pii_salt: String,
    pub pii_scan_fields: Vec<String>,

    pub breaker_failure_threshold: u32,
    pub breaker_recovery_seconds: f64,
    pub breaker_half_open_max_calls: u32,
    pub max_retries: u32,
    pub retry_backoff_seconds: f64,

    pub openai_base_url: String,
    pub anthropic_base_url: String,
    pub gemini_base_url: String,
    pub anthropic_version: String,

    pub metrics_enabled: bool,
    pub otel_endpoint: Option<String>,
    pub otel_service_name: String,
    pub otel_sample_ratio: f64,
    pub otel_console_export: bool,

    pub cache_enabled: bool,
    pub cache_default_ttl_seconds: i64,
    pub cache_semantic_enabled: bool,
    pub cache_similarity_threshold: f64,
    /// Optional OpenAI-compatible `/v1/embeddings` endpoint for dense vectors.
    pub embedding_base_url: Option<String>,
    pub embedding_api_key: Option<String>,
    pub embedding_model: String,
    pub embedding_dimensions: usize,
    pub embedding_timeout_seconds: f64,

    pub guardrails_enabled: bool,
    pub guardrails_default_profile: String,

    pub default_max_concurrent_requests: i64,

    pub secrets_backend: String,
    pub vault_address: Option<String>,
    pub vault_token: Option<String>,
    pub vault_mount: String,
    pub aws_region: Option<String>,
    pub secrets_ttl_seconds: u64,
    pub secrets_strict: bool,

    pub siem_sink: String,
    pub siem_url: Option<String>,
    pub siem_token: Option<String>,
    pub siem_splunk_hec: bool,
    pub siem_file_path: Option<String>,
    pub siem_s3_bucket: Option<String>,
    pub siem_s3_prefix: String,
    pub siem_batch_size: usize,
    pub siem_flush_interval_seconds: f64,

    pub admin_api_key: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            app_name: "llm-gateway".into(),
            environment: "development".into(),
            debug: false,
            log_level: "INFO".into(),
            host: "0.0.0.0".into(),
            port: 8080,
            request_timeout_seconds: 60.0,
            connect_timeout_seconds: 10.0,
            tenants_file: PathBuf::from("config/tenants.yaml"),
            redis_url: None,
            redis_prefix: "llmgw".into(),
            usage_ttl_seconds: 60 * 60 * 24 * 40,
            rate_limit_enabled: true,
            default_burst: 60,
            default_rate_per_second: 10.0,
            pii_redaction_enabled: true,
            pii_block_instead_of_redact: false,
            pii_policy_file: None,
            pii_salt: "llm-gateway-pii".into(),
            pii_scan_fields: vec!["messages".into(), "prompt".into(), "input".into()],
            breaker_failure_threshold: 5,
            breaker_recovery_seconds: 30.0,
            breaker_half_open_max_calls: 1,
            max_retries: 1,
            retry_backoff_seconds: 0.25,
            openai_base_url: "https://api.openai.com".into(),
            anthropic_base_url: "https://api.anthropic.com".into(),
            gemini_base_url: "https://generativelanguage.googleapis.com".into(),
            anthropic_version: "2023-06-01".into(),
            metrics_enabled: true,
            otel_endpoint: None,
            otel_service_name: "llm-gateway".into(),
            otel_sample_ratio: 1.0,
            otel_console_export: false,
            cache_enabled: true,
            cache_default_ttl_seconds: 300,
            cache_semantic_enabled: true,
            cache_similarity_threshold: 0.92,
            embedding_base_url: None,
            embedding_api_key: None,
            embedding_model: "text-embedding-3-small".into(),
            embedding_dimensions: 0,
            embedding_timeout_seconds: 5.0,
            guardrails_enabled: true,
            guardrails_default_profile: "balanced".into(),
            default_max_concurrent_requests: 64,
            secrets_backend: "env".into(),
            vault_address: None,
            vault_token: None,
            vault_mount: "secret".into(),
            aws_region: None,
            secrets_ttl_seconds: 300,
            secrets_strict: false,
            siem_sink: "none".into(),
            siem_url: None,
            siem_token: None,
            siem_splunk_hec: false,
            siem_file_path: None,
            siem_s3_bucket: None,
            siem_s3_prefix: "llm-gateway/audit/".into(),
            siem_batch_size: 100,
            siem_flush_interval_seconds: 5.0,
            admin_api_key: None,
        }
    }
}

impl Settings {
    pub fn is_production(&self) -> bool {
        matches!(
            self.environment.to_lowercase().as_str(),
            "production" | "prod"
        )
    }

    /// Build settings from the environment, optionally reading a `.env` file.
    pub fn from_env() -> Self {
        let mut settings = Settings::default();
        if let Ok(text) = std::fs::read_to_string(".env") {
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((key, value)) = line.split_once('=') {
                    let key = key.trim();
                    let value = value.trim().trim_matches('"').trim_matches('\'');
                    if key.starts_with("GATEWAY_") && std::env::var(key).is_err() {
                        std::env::set_var(key, value);
                    }
                }
            }
        }
        settings.apply_env(|key| std::env::var(key).ok());
        settings
    }

    /// Apply environment overrides through a lookup function (testable).
    pub fn apply_env<F: Fn(&str) -> Option<String>>(&mut self, get: F) {
        macro_rules! s {
            ($field:ident, $name:literal) => {
                if let Some(v) = get(concat!("GATEWAY_", $name)) {
                    self.$field = v;
                }
            };
        }
        macro_rules! b {
            ($field:ident, $name:literal) => {
                if let Some(v) = get(concat!("GATEWAY_", $name)) {
                    self.$field = parse_bool(&v);
                }
            };
        }
        macro_rules! n {
            ($field:ident, $name:literal, $ty:ty) => {
                if let Some(v) = get(concat!("GATEWAY_", $name)) {
                    if let Ok(parsed) = v.trim().parse::<$ty>() {
                        self.$field = parsed;
                    }
                }
            };
        }
        macro_rules! o {
            ($field:ident, $name:literal) => {
                if let Some(v) = get(concat!("GATEWAY_", $name)) {
                    self.$field = if v.is_empty() { None } else { Some(v) };
                }
            };
        }
        s!(app_name, "APP_NAME");
        s!(environment, "ENVIRONMENT");
        b!(debug, "DEBUG");
        s!(log_level, "LOG_LEVEL");
        s!(host, "HOST");
        n!(port, "PORT", u16);
        n!(request_timeout_seconds, "REQUEST_TIMEOUT_SECONDS", f64);
        n!(connect_timeout_seconds, "CONNECT_TIMEOUT_SECONDS", f64);
        if let Some(v) = get("GATEWAY_TENANTS_FILE") {
            self.tenants_file = PathBuf::from(v);
        }
        o!(redis_url, "REDIS_URL");
        s!(redis_prefix, "REDIS_PREFIX");
        n!(usage_ttl_seconds, "USAGE_TTL_SECONDS", u64);
        b!(rate_limit_enabled, "RATE_LIMIT_ENABLED");
        n!(default_burst, "DEFAULT_BURST", i64);
        n!(default_rate_per_second, "DEFAULT_RATE_PER_SECOND", f64);
        b!(pii_redaction_enabled, "PII_REDACTION_ENABLED");
        b!(pii_block_instead_of_redact, "PII_BLOCK_INSTEAD_OF_REDACT");
        if let Some(v) = get("GATEWAY_PII_POLICY_FILE") {
            self.pii_policy_file = if v.is_empty() {
                None
            } else {
                Some(PathBuf::from(v))
            };
        }
        s!(pii_salt, "PII_SALT");
        n!(breaker_failure_threshold, "BREAKER_FAILURE_THRESHOLD", u32);
        n!(breaker_recovery_seconds, "BREAKER_RECOVERY_SECONDS", f64);
        n!(
            breaker_half_open_max_calls,
            "BREAKER_HALF_OPEN_MAX_CALLS",
            u32
        );
        n!(max_retries, "MAX_RETRIES", u32);
        n!(retry_backoff_seconds, "RETRY_BACKOFF_SECONDS", f64);
        s!(openai_base_url, "OPENAI_BASE_URL");
        s!(anthropic_base_url, "ANTHROPIC_BASE_URL");
        s!(gemini_base_url, "GEMINI_BASE_URL");
        s!(anthropic_version, "ANTHROPIC_VERSION");
        b!(metrics_enabled, "METRICS_ENABLED");
        o!(otel_endpoint, "OTEL_ENDPOINT");
        s!(otel_service_name, "OTEL_SERVICE_NAME");
        n!(otel_sample_ratio, "OTEL_SAMPLE_RATIO", f64);
        b!(otel_console_export, "OTEL_CONSOLE_EXPORT");
        b!(cache_enabled, "CACHE_ENABLED");
        n!(cache_default_ttl_seconds, "CACHE_DEFAULT_TTL_SECONDS", i64);
        b!(cache_semantic_enabled, "CACHE_SEMANTIC_ENABLED");
        n!(
            cache_similarity_threshold,
            "CACHE_SIMILARITY_THRESHOLD",
            f64
        );
        o!(embedding_base_url, "CACHE_EMBEDDING_BASE_URL");
        o!(embedding_api_key, "CACHE_EMBEDDING_API_KEY");
        s!(embedding_model, "CACHE_EMBEDDING_MODEL");
        n!(embedding_dimensions, "CACHE_EMBEDDING_DIMENSIONS", usize);
        n!(
            embedding_timeout_seconds,
            "CACHE_EMBEDDING_TIMEOUT_SECONDS",
            f64
        );
        b!(guardrails_enabled, "GUARDRAILS_ENABLED");
        s!(guardrails_default_profile, "GUARDRAILS_DEFAULT_PROFILE");
        n!(
            default_max_concurrent_requests,
            "DEFAULT_MAX_CONCURRENT_REQUESTS",
            i64
        );
        s!(secrets_backend, "SECRETS_BACKEND");
        o!(vault_address, "VAULT_ADDRESS");
        o!(vault_token, "VAULT_TOKEN");
        s!(vault_mount, "VAULT_MOUNT");
        o!(aws_region, "AWS_REGION");
        n!(secrets_ttl_seconds, "SECRETS_TTL_SECONDS", u64);
        b!(secrets_strict, "SECRETS_STRICT");
        s!(siem_sink, "SIEM_SINK");
        o!(siem_url, "SIEM_URL");
        o!(siem_token, "SIEM_TOKEN");
        b!(siem_splunk_hec, "SIEM_SPLUNK_HEC");
        o!(siem_file_path, "SIEM_FILE_PATH");
        o!(siem_s3_bucket, "SIEM_S3_BUCKET");
        s!(siem_s3_prefix, "SIEM_S3_PREFIX");
        n!(siem_batch_size, "SIEM_BATCH_SIZE", usize);
        n!(
            siem_flush_interval_seconds,
            "SIEM_FLUSH_INTERVAL_SECONDS",
            f64
        );
        if let Some(v) = get("GATEWAY_ADMIN_API_KEY") {
            self.admin_api_key = if v.is_empty() { None } else { Some(v) };
        }
    }
}

fn parse_bool(value: &str) -> bool {
    matches!(
        value.trim().to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_overrides_are_typed() {
        let mut settings = Settings::default();
        let env = |key: &str| match key {
            "GATEWAY_MAX_RETRIES" => Some("3".to_string()),
            "GATEWAY_RATE_LIMIT_ENABLED" => Some("false".to_string()),
            "GATEWAY_PII_SALT" => Some("pepper".to_string()),
            "GATEWAY_REDIS_URL" => Some(String::new()),
            _ => None,
        };
        settings.apply_env(env);
        assert_eq!(settings.max_retries, 3);
        assert!(!settings.rate_limit_enabled);
        assert_eq!(settings.pii_salt, "pepper");
        assert!(settings.redis_url.is_none());
    }

    #[test]
    fn production_detection() {
        let mut settings = Settings::default();
        assert!(!settings.is_production());
        settings.environment = "PROD".into();
        assert!(settings.is_production());
    }
}
