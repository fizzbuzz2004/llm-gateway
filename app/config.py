"""Application configuration.

All runtime configuration is sourced from environment variables (optionally via a
`.env` file) so the same image can be promoted across environments unchanged.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated gateway settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="GATEWAY_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Core -------------------------------------------------------------
    app_name: str = "llm-gateway"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    request_timeout_seconds: float = 60.0
    connect_timeout_seconds: float = 10.0

    # --- Tenant catalogue -------------------------------------------------
    # Path to a YAML/JSON file describing tenants and their hashed API keys.
    tenants_file: Path = Path("config/tenants.yaml")

    # --- Backend / storage ------------------------------------------------
    redis_url: str | None = None
    # Namespace prefix for every key written to Redis.
    redis_prefix: str = "llmgw"
    # How long a usage counter survives (covers a monthly window + slack).
    usage_ttl_seconds: int = 60 * 60 * 24 * 40

    # --- Rate limiting ----------------------------------------------------
    rate_limit_enabled: bool = True
    # Token-bucket burst capacity granted to tenants that do not override it.
    default_burst: int = 60
    # Sustained requests per second for tenants that do not override it.
    default_rate_per_second: float = 10.0

    # --- Governance -------------------------------------------------------
    pii_redaction_enabled: bool = True
    # Block instead of redacting when PII is found (stricter compliance mode).
    pii_block_instead_of_redact: bool = False
    # Override the stock policy with a custom YAML file if provided.
    pii_policy_file: Path | None = None
    # Stable salt for hash-mode pseudonyms. Set a secret value in production.
    pii_salt: str = "llm-gateway-pii"
    # Fields scanned for PII inside chat completion payloads.
    pii_scan_fields: list[str] = Field(default_factory=lambda: ["messages", "prompt", "input"])

    # --- Resilience -------------------------------------------------------
    breaker_failure_threshold: int = 5
    breaker_recovery_seconds: float = 30.0
    breaker_half_open_max_calls: int = 1
    max_retries: int = 1
    retry_backoff_seconds: float = 0.25

    # --- Providers --------------------------------------------------------
    # Base URLs are overridable so tests / air-gapped deployments can point at
    # a mock upstream without code changes.
    openai_base_url: str = "https://api.openai.com"
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    anthropic_version: str = "2023-06-01"

    # --- Observability ----------------------------------------------------
    metrics_enabled: bool = True
    #: OTLP HTTP endpoint, e.g. http://otel-collector:4318/v1/traces
    otel_endpoint: str | None = None
    otel_service_name: str = "llm-gateway"
    otel_sample_ratio: float = 1.0
    otel_console_export: bool = False

    # --- Semantic cache ---------------------------------------------------
    cache_enabled: bool = True
    cache_default_ttl_seconds: int = 300
    cache_semantic_enabled: bool = True
    cache_similarity_threshold: float = 0.92

    # --- Guardrails -------------------------------------------------------
    guardrails_enabled: bool = True
    guardrails_default_profile: str = "balanced"

    # --- Fine-grained concurrency ----------------------------------------
    default_max_concurrent_requests: int = 64

    # --- Secret management ------------------------------------------------
    secrets_backend: str = "env"
    vault_address: str | None = None
    vault_token: str | None = None
    vault_mount: str = "secret"
    aws_region: str | None = None
    secrets_ttl_seconds: int = 300
    secrets_strict: bool = False

    # --- SIEM audit export ------------------------------------------------
    siem_sink: str = "none"
    siem_url: str | None = None
    siem_token: str | None = None
    siem_splunk_hec: bool = False
    siem_file_path: str | None = None
    siem_s3_bucket: str | None = None
    siem_s3_prefix: str = "llm-gateway/audit/"
    siem_batch_size: int = 100
    siem_flush_interval_seconds: float = 5.0

    # Optional shared secret for the admin/metrics surface.
    admin_api_key: str | None = None

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"production", "prod"}


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
