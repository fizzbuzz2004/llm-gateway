//! HTTP application: routing, authentication, middleware and the wire contracts.
//!
//! Middleware order is outermost-first: request context (id, latency) → router.
//! Every handler resolves the tenant from `X-Gateway-API-Key` or a bearer token;
//! query-string keys are never read because they leak into access logs.
use crate::audit::{build_exporter, AuditExporter, ExporterConfig};
use crate::breaker::BreakerRegistry;
use crate::budget::{current_period, BudgetLedger};
use crate::cache::SemanticCache;
use crate::concurrency::ConcurrencyGuard;
use crate::config::Settings;
use crate::error::{code, ApiError, GatewayError};
use crate::gateway::GatewayService;
use crate::guardrails::GuardrailEngine;
use crate::latency::LatencyTracker;
use crate::logging::{AuditLine, LogContext, Logger};
use crate::metrics::Metrics;
use crate::providers::ProviderRegistry;
use crate::ratelimit::RateLimiter;
use crate::rbac::ModelAccessController;
use crate::secrets::{build_secret_manager, SecretManager, SecretManagerConfig};
use crate::storage::{build_backend, StorageBackend};
use crate::tenants::{load_registry, TenantConfig, TenantRegistry};
use crate::tracing::Tracer;
use crate::usage::{model_names, resolve_rate};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde_json::{json, Map, Value};
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// 2 MiB prompt ceiling, checked before the body is parsed.
pub const MAX_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;

/// Ambient per-request identifiers installed by the middleware.
#[derive(Debug, Clone)]
pub struct RequestContext {
    pub request_id: String,
}

/// Every subsystem, built once per process. The gateway itself is stateless:
/// cross-request state lives in the shared storage backend.
pub struct AppState {
    pub settings: Settings,
    pub tenants: Arc<RwLock<TenantRegistry>>,
    pub backend: Arc<dyn StorageBackend>,
    pub ledger: Arc<BudgetLedger>,
    pub rate_limiter: Arc<RateLimiter>,
    pub concurrency: Arc<ConcurrencyGuard>,
    pub breakers: Arc<BreakerRegistry>,
    pub secrets: Arc<SecretManager>,
    pub cache: Option<Arc<SemanticCache>>,
    pub exporter: Arc<AuditExporter>,
    pub registry: Arc<ProviderRegistry>,
    pub services: Arc<GatewayService>,
    pub metrics: Arc<Metrics>,
    pub latency: Arc<LatencyTracker>,
    pub tracer: Arc<Tracer>,
}

/// Build every subsystem from settings. Fails only on an unreadable catalogue.
pub async fn build_state(settings: Settings) -> Result<Arc<AppState>, String> {
    let tenants = Arc::new(RwLock::new(load_registry(&settings.tenants_file)?));
    let backend: Arc<dyn StorageBackend> =
        Arc::from(build_backend(settings.redis_url.as_deref(), &settings.redis_prefix).await);

    let ledger = Arc::new(BudgetLedger::new(
        Arc::clone(&backend),
        settings.usage_ttl_seconds as i64,
    ));
    let rate_limiter = Arc::new(RateLimiter::new(Arc::clone(&backend), settings.clone()));
    let concurrency = Arc::new(ConcurrencyGuard::new(
        Arc::clone(&backend),
        settings.default_max_concurrent_requests,
    ));
    let breakers = Arc::new(BreakerRegistry::new(
        settings.breaker_failure_threshold,
        settings.breaker_recovery_seconds,
        settings.breaker_half_open_max_calls,
    ));

    let mut siem_headers: Vec<(String, String)> = Vec::new();
    if let Some(token) = settings.siem_token.as_deref().filter(|t| !t.is_empty()) {
        siem_headers.push(("Authorization".into(), format!("Bearer {token}")));
    }
    let metrics = Arc::new(Metrics::build());
    let exporter = Arc::new(build_exporter(
        ExporterConfig {
            sink: &settings.siem_sink,
            url: settings.siem_url.as_deref(),
            headers: siem_headers,
            file_path: settings.siem_file_path.as_deref(),
            s3_bucket: settings.siem_s3_bucket.as_deref(),
            s3_prefix: &settings.siem_s3_prefix,
            splunk_hec: settings.siem_splunk_hec,
            batch_size: settings.siem_batch_size,
            flush_interval: settings.siem_flush_interval_seconds,
        },
        Some(Arc::clone(&metrics)),
    ));

    let secrets = Arc::new(build_secret_manager(SecretManagerConfig {
        backend: &settings.secrets_backend,
        vault_address: settings.vault_address.as_deref(),
        vault_token: settings.vault_token.as_deref(),
        vault_mount: &settings.vault_mount,
        ttl_seconds: settings.secrets_ttl_seconds,
        strict: settings.secrets_strict,
    }));

    let cache = settings.cache_enabled.then(|| {
        let cache = match crate::cache::HttpEmbeddingConfig::from_settings(&settings) {
            Some(config) => match crate::cache::HttpEmbeddingProvider::new(config) {
                Ok(provider) => {
                    tracing::info!(
                        event = "embedding_provider_http",
                        url = %provider.url()
                    );
                    SemanticCache::with_provider(Arc::clone(&backend), Arc::new(provider))
                }
                Err(error) => {
                    tracing::warn!(
                        event = "embedding_provider_invalid",
                        error = %error,
                        "falling back to the built-in hashing embedder"
                    );
                    SemanticCache::new(Arc::clone(&backend))
                }
            },
            None => SemanticCache::new(Arc::clone(&backend)),
        };
        Arc::new(cache.with_metrics(Arc::clone(&metrics)))
    });
    let registry = Arc::new(ProviderRegistry::new(&settings));
    let latency = Arc::new(LatencyTracker::new());

    // Tracing is opt-in; with no endpoint spans are still recorded locally.
    let tracer = Arc::new(Tracer::noop(&settings.otel_service_name));

    let services = Arc::new(GatewayService::new(
        settings.clone(),
        Arc::clone(&registry),
        Arc::clone(&ledger),
        Arc::clone(&breakers),
        Arc::clone(&metrics),
        cache.clone(),
        Some(GuardrailEngine::new()),
        Some(Arc::clone(&secrets)),
        Some(Arc::clone(&exporter)),
        Some(Arc::clone(&concurrency)),
        Arc::clone(&latency),
    ));

    Ok(Arc::new(AppState {
        settings,
        tenants,
        backend,
        ledger,
        rate_limiter,
        concurrency,
        breakers,
        secrets,
        cache,
        exporter,
        registry,
        services,
        metrics,
        latency,
        tracer,
    }))
}

/// Assemble the router around a prepared state.
pub fn app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages_proxy))
        .route("/v1/models", get(list_models))
        .route("/v1/usage", get(usage))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics_endpoint))
        .route("/admin/metrics/summary", get(metrics_summary))
        .route("/admin/rbac/matrix", get(rbac_matrix))
        .route("/admin/cache/stats", get(cache_stats))
        .route("/admin/tenants", get(list_tenants))
        .route("/admin/breakers", get(breakers))
        .route("/admin/health/providers", get(provider_health))
        .layer(middleware::from_fn(request_context))
        .with_state(state)
}

// --------------------------------------------------------------------------- //
// Middleware
// --------------------------------------------------------------------------- //

async fn request_context(mut request: Request, next: Next) -> Response {
    let request_id = request
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

    request.extensions_mut().insert(RequestContext {
        request_id: request_id.clone(),
    });
    let started = Instant::now();
    let mut response = next.run(request).await;

    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        headers.insert("X-Request-Id", value);
    }
    if let Ok(value) =
        HeaderValue::from_str(&format!("{:.1}", started.elapsed().as_secs_f64() * 1000.0))
    {
        headers.insert("X-Gateway-Latency-Ms", value);
    }
    response
}

// --------------------------------------------------------------------------- //
// Authentication
// --------------------------------------------------------------------------- //

fn authenticate(state: &AppState, headers: &HeaderMap) -> Result<TenantConfig, GatewayError> {
    let direct = headers
        .get("x-gateway-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let raw_key = match direct {
        Some(key) => Some(key),
        None => {
            let authorization = headers
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .unwrap_or("");
            if authorization.to_lowercase().starts_with("bearer ") {
                Some(authorization[7..].trim().to_string())
            } else {
                None
            }
        }
    };
    let Some(raw_key) = raw_key else {
        return Err(GatewayError::new(
            401,
            code::UNAUTHENTICATED,
            "Provide a tenant key in the 'X-Gateway-API-Key' header.",
        ));
    };
    let registry = state.tenants.read().unwrap();
    registry.authenticate(Some(&raw_key)).ok_or_else(|| {
        GatewayError::new(
            401,
            code::UNAUTHENTICATED,
            "API key is invalid, disabled or revoked.",
        )
    })
}

fn require_admin(state: &AppState, headers: &HeaderMap) -> Result<(), GatewayError> {
    let Some(expected) = state
        .settings
        .admin_api_key
        .as_deref()
        .filter(|key| !key.is_empty())
    else {
        return Ok(());
    };
    let presented = headers
        .get("x-admin-key")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    use subtle::ConstantTimeEq;
    let matches =
        presented.len() == expected.len() && presented.as_bytes().ct_eq(expected.as_bytes()).into();
    if matches {
        Ok(())
    } else {
        Err(GatewayError::forbidden("Admin credential required."))
    }
}

// --------------------------------------------------------------------------- //
// Helpers
// --------------------------------------------------------------------------- //

/// Enforce the ceiling and parse a JSON object body.
async fn read_json(request: Request) -> Result<Map<String, Value>, GatewayError> {
    if let Some(length) = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
    {
        if let Ok(parsed) = length.parse::<usize>() {
            if parsed > MAX_PAYLOAD_BYTES {
                return Err(GatewayError::payload_too_large(MAX_PAYLOAD_BYTES));
            }
        }
    }
    let bytes = axum::body::to_bytes(request.into_body(), MAX_PAYLOAD_BYTES + 1)
        .await
        .map_err(|_| GatewayError::payload_too_large(MAX_PAYLOAD_BYTES))?;
    if bytes.len() > MAX_PAYLOAD_BYTES {
        return Err(GatewayError::payload_too_large(MAX_PAYLOAD_BYTES));
    }
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|_| GatewayError::bad_request("Request body must be valid JSON."))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(GatewayError::bad_request(
            "Request body must be a JSON object.",
        )),
    }
}

fn fail(error: GatewayError, context: &RequestContext) -> Response {
    ApiError::new(error, context.request_id.clone()).into_response()
}

/// Releases the in-flight slot even if the SSE task is cancelled mid-stream.
struct SlotGuard {
    concurrency: Arc<ConcurrencyGuard>,
    tenant_id: String,
    token: Option<String>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        let concurrency = Arc::clone(&self.concurrency);
        let tenant_id = self.tenant_id.clone();
        tokio::spawn(async move {
            concurrency.release(&tenant_id, Some(&token)).await;
        });
    }
}

/// Bridges the gateway's string stream into an HTTP body, holding the
/// concurrency slot for exactly as long as the response is being written.
///
/// The guard is dropped with the body, which covers both a completed stream and
/// a client that disconnects mid-flight — the slot is never leaked.
struct StreamBody {
    guard: Option<SlotGuard>,
    frames: crate::gateway::FrameStream,
    metrics: Arc<crate::metrics::Metrics>,
    tenant_id: String,
    request_id: String,
    /// Set once the generator yields its final frame.
    finished: bool,
}

impl StreamBody {
    fn new(
        guard: SlotGuard,
        frames: crate::gateway::FrameStream,
        metrics: Arc<crate::metrics::Metrics>,
        tenant_id: String,
        request_id: String,
    ) -> Self {
        Self {
            guard: Some(guard),
            frames,
            metrics,
            tenant_id,
            request_id,
            finished: false,
        }
    }
}

impl Drop for StreamBody {
    fn drop(&mut self) {
        // Dropped before the generator finished: hyper cancels the body when
        // the client goes away, so this is a mid-stream client disconnect.
        // The generator never resumes, so it cannot record this itself.
        if !self.finished {
            self.metrics.record_client_disconnect(&self.tenant_id);
            tracing::info!(
                event = "llm_gateway.stream_client_disconnect",
                request_id = %self.request_id,
                tenant = %self.tenant_id,
            );
        }
    }
}

impl futures_util::Stream for StreamBody {
    type Item = Result<bytes::Bytes, std::io::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        // One poll = one complete frame, so `event:`/`data:` pairs are never
        // split across chunks. `frames` is already pinned in the boxed stream.
        let frames = &mut self.frames;
        match std::pin::Pin::new(frames).poll_next(cx) {
            std::task::Poll::Ready(Some(frame)) => {
                std::task::Poll::Ready(Some(Ok(bytes::Bytes::from(frame.into_bytes()))))
            }
            std::task::Poll::Ready(None) => {
                // Completed: release the slot now, before the body is dropped.
                self.finished = true;
                self.guard.take();
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

fn header_string(pairs: &[(&str, String)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        if let Ok(value) = HeaderValue::from_str(value) {
            if let Ok(name) = header::HeaderName::from_bytes(name.as_bytes()) {
                headers.insert(name, value);
            }
        }
    }
    headers
}

// --------------------------------------------------------------------------- //
// Proxy routes
// --------------------------------------------------------------------------- //

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    request: Request,
) -> Response {
    match proxy(&state, request, &context, "/v1/chat/completions", false).await {
        Ok(response) => response,
        Err(error) => fail(error, &context),
    }
}

async fn messages_proxy(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    request: Request,
) -> Response {
    match proxy(&state, request, &context, "/v1/messages", true).await {
        Ok(response) => response,
        Err(error) => fail(error, &context),
    }
}

/// The shared governance pipeline used by both proxy endpoints.
async fn proxy(
    state: &Arc<AppState>,
    request: Request,
    context: &RequestContext,
    route: &str,
    anthropic: bool,
) -> Result<Response, GatewayError> {
    let headers = request.headers().clone();
    let tenant = authenticate(state, &headers)?;

    // 1. Rate limit before the body is even parsed.
    if let Err(error) = state.rate_limiter.acquire(&tenant, 1).await {
        state.metrics.inc_rate_limit_rejection(&tenant.id);
        return Err(error);
    }

    // 2. Parse and size-check the body.
    let payload = read_json(request).await?;
    if anthropic && !payload.contains_key("model") {
        return Err(GatewayError::bad_request("Request must include 'model'."));
    }
    let stream = payload
        .get("stream")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);

    // 3. Concurrency slot, released by the guard on every exit path.
    let token = state.services.acquire_slot(&tenant).await?;
    let guard = SlotGuard {
        concurrency: Arc::clone(&state.concurrency),
        tenant_id: tenant.id.clone(),
        token,
    };

    let mut proxy_context =
        state
            .services
            .prepare(&tenant, &payload, stream, &context.request_id)?;

    if stream {
        // Start the stream before returning: config/auth errors still produce a
        // real HTTP status, and every later frame is flushed as it is produced.
        let frames = state.services.stream(proxy_context, route).await?;
        let headers = if anthropic {
            header_string(&[
                ("Content-Type", "text/event-stream".into()),
                ("Cache-Control", "no-cache".into()),
                ("X-Accel-Buffering", "no".into()),
            ])
        } else {
            header_string(&[
                ("Content-Type", "text/event-stream".into()),
                ("Cache-Control", "no-cache, no-transform".into()),
                ("Connection", "keep-alive".into()),
                ("X-Accel-Buffering", "no".into()),
                ("X-Request-Id", context.request_id.clone()),
            ])
        };
        let body = Body::from_stream(StreamBody::new(
            guard,
            frames,
            Arc::clone(&state.metrics),
            tenant.id.clone(),
            context.request_id.clone(),
        ));
        let mut response = Response::new(body);
        *response.status_mut() = StatusCode::OK;
        *response.headers_mut() = headers;
        return Ok(response);
    }

    let body = state.services.complete(&mut proxy_context, route).await?;
    drop(guard);

    let pii_total = proxy_context.report.total.to_string();
    let provider = proxy_context.provider.clone();
    let mut response = (StatusCode::OK, Json(body)).into_response();
    if anthropic {
        return Ok(response);
    }
    let headers = response.headers_mut();
    headers.insert(
        "X-Request-Id",
        HeaderValue::from_str(&context.request_id).unwrap_or(HeaderValue::from_static("")),
    );
    if let Ok(value) = HeaderValue::from_str(&pii_total) {
        headers.insert("X-PII-Redactions", value);
    }
    if let Ok(value) = HeaderValue::from_str(&provider) {
        headers.insert("X-Provider", value);
    }
    Ok(response)
}

// --------------------------------------------------------------------------- //
// Catalogue routes
// --------------------------------------------------------------------------- //

async fn list_models(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    headers: HeaderMap,
) -> Response {
    let tenant = match authenticate(&state, &headers) {
        Ok(tenant) => tenant,
        Err(error) => return fail(error, &context),
    };
    let data: Vec<Value> = model_names()
        .into_iter()
        .filter_map(|name| {
            let decision = ModelAccessController::evaluate(&tenant, name);
            if !decision.allowed {
                return None;
            }
            let rate = resolve_rate(name);
            Some(json!({
                "id": name,
                "object": "model",
                "owned_by": rate.provider,
                "tier": decision.tier.map(|tier| tier.name()),
                "pricing_per_1m": {"input": rate.input, "output": rate.output},
            }))
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn usage(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    headers: HeaderMap,
) -> Response {
    let tenant = match authenticate(&state, &headers) {
        Ok(tenant) => tenant,
        Err(error) => return fail(error, &context),
    };
    let period = current_period();
    let spent = state.ledger.spend_usd(&tenant.id, Some(&period)).await;
    let tokens = state.ledger.tokens_used(&tenant.id, Some(&period)).await;
    let remaining = tenant
        .monthly_budget_usd
        .map(|budget| crate::error::round((budget - spent).max(0.0), 8));
    let utilization = tenant.monthly_budget_usd.and_then(|budget| {
        if budget == 0.0 {
            None
        } else {
            Some(crate::error::round(spent / budget, 4))
        }
    });
    let guardrail_profile = match &tenant.guardrails {
        Some(Value::String(profile)) => profile.clone(),
        Some(Value::Object(map)) => map
            .get("profile")
            .and_then(|value| value.as_str())
            .unwrap_or(&state.settings.guardrails_default_profile)
            .to_string(),
        _ => state.settings.guardrails_default_profile.clone(),
    };
    Json(json!({
        "tenant_id": tenant.id,
        "period": period,
        "spend_usd": crate::error::round(spent, 8),
        "tokens": tokens,
        "budget_usd": tenant.monthly_budget_usd,
        "remaining_usd": remaining,
        "utilization": utilization,
        "rate_limit": {
            "requests_per_second": tenant.rate_per_second.unwrap_or(state.settings.default_rate_per_second),
            "burst": tenant.burst.unwrap_or(state.settings.default_burst),
        },
        "inflight": state.concurrency.count(&tenant.id).await,
        "max_concurrent_requests": tenant
            .max_concurrent_requests
            .unwrap_or(state.settings.default_max_concurrent_requests),
        "cache": {
            "enabled": tenant.cache_enabled,
            "ttl_seconds": tenant.cache_ttl_seconds,
            "semantic": tenant.cache_semantic,
        },
        "guardrails": {"profile": guardrail_profile},
    }))
    .into_response()
}

// --------------------------------------------------------------------------- //
// Health and observability
// --------------------------------------------------------------------------- //

async fn healthz(State(state): State<Arc<AppState>>) -> Response {
    let ok = state.backend.ping().await;
    Json(json!({
        "status": if ok { "ok" } else { "degraded" },
        "storage": if ok { "ok" } else { "down" },
        // `memory` means state is process-local: do not treat this replica as
        // interchangeable with others behind a load balancer.
        "storage_mode": state.backend.kind(),
        "degraded": state.backend.degraded_reason(),
    }))
    .into_response()
}

async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    let storage_ok = state.backend.ping().await;
    let tenants_loaded = state.tenants.read().unwrap().tenants.len();
    let degraded = state.backend.degraded_reason();
    Json(json!({
        // Readiness deliberately ignores the fallback: one replica must still be
        // able to serve. `degraded` is the signal that it is not cluster-safe.
        "ready": storage_ok && tenants_loaded > 0,
        "checks": {
            "storage": storage_ok,
            "storage_mode": state.backend.kind(),
            "tenants_loaded": tenants_loaded,
        },
        "degraded": degraded,
    }))
    .into_response()
}

async fn metrics_endpoint(State(state): State<Arc<AppState>>) -> Response {
    if !state.settings.metrics_enabled {
        return StatusCode::NOT_FOUND.into_response();
    }
    // Refresh breaker gauges so they are truthful even with no traffic.
    if let Value::Object(breakers) = state.breakers.snapshot() {
        for (key, snapshot) in breakers {
            let (tenant, provider) = key.split_once(':').unwrap_or((key.as_str(), ""));
            if let Some(state_name) = snapshot.get("state").and_then(|value| value.as_str()) {
                state
                    .metrics
                    .set_breaker_state(tenant, provider, state_name);
            }
        }
    }
    // Publish the backend mode as a gauge: 1 = redis, 0 = process-local memory.
    let redis = state.backend.supports_scripting();
    state.metrics.set_storage_backend(redis);
    state
        .metrics
        .set_degraded(if state.backend.degraded_reason().is_some() {
            1
        } else {
            0
        });
    let (body, content_type) = state.metrics.render();
    let mut response = Response::new(Body::from(body));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}

async fn metrics_summary(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({
        "latency_by_tenant": state.latency.summary(),
        "cache": {"enabled": state.cache.is_some()},
        "siem": state.exporter.stats(),
        "secrets": state.secrets.stats(),
        "guardrails": {"enabled": state.settings.guardrails_enabled},
        "tracing": {"enabled": state.settings.otel_endpoint.is_some()},
        "storage_mode": state.backend.kind(),
        "degraded": state.backend.degraded_reason(),
        "replicas": if state.backend.supports_scripting() {
            "stateless - shared counters in Redis; breakers and latency windows stay per-replica"
        } else {
            "single-process (in-memory); do not scale behind a load balancer"
        },
    }))
    .into_response()
}

async fn rbac_matrix(State(state): State<Arc<AppState>>) -> Response {
    let mut matrix = Map::new();
    for tenant in state.tenants.read().unwrap().sorted_owned() {
        let mut allowed: Vec<&str> = Vec::new();
        let mut denied = Map::new();
        for model in model_names() {
            let decision = ModelAccessController::evaluate(&tenant, model);
            if decision.allowed {
                allowed.push(model);
            } else {
                denied.insert(model.to_string(), Value::String(decision.rule));
            }
        }
        matrix.insert(
            tenant.id.clone(),
            json!({
                "max_model_tier": tenant.max_model_tier,
                "allowed": allowed,
                "denied_count": denied.len(),
                "denied": denied,
            }),
        );
    }
    Json(json!({"matrix": matrix})).into_response()
}

async fn cache_stats(State(state): State<Arc<AppState>>) -> Response {
    let mut tenants = Map::new();
    for tenant in state.tenants.read().unwrap().sorted_owned() {
        tenants.insert(
            tenant.id.clone(),
            json!({
                "enabled": tenant.cache_enabled,
                "ttl_seconds": tenant.cache_ttl_seconds,
                "semantic": tenant.cache_semantic,
                "similarity_threshold": tenant.cache_similarity_threshold,
            }),
        );
    }
    Json(json!({"enabled": state.cache.is_some(), "tenants": tenants})).into_response()
}

async fn list_tenants(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = require_admin(&state, &headers) {
        return fail(error, &context);
    }
    let tenants: Vec<Value> = state
        .tenants
        .read()
        .unwrap()
        .sorted_owned()
        .into_iter()
        .map(|tenant| {
            json!({
                "id": tenant.id,
                "name": tenant.name,
                "enabled": tenant.enabled,
                "allowed_models": tenant.allowed_models,
                "monthly_budget_usd": tenant.monthly_budget_usd,
                "provider_preference": tenant.provider_preference,
                "labels": tenant.labels,
            })
        })
        .collect();
    Json(json!({"tenants": tenants})).into_response()
}

async fn breakers(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = require_admin(&state, &headers) {
        return fail(error, &context);
    }
    Json(json!({"breakers": state.breakers.snapshot()})).into_response()
}

async fn provider_health(
    State(state): State<Arc<AppState>>,
    Extension(context): Extension<RequestContext>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = require_admin(&state, &headers) {
        return fail(error, &context);
    }
    let providers: Vec<Value> = state
        .registry
        .providers()
        .into_iter()
        .map(|name| {
            json!({
                "name": name,
                "base_url": state.registry.base_url(name),
            })
        })
        .collect();
    Json(json!({"providers": providers})).into_response()
}

/// Structured request line used by the server bootstrap and tests.
pub fn audit_line(
    context: &crate::gateway::ProxyContext,
    route: &str,
    status: u16,
    outcome: &str,
) -> String {
    AuditLine {
        tenant_id: context.tenant.id.clone(),
        model: context.model.clone(),
        provider: context.provider.clone(),
        status_code: status as i64,
        latency_ms: context.latency_ms(),
        prompt_tokens: context.usage.prompt_tokens,
        completion_tokens: context.usage.completion_tokens,
        total_tokens: context.usage.total_tokens(),
        cost_usd: context.cost_usd,
        streaming: context.streaming,
        route: route.to_string(),
        pii_redactions: context.report.total,
        cache_hit: context.cache_hit,
        outcome: outcome.to_string(),
    }
    .render(&LogContext::new(
        context.request_id.clone(),
        Some(context.tenant.id.clone()),
    ))
}

/// Convenience logger for bootstrap events.
pub fn startup_logger() -> Logger {
    Logger::new("llm_gateway.bootstrap")
}
