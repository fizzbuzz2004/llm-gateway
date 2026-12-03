//! Server bootstrap: settings → subsystems → axum on `GATEWAY_HOST:GATEWAY_PORT`.
use llm_gateway::app::{app, build_state, startup_logger};
use llm_gateway::config::Settings;
use llm_gateway::logging::{LogContext, Logger};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = Settings::from_env();
    install_tracing(&settings.log_level);

    let logger = startup_logger();
    let context = LogContext::default();

    let state = match build_state(settings.clone()).await {
        Ok(state) => state,
        Err(error) => {
            eprintln!("failed to build gateway state: {error}");
            std::process::exit(1);
        }
    };

    logger.event(
        &context,
        "gateway_started",
        json!({
            "environment": settings.environment,
            "version": llm_gateway::VERSION,
            "providers": state.registry.providers(),
            "tenants": state.tenants.read().unwrap().tenants.len(),
            "cache": state.cache.is_some(),
            "guardrails": settings.guardrails_enabled,
            "siem": settings.siem_sink,
            "secrets_backend": settings.secrets_backend,
            "otel": settings.otel_endpoint.is_some(),
        })
        .as_object()
        .cloned()
        .unwrap_or_default(),
    );

    start_audit_flush_loop(Arc::clone(&state));

    let address = format!("{}:{}", settings.host, settings.port);
    let listener = tokio::net::TcpListener::bind(&address).await?;
    let local = listener.local_addr()?;
    tracing::info!(event = "listening", address = %local);

    axum::serve(listener, app(state).into_make_service())
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    tracing::info!(event = "gateway_stopped");
    Ok(())
}

/// JSON structured logs via `tracing-subscriber`, filtered by `GATEWAY_LOG_LEVEL`.
fn install_tracing(level: &str) {
    let filter = format!("llm_gateway={level},llm_gateway={level},info")
        .replace("llm_gateway=INFO,", "")
        .replace("llm_gateway=DEBUG,", "");
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(filter));
    let _ = tracing_subscriber::fmt()
        .json()
        .with_env_filter(env_filter)
        .with_current_span(false)
        .try_init();
}

/// Periodically flush buffered SIEM audit records without blocking requests.
fn start_audit_flush_loop(state: Arc<llm_gateway::app::AppState>) {
    if !state.exporter.enabled() {
        return;
    }
    let exporter = Arc::clone(&state.exporter);
    let interval = Duration::from_secs_f64(exporter.flush_interval());
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let exported = exporter.flush().await;
            if exported > 0 {
                tracing::info!(event = "audit_batch_exported", records = exported);
            }
        }
    });
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    let _ = Logger::new("app.main");
}
