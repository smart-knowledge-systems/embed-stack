mod backend_rust;
mod backend_swift;
mod config;
mod dto;
mod errors;
mod prompt;
mod router;
mod splitter;
mod tokenizer;

use anyhow::Result;
use std::sync::Arc;
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::backend_rust::RustBackend;
use crate::backend_swift::SwiftBackend;
use crate::config::Config;
use crate::router::{build_router, AppState};
use crate::tokenizer::TokenCounter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = Arc::new(Config::from_env()?);
    info!(?cfg, "starting embed-orchestrator");

    let tokenizer = TokenCounter::load(&cfg.tokenizer_path)?;
    let swift = SwiftBackend::start(&cfg).await?;
    let rust = RustBackend::new(cfg.clone());

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        tokenizer,
        swift,
        rust,
    });

    let app = build_router(state.clone());
    let addr = format!("0.0.0.0:{}", cfg.orch_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!(%addr, "listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    // The runtime is still alive here, so we can tear the Swift child down
    // explicitly (kill_on_drop never runs on a signal-driven exit). In-flight
    // requests have already drained via graceful shutdown, so any ephemeral
    // llama child has been reaped by RustBackend::run_one by now.
    info!("shutdown signal received; stopping backends");
    state.swift.shutdown().await;
    Ok(())
}

/// Resolve when the process receives SIGINT (Ctrl-C) or SIGTERM (docker stop).
async fn shutdown_signal() {
    use tokio::signal;

    let ctrl_c = async {
        let _ = signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match signal::unix::signal(signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::error!(error=?e, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
