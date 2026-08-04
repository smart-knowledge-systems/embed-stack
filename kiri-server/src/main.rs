//! kiri-server — HTTP/WS Japanese tokenize service over `kiri-yaiba`.
//!
//! Serves the contract yominoki's `embed-runner` and `apps/web` expect at
//! `KIRI_URL` (default `:8081`):
//!
//!   POST /tokenize        { text }          -> { sentences }
//!   POST /tokenize/batch  { texts }         -> { results }
//!   WS   /tokenize/stream { texts } frames  -> { results } frames, in order
//!   GET  /healthz
//!
//! Colocated with the embed-stack orchestrator, in the same shape as
//! llama-embed-server: one small axum binary, env-configured, no framework
//! beyond what the workspace already carries.

mod dto;
mod offsets;
mod server;
mod split;

use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{Context, Result};
use kiri_yaiba::{Dictionary, SplitMode};
use tracing::info;

use crate::server::AppState;

fn env_or<T: FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Default dictionary location, as written by the `kiri-ji` CLI.
fn default_dict_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".kiri-ji/dict/system_full.dic")
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "kiri_server=info".into()),
        )
        .init();

    let dict_path: PathBuf = std::env::var("KIRI_DICT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_dict_path());
    let port: u16 = env_or("KIRI_PORT", 8081u16);
    let mode_raw = std::env::var("KIRI_SPLIT_MODE").unwrap_or_else(|_| "C".to_string());
    let mode = SplitMode::from_str(&mode_raw)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("invalid KIRI_SPLIT_MODE {mode_raw:?} (expected A, B or C)"))?;
    // 250 batches × the client's 200 texts ≈ the 50K queue depth the drain
    // loop is written against.
    let queue_batches: usize = env_or("KIRI_QUEUE_BATCHES", 250usize);

    // Tokenization is CPU-bound with no IO, so the useful pool size is the core
    // count — which is already rayon's default. KIRI_THREADS exists to cap it
    // when sharing the box with the embedding backends, which are themselves
    // hungry: mlx-embed-server holds ~2 GB resident and llama spawns per
    // request. Leaving headroom there matters more than saturating here.
    if let Ok(raw) = std::env::var("KIRI_THREADS") {
        let n: usize = raw
            .parse()
            .with_context(|| format!("invalid KIRI_THREADS {raw:?}"))?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .context("failed to configure the rayon pool")?;
    }

    info!("loading dictionary from {}", dict_path.display());
    let dict = Dictionary::load(&dict_path)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("failed to load dictionary at {}", dict_path.display()))?;

    // Leaked deliberately: the dictionary is immutable, Sync, and lives as long
    // as the process. A 'static reference lets handlers and rayon workers share
    // one copy without Arc traffic on every request.
    let dict: &'static Dictionary = Box::leak(Box::new(dict));

    let state = AppState {
        dict,
        mode,
        queue_batches,
    };

    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;

    info!(
        "kiri-server listening on :{port} (mode={mode}, queue={queue_batches} batches, threads={})",
        rayon::current_num_threads()
    );

    axum::serve(listener, server::router(state))
        .await
        .context("axum::serve")?;
    Ok(())
}
