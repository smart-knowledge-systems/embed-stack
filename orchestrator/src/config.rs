use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Clone)]
pub struct Config {
    pub orch_port: u16,

    pub swift_bin: PathBuf,
    pub swift_port: u16,
    /// MLX weights dir for 0.6B (the always-on default model).
    pub swift_model_dir: PathBuf,
    /// Optional MLX weights dir for 4B. When `None`, the Swift backend resolves
    /// 4B from its local HuggingFace cache on first request.
    pub swift_model_dir_4b: Option<PathBuf>,

    pub rust_bin: PathBuf,
    pub rust_port: u16,
    /// llama.cpp f16 GGUF for 0.6B (long-document path).
    pub rust_model_path: PathBuf,
    /// Optional llama.cpp f16 GGUF for 4B. When `None`, requests that route any
    /// text to the long-document path under 4B are rejected (we refuse to mix a
    /// lower-precision quant with the F16 MLX short path).
    pub rust_model_path_4b: Option<PathBuf>,

    pub tokenizer_path: PathBuf,

    /// Model sizes the orchestrator will accept, e.g. ["0.6B", "4B"].
    pub enabled_sizes: Vec<String>,

    pub swift_threshold: usize,
    pub model_max_tokens: usize,
    pub rust_bucket_granularity: usize,
    pub rust_start_timeout_ms: u64,
}

/// The size used when a request omits `size`.
pub const DEFAULT_SIZE: &str = "0.6B";

fn env_or<T: FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_path_or(key: &str, default: &str) -> PathBuf {
    std::env::var(key).map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(default))
}

fn env_required(key: &str) -> Result<PathBuf> {
    std::env::var(key)
        .map(PathBuf::from)
        .with_context(|| format!("env var {key} is required"))
}

fn env_opt_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().filter(|v| !v.is_empty()).map(PathBuf::from)
}

impl Config {
    pub fn from_env() -> Result<Self> {
        // Comma-separated allowlist of model sizes. Default enables both 0.6B
        // and 4B; 4B short texts route to MLX (lazy-loaded), 4B long texts need
        // RUST_MODEL_PATH_4B configured (see `rust_gguf_for`).
        let enabled_sizes: Vec<String> = std::env::var("EMBED_SIZES")
            .unwrap_or_else(|_| "0.6B,4B".to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        Ok(Self {
            orch_port: env_or("ORCH_PORT", 9080u16),
            swift_bin: env_path_or(
                "SWIFT_BIN",
                "../mlx-embed-server/.build/release/EmbedServer",
            ),
            swift_port: env_or("SWIFT_PORT", 9081u16),
            swift_model_dir: env_required("SWIFT_MODEL_DIR")?,
            swift_model_dir_4b: env_opt_path("MLX_MODEL_DIR_4B"),
            rust_bin: env_path_or(
                "RUST_BIN",
                "../llama-embed-server/target/release/llama-embed-server",
            ),
            rust_port: env_or("RUST_PORT", 9100u16),
            rust_model_path: env_required("RUST_MODEL_PATH")?,
            rust_model_path_4b: env_opt_path("RUST_MODEL_PATH_4B"),
            tokenizer_path: env_required("TOKENIZER_PATH")?,
            enabled_sizes,
            swift_threshold: env_or("SWIFT_THRESHOLD", 8192usize),
            model_max_tokens: env_or("MODEL_MAX_TOKENS", 32768usize),
            rust_bucket_granularity: env_or("RUST_BUCKET_GRANULARITY", 64usize),
            rust_start_timeout_ms: env_or("RUST_START_TIMEOUT_MS", 30_000u64),
        })
    }

    pub fn is_enabled(&self, size: &str) -> bool {
        self.enabled_sizes.iter().any(|s| s == size)
    }

    /// Long-document (llama.cpp) GGUF for `size`, if one is configured.
    /// `None` means the long-doc path is unavailable for that size.
    pub fn rust_gguf_for(&self, size: &str) -> Option<&Path> {
        match size {
            "0.6B" => Some(&self.rust_model_path),
            "4B" => self.rust_model_path_4b.as_deref(),
            _ => None,
        }
    }

    /// Human-readable model label returned in the API response.
    pub fn label_for(size: &str) -> String {
        format!("qwen3-embedding-{size}")
    }
}
