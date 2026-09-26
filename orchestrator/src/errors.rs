use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OrchestratorError {
    #[error("texts must be non-empty")]
    EmptyTexts,

    #[error("text[{index}] exceeds context window ({tokens}>{limit})")]
    TextTooLong {
        index: usize,
        tokens: usize,
        limit: usize,
    },

    #[error("unsupported size {size:?}; available: [{available}]")]
    UnsupportedSize { size: String, available: String },

    #[error("size {size:?} long-document path not configured; set RUST_MODEL_PATH_{size_key} to an f16 GGUF (text[{index}] is {tokens} tokens, over the {threshold}-token MLX limit)")]
    LongPathUnavailable {
        size: String,
        size_key: String,
        index: usize,
        tokens: usize,
        threshold: usize,
    },

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("swift backend error: {0}")]
    Swift(String),

    #[error("rust backend error: {0}")]
    Rust(String),

    #[error("internal: {0}")]
    Internal(String),
}

impl IntoResponse for OrchestratorError {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::EmptyTexts
            | Self::TextTooLong { .. }
            | Self::UnsupportedSize { .. }
            | Self::LongPathUnavailable { .. } => StatusCode::BAD_REQUEST,
            Self::Tokenizer(_) | Self::Swift(_) | Self::Rust(_) | Self::Internal(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        let body = Json(json!({ "error": self.to_string() }));
        (status, body).into_response()
    }
}

impl From<anyhow::Error> for OrchestratorError {
    fn from(e: anyhow::Error) -> Self {
        Self::Internal(e.to_string())
    }
}
