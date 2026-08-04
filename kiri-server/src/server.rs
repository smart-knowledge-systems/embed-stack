//! Routes and the streaming pipeline.

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use kiri_yaiba::{Dictionary, SplitMode, Tokenizer};
use rayon::prelude::*;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::dto::{
    BatchRequest, BatchResponse, ErrorBody, TokenizeRequest, TokenizeResponse, WireMorpheme,
    WireSentence,
};
use crate::offsets::Utf16Map;
use crate::split::split_sentences;

#[derive(Clone)]
pub struct AppState {
    /// Leaked at startup — the dictionary lives for the process lifetime and is
    /// documented Sync, so every worker shares one 343 MB load.
    pub dict: &'static Dictionary,
    pub mode: SplitMode,
    /// Bounded queue depth in batches. Backpressure, not unbounded buffering:
    /// the drain client streams without waiting, so an unbounded queue would
    /// grow until the process died.
    pub queue_batches: usize,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/tokenize", post(tokenize_one))
        .route("/tokenize/batch", post(tokenize_batch))
        .route("/tokenize/stream", get(stream_upgrade))
        .route("/healthz", get(healthz))
        .route("/readyz", get(healthz))
        .with_state(state)
}

async fn healthz() -> &'static str {
    "ok"
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

/// Tokenize one text into sentences. CPU-bound; never call from an async task
/// without `spawn_blocking`.
fn tokenize_text(dict: &Dictionary, mode: SplitMode, text: &str) -> TokenizeResponse {
    let tokenizer = Tokenizer::builder(dict).mode(mode).build();

    let sentences = split_sentences(text)
        .into_iter()
        .map(|sentence| {
            // Offsets from kiri are bytes into this sentence; the map converts
            // them to the UTF-16 units the consumer slices by.
            let map = Utf16Map::new(&sentence.text);
            let tokens = tokenizer
                .tokenize(&sentence.text)
                .into_iter()
                .map(|m| WireMorpheme::from_morpheme(m, &sentence.text, &map))
                .collect();
            WireSentence::new(sentence, tokens)
        })
        .collect();

    TokenizeResponse { sentences }
}

/// Tokenize a batch in parallel, preserving input order.
///
/// Order is load-bearing: the WS protocol carries no ids, and the drain client
/// matches results to inputs positionally (`inflight.splice(0, results.length)`).
/// rayon's indexed parallel iterator collects in order, so parallelism here is
/// invisible to the consumer.
pub fn tokenize_texts(dict: &Dictionary, mode: SplitMode, texts: &[String]) -> Vec<TokenizeResponse> {
    texts
        .par_iter()
        .map(|t| tokenize_text(dict, mode, t))
        .collect()
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

async fn tokenize_one(
    State(st): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, Response> {
    let out = tokio::task::spawn_blocking(move || tokenize_text(st.dict, st.mode, &req.text))
        .await
        .map_err(internal)?;
    Ok(Json(out))
}

async fn tokenize_batch(
    State(st): State<AppState>,
    Json(req): Json<BatchRequest>,
) -> Result<Json<BatchResponse>, Response> {
    let results = tokio::task::spawn_blocking(move || tokenize_texts(st.dict, st.mode, &req.texts))
        .await
        .map_err(internal)?;
    Ok(Json(BatchResponse { results }))
}

fn internal(e: tokio::task::JoinError) -> Response {
    error!("tokenize task failed: {e}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorBody {
            error: "tokenize task failed".to_string(),
        }),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// WebSocket
// ---------------------------------------------------------------------------

async fn stream_upgrade(ws: WebSocketUpgrade, State(st): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_stream(socket, st))
}

/// One connection: read batches into a bounded queue, tokenize them in order,
/// write each result batch back.
///
/// Splitting read from write is what lets the client keep streaming while work
/// is in flight. A single consumer task is what keeps replies ordered — with no
/// ids on the wire, concurrent writers would corrupt the client's positional
/// matching in a way that is silent and very hard to trace.
async fn handle_stream(socket: WebSocket, st: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let (tx, mut rx) = mpsc::channel::<Vec<String>>(st.queue_batches);

    let writer = tokio::spawn(async move {
        while let Some(texts) = rx.recv().await {
            let count = texts.len();
            let dict = st.dict;
            let mode = st.mode;

            let results =
                match tokio::task::spawn_blocking(move || tokenize_texts(dict, mode, &texts)).await {
                    Ok(r) => r,
                    Err(e) => {
                        error!("stream tokenize failed: {e}");
                        break;
                    }
                };

            let payload = match serde_json::to_string(&BatchResponse { results }) {
                Ok(p) => p,
                Err(e) => {
                    error!("stream serialize failed: {e}");
                    break;
                }
            };

            if sender.send(Message::Text(payload.into())).await.is_err() {
                debug!("stream client went away mid-write");
                break;
            }
            debug!("stream replied with {count} results");
        }
    });

    while let Some(msg) = receiver.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(e) => {
                debug!("stream receive error: {e}");
                break;
            }
        };
        match msg {
            Message::Text(text) => match serde_json::from_str::<BatchRequest>(&text) {
                // send().await applies backpressure once the queue is full,
                // which stops us reading and lets TCP throttle the client.
                Ok(req) => {
                    if tx.send(req.texts).await.is_err() {
                        break;
                    }
                }
                Err(e) => warn!("stream received malformed frame, ignoring: {e}"),
            },
            Message::Close(_) => break,
            _ => {}
        }
    }

    drop(tx);
    if let Err(e) = writer.await {
        error!("stream writer task panicked: {e}");
    }
    info!("stream connection closed");
}
