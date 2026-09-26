#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Pull defaults from .env if present (gitignored, per-machine paths).
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

: "${TOKENIZER_PATH:?set TOKENIZER_PATH to the tokenizer.json in your HF snapshot}"
: "${SWIFT_MODEL_DIR:?set SWIFT_MODEL_DIR to the HF snapshot dir}"
: "${RUST_MODEL_PATH:?set RUST_MODEL_PATH to the Qwen3-Embedding-0.6B-f16.gguf}"

export SWIFT_BIN="${SWIFT_BIN:-$PWD/mlx-embed-server/.build/release/EmbedServer}"
export RUST_BIN="${RUST_BIN:-$PWD/target/release/llama-embed-server}"
export ORCH_PORT="${ORCH_PORT:-9080}"
export SWIFT_PORT="${SWIFT_PORT:-9081}"
export RUST_PORT="${RUST_PORT:-9100}"
export RUST_LOG="${RUST_LOG:-info}"

# Sizes the orchestrator accepts. 0.6B is always warm; 4B short texts lazy-load
# via MLX on first request. 4B long-doc (> SWIFT_THRESHOLD) requests need an f16
# GGUF in RUST_MODEL_PATH_4B, else they return a 400 (we won't mix a lower-
# precision quant into the F16 short path).
export EMBED_SIZES="${EMBED_SIZES:-0.6B,4B}"

# Auto-resolve the cached 4B MLX snapshot dir unless the caller set it. Without
# it the Swift backend still falls back to its own HF cache lookup for 4B.
if [ -z "${MLX_MODEL_DIR_4B:-}" ]; then
  MLX_MODEL_DIR_4B="$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/*/ 2>/dev/null | head -1 || true)"
fi
export MLX_MODEL_DIR_4B

# 4B long-document path (llama.cpp). Uses the Q4_K_M GGUF (~2.3 GB) — deliberately
# NOT f16 (7.7 GB), which OOM-crashed this 16 GB M1. The conventional path is a
# symlink to Ollama's qwen3-embedding:4b blob; auto-resolve it if present & unset.
# Unset (no file) => 4B long-docs return a clean 400.
#
# MEMORY NOTE (16 GB): a *pure* long-doc 4B request is safe (~2.3 GB llama +
# warm 0.6B MLX). A *mixed* 4B request (short AND long texts in one call) also
# spins up the 4B MLX model (~8 GB) in parallel — that combination is the memory
# risk, so keep 4B batches single-mode (all-short or all-long) when memory-bound.
if [ -z "${RUST_MODEL_PATH_4B:-}" ] && [ -f "$HOME/inference/models/Qwen3-Embedding-4B-Q4_K_M.gguf" ]; then
  RUST_MODEL_PATH_4B="$HOME/inference/models/Qwen3-Embedding-4B-Q4_K_M.gguf"
fi
export RUST_MODEL_PATH_4B="${RUST_MODEL_PATH_4B:-}"

# Physical-token ubatch cap for the llama.cpp backend. 512 keeps the compute
# buffer small (correct here because Qwen3-Embedding is causal + last-token
# pooled, so sub-sequence ubatches are valid). Lower = safer on tight memory.
export EMBED_UBATCH="${EMBED_UBATCH:-512}"

default_iface="$(route -n get default 2>/dev/null | awk '/interface:/ {print $2}')"
local_ip="$(ipconfig getifaddr "${default_iface:-en0}" 2>/dev/null \
  || ipconfig getifaddr en1 2>/dev/null \
  || true)"

echo "embed-orchestrator:"
echo "  sizes:   ${EMBED_SIZES}"
echo "  4B mlx:  ${MLX_MODEL_DIR_4B:-(none; Swift will resolve from HF cache)}"
echo "  4B gguf: ${RUST_MODEL_PATH_4B:-(none; 4B long-docs return 400)}"
echo "  local:   http://127.0.0.1:${ORCH_PORT}"
if [ -n "${local_ip}" ]; then
  echo "  network: http://${local_ip}:${ORCH_PORT}"
else
  echo "  network: (could not detect local IP)"
fi

exec ./target/release/embed-orchestrator
