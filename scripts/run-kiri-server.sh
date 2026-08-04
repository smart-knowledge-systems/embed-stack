#!/usr/bin/env bash
# Run the kiri tokenize service.
#
# Mirrors run-orchestrator.sh: loads .env if present, states the resolved
# config, then execs the release binary.
#
# Env:
#   KIRI_DICT           dictionary path (default ~/.kiri-ji/dict/system_full.dic)
#   KIRI_PORT           listen port (default 8081)
#   KIRI_SPLIT_MODE     A | B | C (default C, longest units)
#   KIRI_QUEUE_BATCHES  WS queue depth in batches (default 250 ≈ 50K texts)
#   KIRI_THREADS        rayon pool size (default: core count)
set -o errexit
set -o nounset
set -o pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

KIRI_DICT="${KIRI_DICT:-$HOME/.kiri-ji/dict/system_full.dic}"
KIRI_PORT="${KIRI_PORT:-8081}"
KIRI_SPLIT_MODE="${KIRI_SPLIT_MODE:-C}"
KIRI_QUEUE_BATCHES="${KIRI_QUEUE_BATCHES:-250}"
export KIRI_DICT KIRI_PORT KIRI_SPLIT_MODE KIRI_QUEUE_BATCHES

BIN="${KIRI_BIN:-./target/release/kiri-server}"

if [[ ! -x "$BIN" ]]; then
  printf 'kiri-server binary not found at %s\n' "$BIN" >&2
  printf 'build it with: cargo build -p kiri-server --release\n' >&2
  exit 1
fi

if [[ ! -f "$KIRI_DICT" ]]; then
  printf 'dictionary not found at %s\n' "$KIRI_DICT" >&2
  printf 'download one from the SudachiDict releases; see ~/code/sks/kiri/README.md\n' >&2
  exit 1
fi

printf 'kiri-server config:\n'
printf '  dict         %s (%s)\n' "$KIRI_DICT" "$(du -h "$KIRI_DICT" | cut -f1)"
printf '  port         %s\n' "$KIRI_PORT"
printf '  split mode   %s\n' "$KIRI_SPLIT_MODE"
printf '  queue        %s batches\n' "$KIRI_QUEUE_BATCHES"
printf '  threads      %s\n' "${KIRI_THREADS:-<core count>}"

exec "$BIN"
