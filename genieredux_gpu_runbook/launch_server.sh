#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p logs reports
LOG_FILE="${GENIE_SERVER_LOG:-logs/server.log}"
exec > >(tee -a "$LOG_FILE") 2>&1

PYTHON_BIN="${PYTHON_BIN:-python}"
TOKENIZER_CKPT="${GENIE_TOKENIZER_CKPT:-checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt}"
GUIDED_CKPT="${GENIE_GUIDED_CKPT:-checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt}"
PRIME_CONTEXT="${GENIE_PRIME_CONTEXT:-prime_context.pt}"
HOST="${GENIE_HOST:-0.0.0.0}"
PORT="${GENIE_PORT:-8000}"
ALLOW_SYNTHETIC="${GENIE_ALLOW_SYNTHETIC_PRIME:-0}"

if [[ -z "${GENIE_WS_TOKEN:-}" ]]; then
  echo "ERROR: GENIE_WS_TOKEN is empty. Generate and export a strong token first." >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is unavailable; no NVIDIA deployment can be validated." >&2
  exit 2
fi
if [[ ! -f "$TOKENIZER_CKPT" ]]; then
  echo "ERROR: tokenizer checkpoint not found: $TOKENIZER_CKPT" >&2
  exit 2
fi
if [[ ! -f "$GUIDED_CKPT" ]]; then
  echo "ERROR: guided checkpoint not found: $GUIDED_CKPT" >&2
  exit 2
fi

prime_args=()
if [[ -f "$PRIME_CONTEXT" ]]; then
  prime_args=(--prime-context "$PRIME_CONTEXT")
elif [[ "$ALLOW_SYNTHETIC" == "1" || "$ALLOW_SYNTHETIC" == "true" ]]; then
  echo "WARNING: synthetic prime enabled. This is a transport test, not a valid CoinRun demo."
  prime_args=(--allow-synthetic-prime)
else
  echo "ERROR: real prime context not found: $PRIME_CONTEXT" >&2
  echo "Prepare it with prepare_prime_context.py. Synthetic noise requires GENIE_ALLOW_SYNTHETIC_PRIME=1 explicitly." >&2
  exit 2
fi

if ! "$PYTHON_BIN" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "ERROR: torch.cuda.is_available() is False in $PYTHON_BIN." >&2
  exit 2
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
hardware_log="reports/nvidia_smi_server_${timestamp}.txt"
{
  echo "COMMAND: nvidia-smi"
  nvidia-smi
  echo "COMMAND: nvidia-smi -L"
  nvidia-smi -L
  echo "COMMAND: nvidia-smi -q"
  nvidia-smi -q
} | tee "$hardware_log"

if nvidia-smi -L | grep -qi 'MIG'; then
  echo "MIG_DETECTED=true (record the exact profile above; do not call this a full GPU)."
else
  echo "MIG_DETECTED=false according to nvidia-smi -L."
fi

echo "Tokenizer SHA-256: $(sha256sum "$TOKENIZER_CKPT" | awk '{print $1}')"
echo "Guided SHA-256:    $(sha256sum "$GUIDED_CKPT" | awk '{print $1}')"
echo "Git commit:         $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "Starting one server process on ${HOST}:${PORT}; token is intentionally omitted from logs."

exec "$PYTHON_BIN" remote_server.py \
  --tokenizer-ckpt "$TOKENIZER_CKPT" \
  --guided-ckpt "$GUIDED_CKPT" \
  --inference-steps 25 \
  --context-frames 8 \
  "${prime_args[@]}" \
  --host "$HOST" \
  --port "$PORT"
