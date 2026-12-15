#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-$HOME/ds1214/hf-official}"
mkdir -p "$DEST" "$HOME/ds1214/logs"

export HF_HUB_ENABLE_HF_TRANSFER=1
exec "$HOME/ds1214/.venv/bin/hf" download \
  deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir "$DEST" \
  --max-workers 8
