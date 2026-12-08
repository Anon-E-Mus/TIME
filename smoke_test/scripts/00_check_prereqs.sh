#!/usr/bin/env bash
# Step 00 - record the machine this was built on (read-only except logs/system_info.txt).
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
mkdir -p "$ROOT/logs"
OUT="$ROOT/logs/system_info.txt"
{
  echo "date:      $(date '+%F %T %z')"
  echo "uname:     $(uname -a)"
  echo "uv:        $(uv --version)"
  echo "git:       $(git --version)"
  echo "root:      $ROOT"
  echo "uv cache:  $UV_CACHE_DIR"
  echo "hf home:   $HF_HOME"
  echo "torch backend request: $TORCH_BACKEND"
  echo "--- gpu"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>&1 || echo "nvidia-smi not available"
  echo "--- disk"
  df -h "$ROOT" | tail -1
} | tee "$OUT"
log "wrote $OUT"
