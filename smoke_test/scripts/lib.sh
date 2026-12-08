#!/usr/bin/env bash
# Shared helpers. Sourced by every script in scripts/ and diagnostics/. Not meant to be executed directly.
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"     # smoke_test/
REPO="$(cd "$ROOT/.." && pwd)"        # the TIME checkout (experiments/, src/)

# Windows-native programs (python.exe, uv.exe) cannot read Git-Bash paths like /d/x/...
# to_native turns a bash path into one native programs understand (D:/x/...); no-op on Linux/macOS.
to_native() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }
NROOT="$(to_native "$ROOT")"
NREPO="$(to_native "$REPO")"

# Everything heavy lives INSIDE smoke_test/ (git-ignored) so it can be deleted or excluded when moving.
# The uv cache sits next to the envs => hardlinks (one copy of torch etc. shared by all envs, saves disk).
# Point UV_CACHE_DIR / HF_HOME at an existing cache to re-use downloads.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$NROOT/.uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$NROOT/.uv-python}"
export HF_HOME="${HF_HOME:-$NROOT/.hf-cache}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
# torch wheel flavour chosen by uv: auto (detect driver) | cpu | cu126 | cu128 ...
export TORCH_BACKEND="${TORCH_BACKEND:-auto}"
export UV_TORCH_BACKEND="$TORCH_BACKEND"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[$(date '+%F %T')] ERROR: $*" >&2; exit 1; }

# path of the python interpreter of env <key>
env_python() {
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) echo "$ROOT/envs/$1/Scripts/python.exe" ;;
    *)                    echo "$ROOT/envs/$1/bin/python" ;;
  esac
}

# load registry/<key>.env   (one file per model; see registry/README.md for the variable list)
#   build time : PY  EDITABLE  BUILD_ENV  IMPORT_CHECK  POST_INSTALL
#   run time   : EXPERIMENT  MODES  MODEL_ID_SMALL  MODEL_ID_LARGE  ARGS_SMALL  ARGS_LARGE  ARGS_COMMON
#                DEVICE_DEFAULT  EXTRA_ENV  PREFETCH  WEIGHTS_SMALL  WEIGHTS_LARGE
load_model() {
  local key="$1"
  [ -f "$ROOT/registry/$key.env" ] || die "unknown model key '$key' (no registry/$key.env)"
  PY="3.11"; EDITABLE=""; BUILD_ENV=""; IMPORT_CHECK="pass"; POST_INSTALL=""
  EXPERIMENT=""; MODES="uts"
  MODEL_ID_SMALL=""; MODEL_ID_LARGE=""; ARGS_SMALL=""; ARGS_LARGE=""; ARGS_COMMON=""
  DEVICE_DEFAULT="cuda"; EXTRA_ENV=""; PREFETCH=""; WEIGHTS_SMALL=""; WEIGHTS_LARGE=""
  # shellcheck disable=SC1090
  source "$ROOT/registry/$key.env"
}

# the model keys, in run order
model_keys() { grep -v '^\s*#' "$ROOT/registry/ORDER.txt" | grep -v '^\s*$'; }

command -v uv >/dev/null 2>&1 || die "uv not found on PATH (install: https://docs.astral.sh/uv/getting-started/installation/)"
