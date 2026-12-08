#!/usr/bin/env bash
# Diagnostic: does the TTM-R3 checkpoint mix information across channels (variates)?
# (It does not: changing the other channels leaves a channel's forecast bit-for-bit unchanged.)
#   bash run.sh diagnostics/ttm_r3_channels.sh [hf_repo]       default ibm-research/ttm-r3
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib.sh"
PYBIN="$(env_python ttm_r3)"
[ -x "$PYBIN" ] || die "env ttm_r3 not built"
"$PYBIN" "$ROOT/diagnostics/diag_ttm_channels.py" "${1:-ibm-research/ttm-r3}" 2>&1 | grep -v "UserWarning\|warnings.warn\|^INFO\|Loading weights"
