#!/usr/bin/env bash
# Diagnostic: does tsfm_public's plain TinyTimeMixerForPrediction load every weight of the TTM-R3 checkpoint?
# (It does not: the checkpoint is a decomposed trend + residual model, which is why experiments/ttm_r3.py picks the class from the config.)
#   bash run.sh diagnostics/ttm_r3_weights.sh [hf_repo]        default ibm-research/ttm-r3
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib.sh"
PYBIN="$(env_python ttm_r3)"
[ -x "$PYBIN" ] || die "env ttm_r3 not built"
"$PYBIN" "$ROOT/diagnostics/diag_ttm_r3.py" "${1:-ibm-research/ttm-r3}" 2>&1 | grep -v "UserWarning\|warnings.warn"
