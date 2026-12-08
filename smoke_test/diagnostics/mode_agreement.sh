#!/usr/bin/env bash
# Diagnostic: how different are each model's multivariate (mts) forecasts from its univariate (uts) forecasts?
# rel_diff 0 / corr 1 means the model treats the variates independently.
#   PROFILE=small|large   (default small)     bash run.sh diagnostics/mode_agreement.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib.sh"
PROFILE="${PROFILE:-small}"
PYBIN="$(env_python _data)"
[ -x "$PYBIN" ] || die "data env missing - run: bash run.sh scripts/20_build_env.sh _data"
# shellcheck disable=SC2046
"$PYBIN" "$ROOT/diagnostics/diag_mode_agreement.py" --output-root "$(to_native "$ROOT/output/$PROFILE")" --keys $(model_keys)
