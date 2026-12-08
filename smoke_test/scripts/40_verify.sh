#!/usr/bin/env bash
# Step 40 - verify all outputs of a profile (shape, NaN/inf, quantile order, metrics) and compare uts vs mts.
#   PROFILE=small|large   (default small)           reads output/<profile>/
#   EXPECT_BUILDINGS=10 EXPECT_WINDOWS=7 EXPECT_HORIZON=24   shape expectations of the smoke data (set EXPECT_BUILDINGS=0 /
#                                                  EXPECT_WINDOWS=0 to skip the check for a different dataset)
# Writes output/<profile>/summary.csv and output/<profile>/uts_vs_mts.csv
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
PROFILE="${PROFILE:-small}"
PYBIN="$(env_python _data)"
[ -x "$PYBIN" ] || die "data env missing - run: bash run.sh scripts/20_build_env.sh _data"

CELLS=()
for key in $(model_keys); do
  load_model "$key"
  for mode in $MODES; do CELLS+=("$key:$mode"); done
done
"$PYBIN" "$ROOT/scripts/verify_outputs.py" --output-root "$(to_native "$ROOT/output/$PROFILE")" \
  --buildings "${EXPECT_BUILDINGS:-10}" --windows "${EXPECT_WINDOWS:-7}" --horizon "${EXPECT_HORIZON:-24}" \
  --cells "${CELLS[@]}"
