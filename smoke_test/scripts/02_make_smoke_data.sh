#!/usr/bin/env bash
# Step 02 - create the smoke datasets with TIME's own tooling. ONE ASHRAE site (site_04, 10 buildings, the full year of
# hourly readings, NaNs left as they are) is built twice:
#   ASHRAE_SMOKE_UTS/H : every building is its own univariate series      (10 series x 1 variate)   -> "uts" mode
#   ASHRAE_SMOKE_MTS/H : the 10 buildings together as one series          (1 series x 10 variates)  -> "mts" mode
# via  timebench.evaluation.dataset_builder  (--to-univariate for the UTS one). Both are registered in
# configs/datasets_smoke.yaml (test = last 168 h = 7 windows of 24 h); the experiments read it through --config,
# so TIME's own src/timebench/config/datasets.yaml is not touched. No covariates / weather are used.
#
# Input: a TIME-preprocessed ASHRAE site file (first column = timestamp, other columns = buildings), see docs/PREPROCESS.md.
#   SMOKE_SRC_CSV=/path/to/site_XX.csv      default: <repo>/data/processed_csv/ASHRAE/H/site_04.csv
# Needs the data env:  bash run.sh scripts/20_build_env.sh _data
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
PYBIN="$(env_python _data)"
[ -x "$PYBIN" ] || die "data env missing - run: bash run.sh scripts/20_build_env.sh _data"
SRC_CSV="${SMOKE_SRC_CSV:-$REPO/data/processed_csv/ASHRAE/H/site_04.csv}"
[ -f "$SRC_CSV" ] || die "source CSV not found: $SRC_CSV  (set SMOKE_SRC_CSV)"
SITE_FILE="$(basename "$SRC_CSV")"

CSV_DIR="$ROOT/data/processed_csv/ASHRAE_SMOKE/H"
HF_UTS="$ROOT/data/hf_dataset/ASHRAE_SMOKE_UTS/H"
HF_MTS="$ROOT/data/hf_dataset/ASHRAE_SMOKE_MTS/H"
rm -rf "$ROOT/data/processed_csv/ASHRAE_SMOKE" "$ROOT/data/hf_dataset"
mkdir -p "$CSV_DIR"

log "1/3 copying one site (all of its buildings, up to 10)"
"$PYBIN" "$ROOT/scripts/make_smoke_csv.py" --src "$(to_native "$SRC_CSV")" \
  --out "$(to_native "$CSV_DIR")/$SITE_FILE" --max-buildings 10

export PYTHONPATH="$NREPO/src"
log "2/3 building ASHRAE_SMOKE_MTS/H (multivariate)"
"$PYBIN" -m timebench.evaluation.dataset_builder \
  --csv-dir "$(to_native "$CSV_DIR")" --output-path "$(to_native "$HF_MTS")" --freq H
log "3/3 building ASHRAE_SMOKE_UTS/H (--to-univariate)"
"$PYBIN" -m timebench.evaluation.dataset_builder \
  --csv-dir "$(to_native "$CSV_DIR")" --output-path "$(to_native "$HF_UTS")" --freq H --to-univariate
log "smoke datasets ready under smoke_test/data/hf_dataset/ (registered in configs/datasets_smoke.yaml)"
