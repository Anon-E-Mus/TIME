#!/usr/bin/env bash
# Air-quality smoke data (same recipe as 02_make_smoke_data.sh, other source): ONE network (AURN), ONE pollutant (PM2.5),
# 10 stations, the last N_ROWS hourly rows of the already-imputed per-station files in ~/AirQualityData.
#   AQ_UTS/H: 10 series x 1 variate   AQ_MTS/H: 1 series x 10 variates   (registered in configs/datasets_aq_smoke.yaml)
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
PYBIN="$(env_python _data)"; [ -x "$PYBIN" ] || die "data env missing"
SRC="${AQ_SRC:-$HOME/AirQualityData/AURN/imputed}"; POLL="${AQ_POLLUTANT:-PM2.5}"
CSV_DIR="$ROOT/data/processed_csv/AQ_SMOKE/H"; HF_UTS="$ROOT/data/hf_dataset/AQ_SMOKE_UTS/H"; HF_MTS="$ROOT/data/hf_dataset/AQ_SMOKE_MTS/H"
rm -rf "$ROOT/data/processed_csv/AQ_SMOKE" "$HF_UTS" "$HF_MTS"; mkdir -p "$CSV_DIR"
log "1/3 merging 10 stations ($POLL) into one site file"
"$PYBIN" "$ROOT/scripts/make_aq_csv.py" --src "$SRC" --pollutant "$POLL" --out "$CSV_DIR/aurn_${POLL/./}.csv" --n-stations 10 --n-rows "${N_ROWS:-2000}"
export PYTHONPATH="$NREPO/src"
log "2/3 building AQ_SMOKE_MTS/H";  "$PYBIN" -m timebench.evaluation.dataset_builder --csv-dir "$CSV_DIR" --output-path "$HF_MTS" --freq H
log "3/3 building AQ_SMOKE_UTS/H";  "$PYBIN" -m timebench.evaluation.dataset_builder --csv-dir "$CSV_DIR" --output-path "$HF_UTS" --freq H --to-univariate
