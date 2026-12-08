#!/usr/bin/env bash
# Step 31 - run every model in registry/ORDER.txt in every mode it supports (calls scripts/30_run_smoke.sh per key).
# Same environment switches as step 30 (PROFILE, CONTEXT_LENGTH, BATCH_SIZE, DEVICE, TERMS, DS_UTS, DS_MTS, TIME_DATASET_DIR).
# A failure does not stop the loop. Per-model console output: logs/smoke/<profile>_<key>.log ; per-run rows: logs/run_status.tsv.
# NOTE: the experiment scripts catch their own exceptions, so "process_exit 0" does not mean success - use step 40.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
PROFILE="${PROFILE:-small}"
mkdir -p "$ROOT/logs/smoke"
rm -f "$ROOT/logs/run_status.tsv"

for key in $(model_keys); do
  log "================ $key  (profile=$PROFILE) ================"
  bash "$ROOT/scripts/30_run_smoke.sh" "$key" 2>&1 | tee "$ROOT/logs/smoke/${PROFILE}_${key}.log" || true
done
log "run summary (logs/run_status.tsv):"
column -t -s $'\t' "$ROOT/logs/run_status.tsv" || cat "$ROOT/logs/run_status.tsv"
exit 0
