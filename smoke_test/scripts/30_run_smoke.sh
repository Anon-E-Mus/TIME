#!/usr/bin/env bash
# Step 30 - run ONE model's TIME experiment script (<repo>/experiments/<script>) on the smoke datasets:
#     bash run.sh scripts/30_run_smoke.sh <key> [mode]
# mode: uts | mts   (default: every mode the model supports, from MODES in registry/<key>.env)
#   uts = ASHRAE_SMOKE_UTS/H, each of the 10 buildings forecast on its own
#   mts = ASHRAE_SMOKE_MTS/H, the 10 buildings forecast jointly (only for models whose TIME script handles variates jointly)
# Everything that changes between the small test and the real run is configurable by environment variables:
#   PROFILE=small|large      which checkpoint (ARGS_SMALL / ARGS_LARGE in the registry file)          default small
#   CONTEXT_LENGTH=N         context window fed to the models (the @CTX@ placeholder)                 default 168
#   BATCH_SIZE=N             the @BS@ placeholder                                                      default 4 (small) / 32 (large)
#   DEVICE=cuda|cpu          the @DEVICE@ placeholder                                                  default per model (registry)
#   TERMS="short medium long" forecast terms                                                           default short
#   CONFIG=<yaml>            datasets config passed with --config                                      default configs/datasets_smoke.yaml
#   DS_UTS=<name> DS_MTS=<name>  dataset names (e.g. ASHRAE_UTS/H and ASHRAE_MTS/H with CONFIG=configs/datasets_ashrae.yaml)
#   TIME_DATASET_DIR=<dir>   root of the Arrow datasets                                                default smoke_test/data/hf_dataset
#   OUT_TAG=<x>              keep a run apart: output/<profile>_<x>/
# The experiment runs with smoke_test/work as its working directory (downloaded checkpoints etc. land there, not in the repo).
# The exact command line of every run is printed, and a row is appended to logs/run_status.tsv.
# Results: output/<profile>/<key>/<mode>/<dataset>/<term>/{predictions.npz,metrics.npz,config.json}
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
KEY="${1:?usage: bash run.sh scripts/30_run_smoke.sh <key> [mode]}"
MODE_ARG="${2:-}"
load_model "$KEY"

PROFILE="${PROFILE:-small}"
case "$PROFILE" in
  small) SIZE_ARGS="$ARGS_SMALL"; MODEL_ID="$MODEL_ID_SMALL"; BS_DEFAULT=4 ;;
  large) SIZE_ARGS="$ARGS_LARGE"; MODEL_ID="$MODEL_ID_LARGE"; BS_DEFAULT=32 ;;
  *) die "PROFILE must be small or large (got '$PROFILE')" ;;
esac
export PROFILE
CTX="${CONTEXT_LENGTH:-168}"; BS="${BATCH_SIZE:-$BS_DEFAULT}"; DEV="${DEVICE:-$DEVICE_DEFAULT}"
TERMS="${TERMS:-short}"
DS_UTS="${DS_UTS:-ASHRAE_SMOKE_UTS/H}"; DS_MTS="${DS_MTS:-ASHRAE_SMOKE_MTS/H}"
CONFIG="${CONFIG:-$ROOT/configs/datasets_smoke.yaml}"
export TIME_DATASET="$(to_native "${TIME_DATASET_DIR:-$ROOT/data/hf_dataset}")"

PYBIN="$(env_python "$KEY")"
[ -x "$PYBIN" ] || die "env for $KEY not built - run: bash run.sh scripts/20_build_env.sh $KEY"
SCRIPT="$REPO/experiments/$EXPERIMENT"
[ -f "$SCRIPT" ] || die "experiment script not found: $SCRIPT"
[ -f "$CONFIG" ] || die "datasets config not found: $CONFIG"

MODES_TO_RUN="${MODE_ARG:-$MODES}"
EXTRA_ENV_EXPANDED="$(eval echo "$EXTRA_ENV")"
STATUS="$ROOT/logs/run_status.tsv"
WORK="$ROOT/work"
mkdir -p "$ROOT/logs" "$WORK"
[ -f "$STATUS" ] || printf 'profile\tkey\tmode\tprocess_exit\tseconds\n' > "$STATUS"

ARGS="$ARGS_COMMON"
ARGS="${ARGS//@CTX@/$CTX}"; ARGS="${ARGS//@BS@/$BS}"; ARGS="${ARGS//@DEVICE@/$DEV}"

if [ -n "$PREFETCH" ]; then
  log "[$KEY] prefetch: $PREFETCH"
  ( cd "$WORK" && "$PYBIN" -c "$PREFETCH" )
fi

any_fail=0
for mode in $MODES_TO_RUN; do
  case " $MODES " in *" $mode "*) ;; *) die "model $KEY does not support mode '$mode' (supported: $MODES)";; esac
  case "$mode" in uts) DS="$DS_UTS" ;; mts) DS="$DS_MTS" ;; *) die "unknown mode $mode" ;; esac
  OUT="$ROOT/output/${PROFILE}${OUT_TAG:+_$OUT_TAG}/$KEY/$mode"
  rm -rf "$OUT"; mkdir -p "$OUT"
  log "[$KEY/$mode] profile=$PROFILE model=$MODEL_ID dataset=$DS"
  log "[$KEY/$mode] CMD: (cd smoke_test/work) env ${EXTRA_ENV_EXPANDED} TIME_DATASET=$TIME_DATASET $PYBIN experiments/$EXPERIMENT --dataset $DS --terms $TERMS --config $CONFIG --output-dir $OUT $SIZE_ARGS $ARGS"
  t0=$(date +%s)
  set +e
  # shellcheck disable=SC2086
  ( cd "$WORK" && env $EXTRA_ENV_EXPANDED "$PYBIN" "$(to_native "$SCRIPT")" \
      --dataset "$DS" --terms $TERMS --config "$(to_native "$CONFIG")" --output-dir "$(to_native "$OUT")" $SIZE_ARGS $ARGS )
  rc=$?
  set -e
  [ "$rc" -eq 0 ] || any_fail=1
  printf '%s\t%s\t%s\t%s\t%s\n' "$PROFILE" "$KEY" "$mode" "$rc" "$(( $(date +%s) - t0 ))" >> "$STATUS"
  log "[$KEY/$mode] process exit=$rc"
done
exit "$any_fail"
