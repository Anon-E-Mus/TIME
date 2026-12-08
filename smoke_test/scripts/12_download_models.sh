#!/usr/bin/env bash
# Step 12 - download model weights only (no data, no model env needed): bash run.sh scripts/12_download_models.sh [key ...]
# Needs only the helper env:  bash run.sh scripts/20_build_env.sh _data
#   PROFILE=large|small|both   which checkpoints (WEIGHTS_LARGE / WEIGHTS_SMALL in registry/<key>.env)    default large
#   DRY_RUN=1                  only list the repos and their download sizes
#   HF_HOME=<dir>              where the Hugging Face cache lives (default smoke_test/.hf-cache); the later runs must use the same
#   HF_TOKEN=<token>           optional, avoids anonymous rate limits / needed for gated repos
# VisionTS++ (registry PREFETCH) is prefetched with its own env if that is built, otherwise it downloads on its first run; TS-ICL
# downloads its own checkpoint on its first run. Repos that do not exist are reported, not fatal.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
PROFILE="${PROFILE:-large}"
case "$PROFILE" in small|large|both) ;; *) die "PROFILE must be small, large or both" ;; esac
PYDATA="$(env_python _data)"
[ -x "$PYDATA" ] || die "helper env missing - run: bash run.sh scripts/20_build_env.sh _data"

KEYS=("$@"); [ ${#KEYS[@]} -gt 0 ] || read -r -a KEYS <<< "$(model_keys | tr '\n' ' ')"

REPOS=()
for key in "${KEYS[@]}"; do
  load_model "$key"
  case "$PROFILE" in small) w="$WEIGHTS_SMALL" ;; large) w="$WEIGHTS_LARGE" ;; both) w="$WEIGHTS_SMALL $WEIGHTS_LARGE" ;; esac
  for r in $w; do REPOS+=("$r"); done
done
mapfile -t REPOS < <(printf '%s\n' ${REPOS[@]+"${REPOS[@]}"} | sed '/^$/d' | sort -u)
log "profile=$PROFILE: ${#REPOS[@]} Hugging Face repos; HF_HOME=$HF_HOME"
status=0
if [ "${#REPOS[@]}" -gt 0 ]; then
  "$PYDATA" "$ROOT/scripts/download_weights.py" ${DRY_RUN:+--dry-run} "${REPOS[@]}" || status=1
fi

# models whose checkpoint is a single file in a repo that holds several (registry PREFETCH, e.g. VisionTS++): the statement only needs
# huggingface_hub, so it runs in the model's env if that is built, otherwise in the helper env
mkdir -p "$ROOT/work"
for key in "${KEYS[@]}"; do
  load_model "$key"
  [ -n "$PREFETCH" ] || continue
  PYBIN="$(env_python "$key")"; [ -x "$PYBIN" ] || PYBIN="$PYDATA"
  for p in $([ "$PROFILE" = both ] && echo "small large" || echo "$PROFILE"); do
    if [ -n "${DRY_RUN:-}" ]; then log "[$key] would prefetch the $p checkpoint file into smoke_test/work/hf_models (see registry PREFETCH)"; continue; fi
    log "[$key] prefetch ($p)"
    ( export PROFILE="$p"; cd "$ROOT/work" && "$PYBIN" -c "$PREFETCH" ) || status=1
  done
done
exit "$status"
