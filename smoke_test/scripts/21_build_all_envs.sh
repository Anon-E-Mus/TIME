#!/usr/bin/env bash
# Step 21 - build every model env listed in registry/ORDER.txt, one after another, by calling
# scripts/20_build_env.sh for each key. A failure does NOT stop the loop; the outcome of each
# key is appended to logs/build_status.tsv and summarised at the end.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
STATUS="$ROOT/logs/build_status.tsv"
mkdir -p "$ROOT/logs"
: > "$STATUS"
printf 'key\tresult\tseconds\n' >> "$STATUS"

fail=0
for key in $(model_keys); do
  t0=$(date +%s)
  if bash "$ROOT/scripts/20_build_env.sh" "$key"; then res=BUILD_OK; else res=BUILD_FAILED; fail=$((fail+1)); fi
  printf '%s\t%s\t%s\n' "$key" "$res" "$(( $(date +%s) - t0 ))" >> "$STATUS"
done

log "build summary (logs/build_status.tsv):"
column -t -s $'\t' "$STATUS" || cat "$STATUS"
[ "$fail" -eq 0 ] || log "$fail env(s) failed to build - see the per-step output above"
exit 0
