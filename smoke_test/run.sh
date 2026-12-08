#!/usr/bin/env bash
# Traceable runner. EVERY action in this project is executed through this wrapper:
#
#     bash run.sh scripts/<name>.sh [args...]
#
# It (1) appends a START and a FINISH line to logs/commands.log  (the exact terminal
# commands that were run, with exit code and duration) and (2) keeps the full console
# output of that run in logs/runs/<timestamp>_<name>.log.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 1 ] || { echo "usage: bash run.sh scripts/<name>.sh [args...]"; exit 2; }
[ -f "$ROOT/$1" ] || { echo "error: $1 not found under $ROOT"; exit 2; }

mkdir -p "$ROOT/logs/runs"
TS="$(date +%Y%m%d_%H%M%S)"
NAME="$(basename "$1" .sh)"
[ $# -ge 2 ] && NAME="${NAME}_$(echo "$2" | tr -c 'A-Za-z0-9._-' '_')"
LOG="$ROOT/logs/runs/${TS}_${NAME}.log"

START=$(date +%s)
echo "[$(date '+%F %T')] START  bash run.sh $*   (log: logs/runs/$(basename "$LOG"))" | tee -a "$ROOT/logs/commands.log"
( cd "$ROOT" && bash "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
END=$(date +%s)
echo "[$(date '+%F %T')] FINISH bash run.sh $*   exit=$RC  seconds=$((END-START))" | tee -a "$ROOT/logs/commands.log"
exit "$RC"
