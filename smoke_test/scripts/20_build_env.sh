#!/usr/bin/env bash
# Step 20 - build ONE uv virtual environment:   bash run.sh scripts/20_build_env.sh <key>
#   - env location : envs/<key>
#   - requirements : requirements/<key>.txt   (+ editable repos listed in registry/<key>.env)
#   - after install: the exact resolved versions are written to requirements/lock/<key>.freeze.txt
# Environment switches:
#   FORCE=1   delete and rebuild an existing env
#   LOCKED=1  install exactly the versions in requirements/lock/<key>.freeze.txt (use this on a new machine
#             to reproduce the environment that was tested here)
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
KEY="${1:?usage: bash run.sh scripts/20_build_env.sh <key>}"
load_model "$KEY"

REQ="$ROOT/requirements/$KEY.txt"
[ -f "$REQ" ] || die "missing $REQ"
ENVDIR="$ROOT/envs/$KEY"
LOCKFILE="$ROOT/requirements/lock/$KEY.freeze.txt"
mkdir -p "$ROOT/requirements/lock" "$ROOT/logs"

if [ -d "$ENVDIR" ] && [ "${FORCE:-0}" != "1" ]; then
  log "env $KEY already exists (FORCE=1 to rebuild); re-using it"
else
  rm -rf "$ENVDIR"
  log "[$KEY] creating venv with python $PY"
  uv venv --python "$PY" "$(to_native "$ENVDIR")"
fi
PYBIN="$(env_python "$KEY")"
PYN="$(to_native "$PYBIN")"

NODEPS=""
if [ "${LOCKED:-0}" = "1" ] && [ -f "$LOCKFILE" ]; then
  log "[$KEY] installing pinned versions from requirements/lock/$KEY.freeze.txt"
  uv pip install --python "$PYN" -r "$(to_native "$LOCKFILE")"
  NODEPS="--no-deps"
else
  log "[$KEY] installing requirements/$KEY.txt (torch backend: $TORCH_BACKEND)"
  uv pip install --python "$PYN" -r "$(to_native "$REQ")"
fi

for rel in $EDITABLE; do
  [ -d "$ROOT/$rel" ] || die "[$KEY] editable repo $rel not found - run scripts/10_clone_third_party.sh first"
  log "[$KEY] editable install of $rel"
  # shellcheck disable=SC2086
  env $BUILD_ENV uv pip install --python "$PYN" $NODEPS -e "$(to_native "$ROOT/$rel")"
done

if [ -n "$POST_INSTALL" ]; then
  # packages installed AFTER the requirements, overriding their pins (e.g. a Blackwell-capable torch over uni2ts' torch<2.5)
  log "[$KEY] post-install: $POST_INSTALL"
  # shellcheck disable=SC2086
  uv pip install --python "$PYN" $POST_INSTALL
fi

uv pip freeze --python "$PYN" --exclude-editable > "$LOCKFILE"
log "[$KEY] wrote requirements/lock/$KEY.freeze.txt ($(wc -l < "$LOCKFILE") packages)"

log "[$KEY] import check: $IMPORT_CHECK"
"$PYBIN" -c "$IMPORT_CHECK"
log "[$KEY] env OK  ($(du -sh "$ENVDIR" | cut -f1) apparent size; hardlinked packages are shared with the uv cache)"
