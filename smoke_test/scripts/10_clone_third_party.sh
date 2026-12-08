#!/usr/bin/env bash
# Step 10 - clone the third-party model repos some experiments import from source.
#   timesfm       : google-research/timesfm      (provides `timesfm` and `timesfm3`; pinned to the commit TIME used)
#   Kairos        : foundation-model-research/Kairos  (provides `tsfm.model.kairos`)
#   granite-tsfm  : ibm-granite/granite-tsfm     (provides `tsfm_public`: PatchTST-FM, TinyTimeMixer)
# Resolved commit hashes are written to registry/third_party.lock; later runs (and other machines) re-use that
# lock so the checkout is identical.  Delete a line in the lock to re-resolve that repo to the default branch.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
command -v git >/dev/null || die "git not found"
mkdir -p "$ROOT/third_party" "$ROOT/registry"
LOCK="$ROOT/registry/third_party.lock"
touch "$LOCK"

# name | url | default ref (used only if the lock has no entry)
REPOS=(
  "timesfm|https://github.com/google-research/timesfm.git|918df02c9d366b2145bc5876135fa2131d3ed2a6"
  "Kairos|https://github.com/foundation-model-research/Kairos.git|HEAD"
  "granite-tsfm|https://github.com/ibm-granite/granite-tsfm.git|HEAD"
)

for entry in "${REPOS[@]}"; do
  IFS='|' read -r name url defref <<<"$entry"
  dir="$ROOT/third_party/$name"
  ref="$(awk -v n="$name" '$1==n{print $3}' "$LOCK")"
  ref="${ref:-$defref}"
  if [ -d "$dir/.git" ]; then
    log "$name: already cloned ($(git -C "$dir" rev-parse HEAD)); skipping"
  else
    log "$name: cloning $url @ $ref"
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url"
    git -C "$dir" -c core.longpaths=true fetch --depth 1 origin "$ref"
    git -C "$dir" -c core.longpaths=true checkout -q FETCH_HEAD
  fi
  sha="$(git -C "$dir" rev-parse HEAD)"
  grep -q "^$name " "$LOCK" || echo "$name $url $sha" >> "$LOCK"
  log "$name @ $sha"
done
log "lock file: registry/third_party.lock"
cat "$LOCK"
