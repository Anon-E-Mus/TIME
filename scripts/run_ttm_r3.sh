#!/usr/bin/env bash
set -euo pipefail

# Run TTM-R3 on the full TIME benchmark using uv (Python 3.11, as in the README).
# TTM-R3 needs a granite-tsfm release that contains the r3 architecture (0.3.12 does); the tested release is pinned.
# Extra arguments are passed to the experiment (the last --dataset wins), for example one dataset:
#   bash scripts/run_ttm_r3.sh --dataset "SG_PM25/H" --terms short
# Results go to output/results/TTM-R3/.

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required to run this script" >&2
  echo "install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-./output/results/TTM-R3}"
GRANITE_TSFM="${GRANITE_TSFM:-granite-tsfm==0.3.12}"

# pyarrow 26 needs NumPy 2, and TIME pins NumPy 1.26.
uv run --python 3.11 --with "${GRANITE_TSFM}" --with "pyarrow<26" python experiments/ttm_r3.py \
  --dataset all_datasets \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
