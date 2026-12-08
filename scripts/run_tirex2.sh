#!/usr/bin/env bash
set -euo pipefail

# Run TiRex-2 on the full TIME benchmark using uv (Python 3.11, as in the README).
# TiRex-2 is natively multivariate: multivariate datasets are forecast jointly.
# On a GPU, TiRex-2 builds a CUDA kernel with nvcc on the first forecast (CUDA toolkit matching torch, compute
# capability >= 8.0); use DEVICE=cpu otherwise. Extra arguments are passed to the experiment, for example:
#   DEVICE=cpu bash scripts/run_tirex2.sh --dataset "SG_PM25/H" --terms short
# Results go to output/results/TiRex-2/.

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required to run this script" >&2
  echo "install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

DEVICE="${DEVICE:-cuda}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/results/TiRex-2}"

# tirex-2 needs NumPy >= 2.1, which TIME's pinned datasets 2.17 does not support, so a current datasets is added here.
# (pyarrow<26 keeps pyarrow compatible with it.)
uv run --python 3.11 --with "tirex-2==0.5.0" --with "datasets>=4" --with "pyarrow<26" python experiments/tirex2_model.py \
  --dataset all_datasets \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  "$@"
