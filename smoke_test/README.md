# smoke_test - check 15 TSFMs on a small ASHRAE slice

Runs the TIME experiment scripts of 15 time series foundation models on a tiny dataset (one ASHRAE site: 10 buildings, a year of
hourly readings, the last 7 days as 7 test windows of 24 h) with each model's smallest checkpoint, then checks that every model
produced valid output. It exists to prove each model's environment and output format work before the large runs; the numbers are
not a ranking. It only adds files: it reads `experiments/` and `src/` and changes nothing in them.

Models (`registry/ORDER.txt`): chronos3, chronos2, timesfm3, timesfm2p5, moirai2, ttm_r3, kairos, patchtst_fm_r2, visiontspp,
toto, tirex, sundial, timestral, tsicl, tirex2.

## How it works
* **uv environments**, one per model, in `smoke_test/envs/<key>` (git-ignored), installed from `requirements/<key>.txt` (taken from
  each model's `scripts/run_<model>.sh`, or from its repo / PyPI page for models added here). Models do not share an env because
  their pins conflict. uv's cache sits next to the envs, so packages such as torch are hardlinked instead of copied.
* **Registry**: `registry/<key>.env` holds the experiment script, the supported modes, the small / large checkpoint arguments and the
  Windows / device switches (variables are listed in `registry/README.md`).
* **Third-party repos** that some models need (timesfm, Kairos, granite-tsfm) are cloned to `third_party/` at the commits in
  `registry/third_party.lock`.
* **Traceability**: every action runs through `bash run.sh <script> [args]`, which appends the command, exit code and duration to
  `logs/commands.log` and keeps the full output in `logs/runs/`.

## Data and modes
`scripts/02_make_smoke_data.sh` builds two datasets with TIME's `dataset_builder` from a TIME-preprocessed ASHRAE site file
(`docs/PREPROCESS.md`; default `<repo>/data/processed_csv/ASHRAE/H/site_04.csv`, or `SMOKE_SRC_CSV=...`):
* `ASHRAE_SMOKE_UTS/H` - 10 series x 1 variate -> mode **uts**: each building forecast on its own (all 15 models);
* `ASHRAE_SMOKE_MTS/H` - 1 series x 10 variates -> mode **mts**: the buildings forecast jointly (only chronos2, chronos3, timesfm3,
  visiontspp, toto, timestral, tirex2; the others forecast every variate independently, so a joint run equals the univariate one).

They are registered in `configs/datasets_smoke.yaml`, passed to the experiments with `--config`; TIME's own `datasets.yaml` is not
touched. No covariates / weather are used.

## Commands
Run from `smoke_test/` in bash (Git Bash on Windows). `uv` and `git` must be on PATH.
```bash
bash run.sh scripts/00_check_prereqs.sh              # machine info -> logs/system_info.txt
bash run.sh scripts/10_clone_third_party.sh          # timesfm / Kairos / granite-tsfm at the pinned commits
bash run.sh scripts/20_build_env.sh _data            # helper env (dataset builder + verifier)
bash run.sh scripts/02_make_smoke_data.sh            # the two smoke datasets
bash run.sh scripts/21_build_all_envs.sh             # the 15 model envs; per-key result in logs/build_status.tsv

# one model at a time (all of its modes):
for k in $(grep -v '^#' registry/ORDER.txt); do bash run.sh scripts/30_run_smoke.sh "$k"; done
# or: bash run.sh scripts/30_run_smoke.sh chronos3 mts      (one model, one mode)

bash run.sh scripts/40_verify.sh                     # output/small/summary.csv and output/small/uts_vs_mts.csv
```
`scripts/31_run_all_smoke.sh` runs all models in one call. `40_verify.sh` checks shape, NaN / inf, quantile order and metrics of every
run and compares uts with mts building by building. To re-use downloads from another checkout, set `UV_CACHE_DIR` and `HF_HOME`.

## Downloading the models only (no data needed)
`scripts/12_download_models.sh` fetches the Hugging Face weights of the registry models without running anything. It needs only the
helper env (`bash run.sh scripts/20_build_env.sh _data`, built from a requirements file, no dataset involved):
```bash
PROFILE=large DRY_RUN=1 bash run.sh scripts/12_download_models.sh     # list the repos and their sizes, download nothing
PROFILE=large bash run.sh scripts/12_download_models.sh               # download (PROFILE=small | large | both)
bash run.sh scripts/12_download_models.sh kairos chronos3             # only some models
```
Weights go to the Hugging Face cache (`HF_HOME`, default `smoke_test/.hf-cache`); runs must use the same `HF_HOME` to find them.
It is safe to re-run: every file is checked against the cache first, repos that are already complete are reported as
"already present" and skipped, and a partly downloaded repo only fetches its missing files (`DRY_RUN=1` shows which is which).
Repos that do not exist are reported and skipped (e.g. there is no `moirai-2.0-R-large`). VisionTS++ is the exception: its Hub repo
holds several checkpoints (4 GB in all), so only the one file of the chosen profile is fetched (base 460 MB, large 1.3 GB) into
`smoke_test/work/hf_models/VisionTSpp`, which is where `experiments/visiontspp.py` looks when run from `smoke_test/work`; for runs from the
repo root, copy or link that folder to `<repo>/hf_models/VisionTSpp`. TS-ICL (`taharnbl/TS-ICL`, 219 MB) is an ordinary Hub repo.

## Switching to the larger models and the full dataset
Environment variables on `scripts/30_run_smoke.sh` / `31_run_all_smoke.sh`:
```
PROFILE=large                      # checkpoints from ARGS_LARGE in registry/<key>.env (default: small)
CONTEXT_LENGTH=168  BATCH_SIZE=32  DEVICE=cuda  TERMS="short medium long"
CONFIG=configs/datasets_ashrae.yaml  DS_UTS=ASHRAE_UTS/H  DS_MTS=ASHRAE_MTS/H  TIME_DATASET_DIR=/path/to/hf_dataset
OUT_TAG=<x>                        # keep a run apart: output/<profile>_<x>/
```
e.g. `PROFILE=large CONFIG=configs/datasets_ashrae.yaml DS_UTS=ASHRAE_UTS/H DS_MTS=ASHRAE_MTS/H bash run.sh scripts/30_run_smoke.sh chronos3`,
then `PROFILE=large EXPECT_BUILDINGS=0 EXPECT_WINDOWS=0 bash run.sh scripts/40_verify.sh`. Only chronos3, kairos, timestral
and visiontspp have a different larger checkpoint; the others have a single released one (see the comments in each registry file;
the ttm_r3 large path is untested).

## Notes on individual models
* **chronos3** runs TIME's own script unmodified: it has no context-length option, so it sees each series' full history (the other
  models get `CONTEXT_LENGTH`, default 168).
* **timesfm2p5, tirex2, chronos3** need `TORCHDYNAMO_DISABLE=1` on Windows (no Triton / no MSVC `cl`); set automatically in their
  registry files, not needed on Linux.
* **tirex2** runs on cpu by default (its README: cuda needs nvcc and compute capability >= 8.0; Windows is untested upstream).
* **ttm_r3**: the checkpoint is a decomposed model, channel-independent; built for a 512-point context (use `CONTEXT_LENGTH=512`).
* **patchtst_fm_r2**, **ttm_r3** and **tirex2** have their own experiment + run scripts in `experiments/` and `scripts/`.
* **kairos** pins `datasets<5`, **toto** pins `setuptools<81`, **visiontspp** adds `requests` (undeclared dependencies of those packages).
* `diagnostics/` holds the checks behind the uts-only decisions (`mode_agreement.sh`, `ttm_r3_channels.sh`, `ttm_r3_weights.sh`).
* `requirements/lock/` (git-ignored) receives the exact versions resolved on your machine by `20_build_env.sh`;
  `LOCKED=1 bash run.sh scripts/20_build_env.sh <key>` re-installs exactly those on the same machine.

## Air-quality smoke test (AirQualityData)

Same recipe on the air-quality data (AURN, PM2.5, 10 stations, last 2000 hourly rows of the already-imputed per-station files;
`AQ_SRC` / `AQ_POLLUTANT` / `N_ROWS` override the source folder, pollutant and length):

```bash
bash run.sh scripts/02b_make_airquality_data.sh      # -> data/hf_dataset/AQ_SMOKE_UTS/H and AQ_SMOKE_MTS/H
CONFIG=configs/datasets_aq_smoke.yaml DS_UTS=AQ_SMOKE_UTS/H DS_MTS=AQ_SMOKE_MTS/H \
  PROFILE=large DEVICE=cuda CUDA_VISIBLE_DEVICES=0 OUT_TAG=aq bash run.sh scripts/31_run_all_smoke.sh   # one model at a time, context 168, horizon 24
```

## Imputing the raw air-quality data (SoftImpute only)

`scripts/impute_airquality.py` cleans the raw per-station CSVs and fills their internal gaps with one method for every dataset: SoftImpute (low-rank matrix
completion across the stations of a network / country and pollutant). Cleaning removes negatives, sentinel codes (-9999, 9999, ...), values above 5000, log-scale
outliers and frozen runs. Leading/trailing hours, gaps longer than `--max-gap-hours` (720) and every series' last `--hold-out-hours` (336) are left empty;
stations with too little data or too weak a correlation with the rest of their network (`--min-corr`, 0.5) are not imputed (`keep=0`). All filled values are >= 0.
Only numpy, pandas and scikit-learn are needed; the full description is in the script's docstring.

```bash
uv run --python 3.11 --with numpy --with pandas --with scikit-learn python scripts/impute_airquality.py \
    --src <raw root with <NETWORK>/processed/*.csv> --out <out dir> --write-flags --workers 4          # --only AURN/NO2 to run one group
uv run --python 3.11 --with numpy --with pandas --with scikit-learn python scripts/test_impute_airquality.py   # checks on a synthetic network
```
