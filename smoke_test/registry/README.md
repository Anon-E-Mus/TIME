# registry/<key>.env - one file per model (bash syntax, sourced by scripts/lib.sh `load_model`)

Build time (scripts/20_build_env.sh)
* `PY`            python version of the env
* `EDITABLE`      repos under third_party/ installed with `uv pip install -e`
* `BUILD_ENV`     VAR=value pairs set while installing those repos
* `IMPORT_CHECK`  python statement that must succeed once the env is built
Requirements live in `requirements/<key>.txt`.

Run time (scripts/30_run_smoke.sh)
* `EXPERIMENT`    file in `<repo>/experiments/`
* `MODES`         `uts`, `mts` or both (mts only where the TIME script forecasts variates jointly)
* `MODEL_ID_SMALL / MODEL_ID_LARGE`   checkpoints (documentation / log line)
* `ARGS_SMALL / ARGS_LARGE`           size-specific CLI args, selected by PROFILE=small|large
* `ARGS_COMMON`   other CLI args; placeholders `@CTX@` (CONTEXT_LENGTH), `@BS@` (BATCH_SIZE), `@DEVICE@` (DEVICE)
* `DEVICE_DEFAULT` cuda or cpu when DEVICE is not set
* `EXTRA_ENV`     VAR=value pairs exported to the experiment process (`$NROOT` / `$NREPO` = native paths of smoke_test/ and the repo)
* `PREFETCH`      python statement run in the model's env (cwd smoke_test/work) before the experiment, e.g. to fetch one checkpoint
* `WEIGHTS_SMALL / WEIGHTS_LARGE`   Hugging Face repos (space separated) fetched by scripts/12_download_models.sh for each profile

Other files: `ORDER.txt` (keys in run order), `third_party.lock` (pinned commits of the cloned repos), `_data.env` (helper env).

`POST_INSTALL` (optional, build time): extra pip requirements installed after `requirements/<key>.txt`, overriding its pins
(moirai2 uses it to replace uni2ts' `torch<2.5` with a build that has Blackwell / RTX 50xx kernels).
