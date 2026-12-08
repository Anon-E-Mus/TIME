"""
TTM-R3 (IBM TinyTimeMixer, 3rd generation) experiments for time series forecasting.

Requires:
    granite-tsfm with the TTM-R3 architecture (provides `tsfm_public`), see scripts/run_ttm_r3.sh

Model: ibm-research/ttm-r3 (context 512, native horizon 30, multi-quantile head, decomposed trend + residual).
The zero-shot checkpoint is channel-independent, so every variate is forecast as its own univariate series
(to_univariate=True for multivariate datasets).

Each context is cropped to the last --context-length points (default: the model's 512) and LEFT-padded with
zeros to the model's fixed context, with `past_observed_mask` marking real points (1) vs padding / NaN (0).
The first `prediction_length` steps of the 9 quantiles (0.1 ... 0.9) in `quantile_outputs` are used.
The checkpoint is a decomposed model: the class is chosen from its config and the script stops if any weight
fails to load (the plain TinyTimeMixerForPrediction class would silently run on random weights).

Usage:
    python experiments/ttm_r3.py
    python experiments/ttm_r3.py --dataset "SG_PM25/H" --terms short medium long
    python experiments/ttm_r3.py --dataset all_datasets  # Run all datasets from config
    python experiments/ttm_r3.py --selector get_model --model-path ibm-granite/granite-timeseries-ttm-r3 --use-lite
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

# Ensure timebench is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from dotenv import load_dotenv
from gluonts.time_feature import get_seasonality

import inspect

from tsfm_public.models.tinytimemixer import (
    TinyTimeMixerConfig,
    TinyTimeMixerForDecomposedPrediction,
    TinyTimeMixerForPrediction,
)

from timebench.evaluation.saver import save_window_predictions
from timebench.evaluation.data import (
    Dataset,
    get_dataset_settings,
    load_dataset_config,
)
from timebench.evaluation.utils import get_available_terms

load_dotenv()

DEFAULT_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_ttm(model_path, selector, context_length, prediction_length, use_lite, device):
    if selector == "direct":
        # TTM-R3 checkpoints are DECOMPOSED models (config.decompose = true: trend_forecaster.* + residual_forecaster.*
        # weights). The plain TinyTimeMixerForPrediction class has no slots for those weights and would silently run on
        # random weights, so the class is chosen from the checkpoint's own config and ANY missing / unexpected weight is fatal.
        cfg = TinyTimeMixerConfig.from_pretrained(model_path)
        cls = TinyTimeMixerForDecomposedPrediction if getattr(cfg, "decompose", False) else TinyTimeMixerForPrediction
        model, info = cls.from_pretrained(model_path, output_loading_info=True)
        bad = {k: len(info.get(k, [])) for k in ("missing_keys", "unexpected_keys", "mismatched_keys") if info.get(k)}
        if bad:
            raise RuntimeError(
                f"{cls.__name__} did not load every weight of {model_path}: {bad} "
                "(random weights would give meaningless forecasts); check the installed granite-tsfm version."
            )
        print(f"  loaded with {cls.__name__} (decompose={getattr(cfg, 'decompose', False)}); all checkpoint weights matched")
    else:
        # IBM's own checkpoint selector: picks the (context, horizon) revision from tsfm_public's ttm.yaml
        from tsfm_public.toolkit.get_model import get_model

        model = get_model(
            model_path,
            context_length=context_length,
            prediction_length=prediction_length,
            use_lite=use_lite,
            force_return="zeropad",
        )
    return model.to(device).eval()


def make_batch(contexts, model_ctx):
    """Left-pad / crop each 1-D context to model_ctx. Returns values and observed mask, both (B, model_ctx, 1)."""
    b = len(contexts)
    x = np.zeros((b, model_ctx, 1), dtype=np.float32)
    m = np.zeros((b, model_ctx, 1), dtype=np.float32)
    for i, s in enumerate(contexts):
        s = np.asarray(s, dtype=np.float32)[-model_ctx:]
        obs = np.isfinite(s)
        x[i, model_ctx - len(s):, 0] = np.where(obs, s, 0.0)
        m[i, model_ctx - len(s):, 0] = obs.astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(m)


def run_ttm_r3_experiment(
    dataset_name: str,
    terms: list[str] | None = None,
    model_path: str = "ibm-research/ttm-r3",
    selector: str = "direct",
    use_lite: bool = False,
    context_length: int | None = None,
    output_dir: str | None = None,
    batch_size: int = 64,
    config_path: Path | None = None,
    quantile_levels: list[float] | None = None,
    device: str | None = None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading configuration...")
    config = load_dataset_config(config_path)

    if terms is None:
        terms = get_available_terms(dataset_name, config)
        if not terms:
            raise ValueError(f"No terms defined for dataset '{dataset_name}' in config")
    if quantile_levels is None:
        quantile_levels = DEFAULT_QUANTILE_LEVELS

    if output_dir is None:
        output_dir = "./output/results/TTM-R3"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_path} (selector={selector}, lite={use_lite}) on {device}")
    print(f"Terms: {terms}")
    print(f"{'='*60}")

    for term in terms:
        print(f"\n--- Term: {term} ---")

        settings = get_dataset_settings(dataset_name, term, config)
        prediction_length = settings.get("prediction_length")
        test_length = settings.get("test_length")
        val_length = settings.get("val_length")
        print(
            "  Config: prediction_length={}, test_length={}, val_length={}".format(
                prediction_length, test_length, val_length
            )
        )

        model = load_ttm(model_path, selector, context_length or 512, prediction_length, use_lite, device)
        model_ctx = model.config.context_length
        model_pred = model.config.prediction_length
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  TTM loaded: params={n_params:,} context_length={model_ctx} prediction_length={model_pred}")
        if prediction_length > model_pred:
            raise ValueError(
                f"requested horizon {prediction_length} > the checkpoint's native horizon {model_pred}; "
                "use --selector get_model to pick a longer-horizon revision"
            )
        crop = min(context_length or model_ctx, model_ctx)

        to_univariate = (
            False
            if Dataset(name=dataset_name, term=term, to_univariate=False).target_dim == 1
            else True
        )
        dataset = Dataset(
            name=dataset_name,
            term=term,
            to_univariate=to_univariate,
            prediction_length=prediction_length,
            test_length=test_length,
            val_length=val_length,
        )

        num_windows = dataset.windows
        eval_data = dataset.test_data

        print("  Dataset info:")
        print(f"    - Frequency: {dataset.freq}")
        print(f"    - Num series: {len(dataset.hf_dataset)}")
        print(f"    - Test split: {test_length} steps; prediction length {prediction_length}; windows {num_windows}")
        print(f"    - Context used: last {crop} points, zero-padded (masked) to {model_ctx}")

        season_length = get_seasonality(dataset.freq)

        flat_contexts = []
        for entry in eval_data.input:
            target = np.asarray(entry["target"], dtype=np.float32)
            flat_contexts.append(target if target.ndim == 1 else target.squeeze())

        fc_quantiles = []
        total_items = len(flat_contexts)
        for start in range(0, total_items, batch_size):
            batch = [c[-crop:] for c in flat_contexts[start:start + batch_size]]
            x, m = make_batch(batch, model_ctx)
            kw = {"return_loss": False} if "return_loss" in inspect.signature(model.forward).parameters else {}
            with torch.no_grad():
                out = model(past_values=x.to(device), past_observed_mask=m.to(device), **kw)
            q = out.quantile_outputs
            if q is None:
                raise RuntimeError("model returned no quantile_outputs (checkpoint has no multi-quantile head?)")
            q = q.detach().float().cpu().numpy()  # (B, Q, T, C)
            if q.ndim != 4 or q.shape[1] != len(quantile_levels) or q.shape[3] != 1:
                raise RuntimeError(f"unexpected quantile_outputs shape {q.shape}; expected (B, {len(quantile_levels)}, T, 1)")
            fc_quantiles.append(q[:, :, :prediction_length, 0])  # (B, Q, H)

        fc_quantiles = np.concatenate(fc_quantiles, axis=0).astype(np.float32, copy=False)
        print(f"    Forecasts: {fc_quantiles.shape} (items, quantiles, horizon)")

        ds_config = f"{dataset_name}/{term}"
        model_hyperparams = {
            "model_id": model_path,
            "selector": selector,
            "use_lite": use_lite,
            "context_length_used": crop,
            "quantile_levels": quantile_levels,
        }
        metadata = save_window_predictions(
            dataset=dataset,
            fc_quantiles=fc_quantiles,
            ds_config=ds_config,
            output_base_dir=output_dir,
            seasonality=season_length,
            model_hyperparams=model_hyperparams,
            quantile_levels=quantile_levels,
        )
        print(f"  Completed: {metadata['num_series']} series x {metadata['num_windows']} windows")
        print(f"  Output: {metadata.get('output_dir', output_dir)}")

    print(f"\n{'='*60}\nAll experiments completed!\nResults saved to: {output_dir}\n{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Run TTM-R3 experiments")
    parser.add_argument("--dataset", type=str, nargs="+", default=["Global_Influenza/W"], help="Dataset name(s)")
    parser.add_argument("--terms", type=str, nargs="+", default=None, choices=["short", "medium", "long"])
    parser.add_argument("--model-path", type=str, default="ibm-research/ttm-r3", help="HF repo id or local path")
    parser.add_argument("--selector", type=str, default="direct", choices=["direct", "get_model"],
                        help="direct = TinyTimeMixerForPrediction.from_pretrained(model-path); "
                             "get_model = IBM's context/horizon revision selector")
    parser.add_argument("--use-lite", action="store_true", help="(get_model selector) prefer the Lite variants")
    parser.add_argument("--context-length", type=int, default=None, help="crop contexts to the last N points")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--quantiles", type=float, nargs="+", default=DEFAULT_QUANTILE_LEVELS)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to datasets.yaml config file")
    args = parser.parse_args()
    config_path = Path(args.config) if args.config else None

    if len(args.dataset) == 1 and args.dataset[0] == "all_datasets":
        config = load_dataset_config(config_path)
        datasets = list(config.get("datasets", {}).keys())
    else:
        datasets = args.dataset

    for idx, dataset_name in enumerate(datasets, 1):
        print(f"\n{'#'*60}\n# Dataset {idx}/{len(datasets)}: {dataset_name}\n{'#'*60}")
        try:
            run_ttm_r3_experiment(
                dataset_name=dataset_name,
                terms=args.terms,
                model_path=args.model_path,
                selector=args.selector,
                use_lite=args.use_lite,
                context_length=args.context_length,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                config_path=config_path,
                quantile_levels=args.quantiles,
                device=args.device,
            )
        except Exception as e:
            print(f"ERROR: Failed to run experiment for {dataset_name}: {e}")
            traceback.print_exc()
            continue

    print(f"\n{'#'*60}\n# All {len(datasets)} dataset(s) completed!\n{'#'*60}")


if __name__ == "__main__":
    main()
