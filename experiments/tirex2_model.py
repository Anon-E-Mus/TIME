"""
TiRex-2 (NX-AI) experiments for time series forecasting.

Requires:
    pip install tirex-2    # import name: tirex2

TiRex-2 is natively multivariate (https://github.com/NX-AI/tirex-2): a multivariate dataset is forecast jointly,
all variates of a series in one `TimeseriesType`; a univariate dataset is forecast one series at a time.
Past / future covariates are not used here.

    ts = TimeseriesType(target=<tensor (n_targets, context)>, past_covariates=None, future_covariates=None)
    forecast = model.forecast([ts], prediction_length=P, output_type="numpy")[0]   # (n_targets, 9 quantiles, P)

Notes from the TiRex-2 README: `device="cuda"` builds a fused sLSTM kernel with nvcc on the first forecast (needs a
CUDA toolkit matching the torch build and a GPU with compute capability >= 8.0); the package is only tested on
Linux / macOS, and on Windows even the CPU path may need the MSVC compiler (`cl`) on PATH.

Usage:
    python experiments/tirex2_model.py
    python experiments/tirex2_model.py --dataset "SG_PM25/H" --terms short medium long
    python experiments/tirex2_model.py --dataset all_datasets  # Run all datasets from config
    python experiments/tirex2_model.py --device cpu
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

from tirex2 import TimeseriesType, load_model

from timebench.evaluation.saver import save_window_predictions
from timebench.evaluation.data import (
    Dataset,
    get_dataset_settings,
    load_dataset_config,
)
from timebench.evaluation.utils import get_available_terms

load_dotenv()

DEFAULT_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def run_tirex2_experiment(
    dataset_name: str,
    terms: list[str] | None = None,
    model_id: str = "NX-AI/TiRex-2",
    output_dir: str | None = None,
    batch_size: int = 64,
    context_length: int | None = None,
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
    if len(quantile_levels) != 9:
        raise ValueError("TiRex-2 returns 9 quantiles; pass the 9 default levels (0.1 ... 0.9)")

    if output_dir is None:
        output_dir = "./output/results/TiRex-2"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_id} on {device}")
    print(f"Terms: {terms}")
    print(f"{'='*60}")

    print(f"  Loading TiRex-2 model ({model_id})...")
    model = load_model(model_id, device=device)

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

        # TiRex-2 is natively multivariate: a multivariate dataset (one series with several variates) is forecast
        # jointly, a univariate dataset (several series with one variate each) one series at a time.
        dataset = Dataset(
            name=dataset_name,
            term=term,
            to_univariate=False,
            prediction_length=prediction_length,
            test_length=test_length,
            val_length=val_length,
        )
        num_variates = dataset.target_dim
        print(f"    - Target dim: {num_variates} ({'joint multivariate' if num_variates > 1 else 'univariate'})")

        num_windows = dataset.windows
        eval_data = dataset.test_data

        print("  Dataset info:")
        print(f"    - Frequency: {dataset.freq}")
        print(f"    - Num series: {len(dataset.hf_dataset)}")
        print(f"    - Test split: {test_length} steps; prediction length {prediction_length}; windows {num_windows}")

        season_length = get_seasonality(dataset.freq)

        contexts = []
        for entry in eval_data.input:
            target = np.atleast_2d(np.asarray(entry["target"], dtype=np.float32))  # (n_targets, context)
            if context_length:
                target = target[:, -context_length:]
            contexts.append(target)

        fc_quantiles = []
        total_items = len(contexts)
        for start in range(0, total_items, batch_size):
            batch = contexts[start:start + batch_size]
            ts_batch = [
                TimeseriesType(
                    target=torch.from_numpy(np.ascontiguousarray(c)).float(),  # (n_targets, context)
                    past_covariates=None,
                    future_covariates=None,
                )
                for c in batch
            ]
            with torch.no_grad():
                outs = model.forecast(ts_batch, prediction_length=prediction_length, output_type="numpy")
            per_item = []
            for o in outs:
                if isinstance(o, (tuple, list)):  # (quantiles, mean) style
                    o = o[0]
                per_item.append(np.asarray(o))  # (n_targets, 9, H)
            fc_quantiles.append(np.stack(per_item, axis=0))  # (B, n_targets, 9, H)

        fc = np.concatenate(fc_quantiles, axis=0).astype(np.float32, copy=False)
        # TIME's saver expects (items, quantiles, variates, horizon)
        fc_quantiles = fc.transpose(0, 2, 1, 3)
        print(f"    Forecasts: {fc_quantiles.shape} (items, quantiles, variates, horizon)")

        ds_config = f"{dataset_name}/{term}"
        model_hyperparams = {
            "model_id": model_id,
            "device": device,
            "context_length_used": context_length,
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
    parser = argparse.ArgumentParser(description="Run TiRex-2 experiments")
    parser.add_argument("--dataset", type=str, nargs="+", default=["Global_Influenza/W"], help="Dataset name(s)")
    parser.add_argument("--terms", type=str, nargs="+", default=None, choices=["short", "medium", "long"])
    parser.add_argument("--model-id", type=str, default="NX-AI/TiRex-2")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=None, help="crop contexts to the last N points")
    parser.add_argument("--quantiles", type=float, nargs="+", default=DEFAULT_QUANTILE_LEVELS)
    parser.add_argument("--device", type=str, default=None, help="cuda | cpu (default: cuda if available)")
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
            run_tirex2_experiment(
                dataset_name=dataset_name,
                terms=args.terms,
                model_id=args.model_id,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                context_length=args.context_length,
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
