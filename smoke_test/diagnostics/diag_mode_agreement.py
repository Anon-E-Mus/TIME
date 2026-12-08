"""Diagnostic: how different are a model's multivariate (mts) forecasts from its univariate (uts) forecasts?

For every key that has both modes, the median forecast (quantile index 4 of 0.1..0.9) of each building is compared between
the two runs: Pearson correlation over all (window, horizon) points, and the mean absolute difference relative to the mean
absolute level of the uts forecast.
  * identical forecasts      -> rel_diff 0, corr 1      (the model treats variates independently, e.g. TS-ICL)
  * different but correlated -> small rel_diff, corr ~1 (variates really interact)
  * corr far from 1          -> the mts output is misaligned or the model is damaged by the joint layout
Usage: python diag_mode_agreement.py --output-root <dir> --keys k1 k2 ...
"""
import argparse
import os

import numpy as np


def medians(path):
    q = np.load(path)["predictions_quantiles"]  # (S, W, Q, V, H)
    s, w, nq, v, h = q.shape
    m = q[:, :, nq // 2]  # (S, W, V, H)
    if v == 1:            # uts layout: building = series
        return np.transpose(m[:, :, 0, :], (0, 1, 2))  # (B, W, H)
    return np.transpose(m[0], (1, 0, 2))               # mts layout: (W, V, H) -> (B, W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--keys", nargs="+", required=True)
    a = ap.parse_args()
    print(f"{'key':15} {'rel_diff':>9} {'corr_min':>9} {'corr_mean':>9}   (median forecasts, mts vs uts, per building)")
    for key in a.keys:
        paths = {}
        for mode in ("uts", "mts"):
            hits = [os.path.join(dp, "predictions.npz") for dp, _, fs in os.walk(os.path.join(a.output_root, key, mode)) if "predictions.npz" in fs]
            if hits:
                paths[mode] = hits[0]
        if len(paths) < 2:
            continue
        u, m = medians(paths["uts"]), medians(paths["mts"])
        if u.shape != m.shape:
            print(f"{key:15} shape mismatch {u.shape} vs {m.shape}")
            continue
        rel = float(np.mean(np.abs(u - m)) / np.mean(np.abs(u)))
        corr = [np.corrcoef(u[b].ravel(), m[b].ravel())[0, 1] for b in range(u.shape[0])]
        print(f"{key:15} {rel:9.4f} {min(corr):9.4f} {np.mean(corr):9.4f}")


if __name__ == "__main__":
    main()
