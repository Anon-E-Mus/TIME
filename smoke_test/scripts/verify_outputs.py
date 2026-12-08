"""Check the outputs of every (model, mode) run and compare univariate (uts) with multivariate (mts).

For each output/<profile>/<key>/<mode>/**/predictions.npz it checks
  * files          : predictions.npz + metrics.npz + config.json exist
  * shape          : predictions_quantiles is (series, windows, 9 quantiles, variates, horizon) with
                     series*variates == --buildings and windows == --windows (skip with --buildings 0)
  * finite         : no NaN / inf anywhere in the predictions
  * quantile order : quantiles non-decreasing along the quantile axis (share of crossings; > 5 % fails)
  * degenerate     : the median forecast is not constant everywhere
  * metrics        : mean MASE / CRPS (and the share of NaN cells, which come from windows whose actuals are NaN / all zero)
A (model, mode) with no output is NO_OUTPUT.  Writes <output-root>/summary.csv and <output-root>/uts_vs_mts.csv.

uts_vs_mts: for models that have both modes, the per-building MASE (mean over windows, NaN-safe) of the two modes is
compared building by building (same building order in both datasets).

Usage: python verify_outputs.py --output-root <dir> --cells key:mode key:mode ... [--buildings 10 --windows 7 --horizon 24]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

N_Q = 9


def find(root, key, mode):
    pats = sorted(glob.glob(os.path.join(root, key, mode, "**", "predictions.npz"), recursive=True))
    return os.path.dirname(pats[0]) if pats else None


def check(root, key, mode, a):
    row = {"key": key, "mode": mode, "status": "NO_OUTPUT", "detail": ""}
    d = find(root, key, mode)
    if d is None:
        return row
    problems = []
    for f in ("metrics.npz", "config.json"):
        if not os.path.exists(os.path.join(d, f)):
            problems.append(f"missing {f}")
    pq = np.load(os.path.join(d, "predictions.npz"))["predictions_quantiles"]
    row["shape"] = "x".join(map(str, pq.shape))
    if pq.ndim != 5:
        problems.append(f"expected 5-D (S,W,Q,V,H), got {pq.shape}")
    else:
        s, w, q, v, h = pq.shape
        if a.buildings and s * v != a.buildings:
            problems.append(f"series*variates={s*v}, expected {a.buildings}")
        if a.windows and w != a.windows:
            problems.append(f"windows={w}, expected {a.windows}")
        if q != N_Q:
            problems.append(f"quantiles={q}, expected {N_Q}")
        if a.horizon and h != a.horizon:
            problems.append(f"horizon={h}, expected {a.horizon}")
        nonfinite = int((~np.isfinite(pq)).sum())
        row["nonfinite_preds"] = nonfinite
        if nonfinite:
            problems.append(f"{nonfinite} NaN/inf predictions")
        else:
            cross = float((np.diff(pq, axis=2) < -1e-6).mean())
            row["quantile_crossing_share"] = round(cross, 4)
            if cross > 0.05:
                problems.append(f"quantile crossing share {cross:.2%}")
            if float(np.ptp(pq[:, :, q // 2], axis=-1).max()) == 0.0:
                problems.append("median forecast is constant everywhere")
    mp = os.path.join(d, "metrics.npz")
    if os.path.exists(mp):
        m = np.load(mp)
        for name in ("MASE", "CRPS"):
            if name in m.files:
                arr = m[name]
                row[f"{name}_mean"] = round(float(np.nanmean(arr)), 4) if np.isfinite(arr).any() else float("nan")
                row[f"{name}_nan_share"] = round(float(np.isnan(arr).mean()), 3)
    cp = os.path.join(d, "config.json")
    if os.path.exists(cp):
        with open(cp, encoding="utf-8") as fh:
            cfg = json.load(fh)
        row["model_id"] = cfg.get("model_id") or cfg.get("checkpoint") or cfg.get("model", "")
    row["status"] = "PASS" if not problems else "FAIL"
    row["detail"] = "; ".join(problems)
    row["_dir"] = d
    return row


def building_mase(d):
    m = np.load(os.path.join(d, "metrics.npz"))["MASE"]  # (S, W, V)
    s, w, v = m.shape
    if v == 1:        # uts layout: one series per building
        return np.nanmean(m[:, :, 0], axis=1)
    if s == 1:        # mts layout: one series, one variate per building
        return np.nanmean(m[0], axis=0)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--cells", nargs="+", required=True, help="key:mode pairs")
    ap.add_argument("--buildings", type=int, default=10, help="expected series*variates (0 = do not check)")
    ap.add_argument("--windows", type=int, default=7, help="expected windows (0 = do not check)")
    ap.add_argument("--horizon", type=int, default=24)
    a = ap.parse_args()

    rows = [check(a.output_root, *c.split(":"), a) for c in a.cells]
    cols = ["key", "mode", "status", "shape", "nonfinite_preds", "quantile_crossing_share",
            "MASE_mean", "MASE_nan_share", "CRPS_mean", "CRPS_nan_share", "model_id", "detail"]
    out_csv = os.path.join(a.output_root, "summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    print(f"{'key':15} {'mode':4} {'status':10} {'shape':18} {'MASE':>8} {'CRPS':>8}  detail")
    for r in rows:
        print(f"{r['key']:15} {r['mode']:4} {r['status']:10} {str(r.get('shape','-')):18} "
              f"{str(r.get('MASE_mean','-')):>8} {str(r.get('CRPS_mean','-')):>8}  {r['detail']}")
    print(f"\n{sum(r['status']=='PASS' for r in rows)}/{len(rows)} PASS   (written: {out_csv})")

    # --- uts vs mts, building by building ---
    by = {(r["key"], r["mode"]): r for r in rows if r["status"] == "PASS"}
    cmp_rows = []
    for key in sorted({k for k, _ in by}):
        if (key, "uts") in by and (key, "mts") in by:
            u, m = building_mase(by[(key, "uts")]["_dir"]), building_mase(by[(key, "mts")]["_dir"])
            if u is None or m is None or len(u) != len(m):
                continue
            ok = np.isfinite(u) & np.isfinite(m)
            d = (u - m)[ok]  # > 0 : multivariate better
            cmp_rows.append({
                "key": key, "buildings": int(ok.sum()),
                "MASE_uts": round(float(np.nanmean(u[ok])), 4), "MASE_mts": round(float(np.nanmean(m[ok])), 4),
                "mean_diff_uts_minus_mts": round(float(d.mean()), 4),
                "mts_better_on": f"{int((d > 0).sum())}/{int(ok.sum())}",
            })
    if cmp_rows:
        p = os.path.join(a.output_root, "uts_vs_mts.csv")
        with open(p, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(cmp_rows[0].keys()))
            wr.writeheader()
            wr.writerows(cmp_rows)
        print("\nunivariate vs multivariate (MASE, lower is better; diff > 0 means multivariate is better):")
        for r in cmp_rows:
            print(f"  {r['key']:15} uts {r['MASE_uts']:7}  mts {r['MASE_mts']:7}  diff {r['mean_diff_uts_minus_mts']:+8}  mts better on {r['mts_better_on']} buildings")
        print(f"(written: {p})")


if __name__ == "__main__":
    main()
