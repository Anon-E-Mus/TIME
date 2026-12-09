"""Clean + impute RAW hourly air-quality series with ONE rule set for every pollutant and network (no per-feature settings).

Input : CSVs with a timestamp column and one value column (e.g. "Timestamp,PM2.5 (ug/m3)").
Output: the same layout (no NaN left, except where a series has no usable training data), a per-file report, and optionally
        sparse per-file flag files saying which hour was changed and why.

No leakage: every statistic (outlier scale, climatology) uses ONLY data before the cutoff  n - --hold-out-hours, i.e. the
test + validation windows at the end of each series are never used to compute anything (default 336 = 168 test + 168 val).

Steps (per series; every threshold is a command-line option, defaults below):
  1. Remove bad values (they become missing; each kind is counted separately)
       a. non-finite values                                                                       flag 2
       b. negative values (impossible for concentrations)                                         flag 1
       c. extreme outliers: y = log1p(x), |y - median| > --z * max(1.4826*MAD, --scale-floor), median/MAD from the
          training part only. Global on the log scale, so real episodes (a few-fold rise) stay, 1e7 / 1e37 garbage goes.
          A rolling filter is deliberately NOT used: it would delete real sharp episodes.        flag 3
       d. frozen sensor: >= --frozen-hours identical consecutive values                           flag 4
  2. Short gaps (<= --max-gap hours, valid value on both sides, entirely inside the training part): time-linear
     interpolation of log1p(x), then expm1. Stays between its two neighbours, so never negative.  flag 6
  3. All other gaps (longer, leading/trailing, or touching the held-out window): climatology = median of log1p(x) over the
     OBSERVED training values with the same month-of-year and hour-of-day (>= --min-bucket values, else hour-of-day
     median, else series median), then expm1. Median of non-negative values, never negative.      flag 7
Report: per file the counts of each step and share_filled = (interpolated + climatology) / rows; keep=0 when more than
--max-filled of a series was filled (or nothing could be filled), so mostly-filled series can be excluded.
flags: 1 neg, 2 nonfinite, 3 outlier, 4 frozen, 5 missing in source, 6 interpolated, 7 climatology.

    python impute_airquality.py --src DIR --out DIR [--hold-out-hours 336] [--write-flags] [--workers 8]
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

OBSERVED, NEG, NONFINITE, OUTLIER, FROZEN, MISSING, INTERP, CLIMATOLOGY = 0, 1, 2, 3, 4, 5, 6, 7


def _runs(mask: np.ndarray):
    """(start, end_exclusive) of every run of True in a boolean array."""
    if not mask.any():
        return np.empty((0, 2), dtype=int)
    d = np.diff(np.r_[0, mask.view(np.int8), 0])
    return np.column_stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)])


def clean_and_impute(x, ts, z=10.0, scale_floor=0.25, frozen_hours=168, max_gap=3, hold_out=336, min_bucket=10):
    """x: floats on a regular hourly grid, ts: the matching DatetimeIndex. Returns (values, flags, removed).
    removed counts what step 1 took out (counted BEFORE step 2/3, whose fills overwrite the flags)."""
    n = len(x)
    cut = max(n - hold_out, 0)                           # statistics use x[:cut] only
    train = np.arange(n) < cut
    x = x.astype(np.float64).copy()
    flags = np.zeros(n, dtype=np.int8)
    missing = np.isnan(x)
    flags[missing] = MISSING

    bad = ~np.isfinite(x) & ~missing                      # +-inf
    flags[bad] = NONFINITE; x[bad] = np.nan
    bad = (x < 0) & np.isfinite(x)
    flags[bad] = NEG; x[bad] = np.nan

    ok = np.isfinite(x)
    ref = ok & train if (ok & train).sum() >= 10 else ok  # outlier scale from the training part
    if ref.sum() >= 10:
        yref = np.log1p(x[ref]); med = np.median(yref)
        scale = max(1.4826 * np.median(np.abs(yref - med)), scale_floor)
        idx = np.flatnonzero(ok)
        idx = idx[np.abs(np.log1p(x[idx]) - med) > z * scale]
        flags[idx] = OUTLIER; x[idx] = np.nan

    if frozen_hours:                                      # frozen sensor: long runs of one repeated value
        ok = np.isfinite(x)
        same = np.r_[False, (x[1:] == x[:-1]) & ok[1:] & ok[:-1]]
        run_id = np.cumsum(ok & ~same)
        run_id[~ok] = 0
        counts = np.bincount(run_id)
        long_ids = np.flatnonzero(counts >= frozen_hours)
        long_ids = long_ids[long_ids > 0]
        if len(long_ids):
            idx = np.flatnonzero(np.isin(run_id, long_ids))
            flags[idx] = FROZEN; x[idx] = np.nan
    removed = {k: int((flags == c).sum()) for k, c in dict(negative=NEG, nonfinite=NONFINITE, outlier=OUTLIER, frozen=FROZEN).items()}

    observed = np.isfinite(x)                             # values that are the source's own, kept as they are
    if max_gap:                                           # short, fully bracketed gaps inside the training part
        for s, e in _runs(np.isnan(x)):
            if e - s <= max_gap and s > 0 and e < cut:
                a, b = np.log1p(x[s - 1]), np.log1p(x[e])
                x[s:e] = np.maximum(np.expm1(a + (b - a) * (np.arange(1, e - s + 1) / (e - s + 1))), 0.0) + 0.0  # + 0.0: no -0.0
                flags[s:e] = INTERP

    todo = np.isnan(x)                                    # climatology from observed training values only
    if todo.any():
        src = observed & train
        if src.any():
            y = np.log1p(np.where(src, x, 0.0))
            hod = np.asarray(ts.hour); key = (np.asarray(ts.month) - 1) * 24 + hod
            gm = np.median(y[src])
            hd = np.full(24, gm)
            for h in range(24):
                m = src & (hod == h)
                if m.sum() >= min_bucket:
                    hd[h] = np.median(y[m])
            mh = hd[np.tile(np.arange(24), 12)].copy()    # month x hour, falling back to the hour-of-day median
            for k in np.unique(key[todo]):
                m = src & (key == k)
                if m.sum() >= min_bucket:
                    mh[k] = np.median(y[m])
            x[todo] = np.expm1(mh[key[todo]])
            flags[todo] = CLIMATOLOGY
    x = x + 0.0                                           # turns any -0.0 into 0.0
    return x, flags, removed


def _dst(out, rel):
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    return dst


def process_file(args):
    path, src, out, opts = args
    rel = os.path.relpath(path, src)
    try:
        df = pd.read_csv(path)
        tcol, vcol = df.columns[0], df.columns[1]
        ts = pd.to_datetime(df[tcol])
        s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(dtype="float64"), index=ts)
        s = s[~s.index.duplicated(keep="first")].sort_index()
        grid = pd.date_range(s.index[0], s.index[-1], freq="h")
        s = s.reindex(grid)                                # a missing hour becomes NaN
        x, fl, rem = clean_and_impute(s.to_numpy(), grid, opts["z"], opts["scale_floor"], opts["frozen_hours"],
                                      opts["max_gap"], opts["hold_out_hours"], opts["min_bucket"])
        dst = _dst(out, rel)
        pd.DataFrame({tcol: grid, vcol: x}).to_csv(dst, index=False)
        if opts["write_flags"]:
            nz = fl != OBSERVED
            pd.DataFrame({tcol: grid[nz], "flag": fl[nz]}).to_csv(dst[:-4] + ".flags.csv", index=False)
        n = len(x); nan_after = int(np.isnan(x).sum())
        n_int, n_clim = int((fl == INTERP).sum()), int((fl == CLIMATOLOGY).sum())
        share = (n_int + n_clim) / n
        row = dict(file=rel, rows=n, missing_in_source=int(s.isna().sum()), negative=rem["negative"], nonfinite=rem["nonfinite"],
                   outlier=rem["outlier"], frozen=rem["frozen"], interpolated=n_int, climatology=n_clim, nan_after=nan_after,
                   share_filled=round(share, 5), keep=int(share <= opts["max_filled"] and nan_after == 0),
                   min_after=float(np.nanmin(x)) if nan_after < n else np.nan, error="")
    except Exception as e:                                 # never abort a whole run for one bad file
        row = dict(file=rel, error=str(e)[:80])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the CSVs (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None, help="per-file report CSV (default <out>/imputation_report.csv)")
    ap.add_argument("--hold-out-hours", type=int, default=336, help="test + validation hours at the end of each series; never used for statistics")
    ap.add_argument("--z", type=float, default=10.0, help="outlier threshold in robust-sigma units on the log1p scale")
    ap.add_argument("--scale-floor", type=float, default=0.25, help="minimum robust sigma (log units) so flat series are not over-flagged")
    ap.add_argument("--frozen-hours", type=int, default=168, help="identical consecutive values for this long are removed (0 = off)")
    ap.add_argument("--max-gap", type=int, default=3, help="longest gap (hours) that is interpolated")
    ap.add_argument("--min-bucket", type=int, default=10, help="minimum observed values for a month x hour climatology bucket")
    ap.add_argument("--max-filled", type=float, default=0.3, help="series with a larger filled share get keep=0")
    ap.add_argument("--write-flags", action="store_true", help="write a sparse <name>.flags.csv per file")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    opts = dict(z=a.z, scale_floor=a.scale_floor, frozen_hours=a.frozen_hours, max_gap=a.max_gap, hold_out_hours=a.hold_out_hours,
                min_bucket=a.min_bucket, max_filled=a.max_filled, write_flags=a.write_flags)
    files = sorted(f for f in glob.glob(os.path.join(a.src, "**", "*.csv"), recursive=True) if not f.endswith(".flags.csv"))
    print(f"{len(files)} files, options: {opts}", flush=True)
    with Pool(a.workers) as p:
        rows = p.map(process_file, [(f, a.src, a.out, opts) for f in files], chunksize=10)
    rep = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    rpath = a.report or os.path.join(a.out, "imputation_report.csv")
    rep.to_csv(rpath, index=False)
    ok = rep[rep["error"] == ""]
    print(f"report: {rpath}   errors: {len(rep) - len(ok)}")
    for c in ["negative", "nonfinite", "outlier", "frozen", "interpolated", "climatology", "nan_after"]:
        print(f"  {c:13s}: {int(ok[c].sum()):>12,d} values in {int((ok[c] > 0).sum()):>6,d} files")
    print(f"  keep=1: {int(ok['keep'].sum())} of {len(ok)} files;  min value after cleaning: {ok['min_after'].min():.4g}")


if __name__ == "__main__":
    main()
