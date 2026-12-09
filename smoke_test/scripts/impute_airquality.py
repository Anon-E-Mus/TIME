"""Clean + impute hourly air-quality series with ONE rule set for every pollutant and network (no per-feature settings).

Input : CSVs with a timestamp column and one value column (e.g. "Timestamp,PM2.5 (ug/m3)"), as in AirQualityData/<net>/*.csv.
Output: the same layout (timestamp + value column, NaN left empty), a per-file report, and optionally sparse per-file flag files.

Steps (per series; every threshold is a command-line option, defaults below):
  1. Remove bad values (they become NaN, each kind is counted separately):
       a. non-finite values (inf / nan strings)                                       flag 2
       b. negative values (impossible for concentrations)                             flag 1
       c. extreme outliers: on y = log1p(x), |y - median| > --z * max(1.4826*MAD, --scale-floor).
          The scale is global per series on the log scale, so a real pollution episode (a few-fold rise, a couple of
          log units) stays while 1e7 / 1e37 garbage is removed.  A local (rolling) filter is NOT used on purpose: it
          would delete real sharp episodes (firecrackers, dust storms).                  flag 3
       d. frozen sensor: a run of >= --frozen-hours identical consecutive values        flag 4
  2. Fill gaps of at most --max-gap hours (default 3) that have a valid value on both sides by time-linear interpolation
     of log1p(x), then expm1: every filled value lies between its two neighbours, so it is never negative.   flag 6
     Only whole short gaps are filled (pandas' interpolate(limit=...) would fill the first hours of a long gap too).
  3. Everything else stays NaN (longer gaps, leading/trailing gaps; flag 5 = missing in the source). No long-gap filling,
     so nothing is invented that a model could simply learn back, and there are no training-set statistics (no leakage).
Series with more than --max-missing NaN left are marked keep=0 in the report (nothing is deleted).

    python impute_airquality.py --src DIR --out DIR [--report report.csv] [--write-flags] [--workers 8]
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

OBSERVED, NEG, NONFINITE, OUTLIER, FROZEN, MISSING, INTERP = 0, 1, 2, 3, 4, 5, 6


def _runs(mask: np.ndarray):
    """(start, end_exclusive) of every run of True in a boolean array."""
    if not mask.any():
        return np.empty((0, 2), dtype=int)
    d = np.diff(np.r_[0, mask.view(np.int8), 0])
    return np.column_stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)])


def clean_and_impute(x: np.ndarray, z=10.0, scale_floor=0.25, frozen_hours=168, max_gap=3):
    """x: float array on a regular hourly grid. Returns (values, flags, removed) where removed counts what step 1 took out
    (counted BEFORE step 2, because a removed value inside a short gap is then interpolated and its flag is overwritten)."""
    x = x.astype(np.float64).copy()
    flags = np.zeros(len(x), dtype=np.int8)
    missing = np.isnan(x)
    flags[missing] = MISSING

    bad = ~np.isfinite(x) & ~missing                      # +-inf
    flags[bad] = NONFINITE; x[bad] = np.nan
    bad = (x < 0) & np.isfinite(x)
    flags[bad] = NEG; x[bad] = np.nan

    ok = np.isfinite(x)
    if ok.sum() >= 10:                                    # extreme outliers, global robust z on the log scale
        y = np.log1p(x[ok])
        med = np.median(y)
        scale = max(1.4826 * np.median(np.abs(y - med)), scale_floor)
        idx = np.flatnonzero(ok)[np.abs(y - med) > z * scale]
        flags[idx] = OUTLIER; x[idx] = np.nan

    if frozen_hours:                                      # frozen sensor: long runs of one repeated value
        ok = np.isfinite(x)
        same = np.r_[False, (x[1:] == x[:-1]) & ok[1:] & ok[:-1]]
        start_of_run = ok & ~same
        run_id = np.cumsum(start_of_run)
        run_id[~ok] = 0
        counts = np.bincount(run_id)
        long_ids = np.flatnonzero(counts >= frozen_hours)
        long_ids = long_ids[long_ids > 0]
        if len(long_ids):
            idx = np.flatnonzero(np.isin(run_id, long_ids))
            flags[idx] = FROZEN; x[idx] = np.nan

    removed = {k: int((flags == c).sum()) for k, c in dict(negative=NEG, nonfinite=NONFINITE, outlier=OUTLIER, frozen=FROZEN).items()}

    if max_gap:                                           # short, fully bracketed gaps only
        for s, e in _runs(np.isnan(x)):
            if e - s <= max_gap and s > 0 and e < len(x):
                a, b = np.log1p(x[s - 1]), np.log1p(x[e])
                x[s:e] = np.maximum(np.expm1(a + (b - a) * (np.arange(1, e - s + 1) / (e - s + 1))), 0.0) + 0.0  # + 0.0: no -0.0
                flags[s:e] = INTERP
    return x, flags, removed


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
        s = s.reindex(grid)                                # a missing hour becomes NaN (flag 5)
        x, fl, rem = clean_and_impute(s.to_numpy(), opts["z"], opts["scale_floor"], opts["frozen_hours"], opts["max_gap"])
        res = pd.DataFrame({tcol: grid, vcol: x})
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        res.to_csv(dst, index=False)
        if opts["write_flags"]:
            nz = fl != OBSERVED
            pd.DataFrame({tcol: grid[nz], "flag": fl[nz]}).to_csv(dst[:-4] + ".flags.csv", index=False)
        n = len(x); nan_after = int(np.isnan(x).sum())
        row = dict(file=rel, rows=n, missing_in_source=int(s.isna().sum()), negative=rem["negative"],
                   nonfinite=rem["nonfinite"], outlier=rem["outlier"],
                   frozen=rem["frozen"], interpolated=int((fl == INTERP).sum()), nan_after=nan_after,
                   share_interpolated=round((fl == INTERP).sum() / n, 5), share_nan_after=round(nan_after / n, 5),
                   keep=int(nan_after / n <= opts["max_missing"]), min_after=float(np.nanmin(x)) if nan_after < n else np.nan,
                   error="")
    except Exception as e:                                 # never abort a whole run for one bad file
        row = dict(file=rel, error=str(e)[:80])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the CSVs (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None, help="per-file report CSV (default <out>/imputation_report.csv)")
    ap.add_argument("--z", type=float, default=10.0, help="outlier threshold in robust-sigma units on the log1p scale")
    ap.add_argument("--scale-floor", type=float, default=0.25, help="minimum robust sigma (log units) so flat series are not over-flagged")
    ap.add_argument("--frozen-hours", type=int, default=168, help="identical consecutive values for this long are removed (0 = off)")
    ap.add_argument("--max-gap", type=int, default=3, help="longest gap (hours) that is interpolated")
    ap.add_argument("--max-missing", type=float, default=0.3, help="series with a larger NaN share after imputation get keep=0")
    ap.add_argument("--write-flags", action="store_true", help="write a sparse <name>.flags.csv per file (1 neg, 2 nonfinite, 3 outlier, 4 frozen, 5 missing, 6 interpolated)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    opts = dict(z=a.z, scale_floor=a.scale_floor, frozen_hours=a.frozen_hours, max_gap=a.max_gap,
                max_missing=a.max_missing, write_flags=a.write_flags)
    files = sorted(f for f in glob.glob(os.path.join(a.src, "**", "*.csv"), recursive=True) if not f.endswith(".flags.csv"))
    print(f"{len(files)} files, options: {opts}", flush=True)
    jobs = [(f, a.src, a.out, opts) for f in files]
    with Pool(a.workers) as p:
        rows = p.map(process_file, jobs, chunksize=10)
    rep = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    rpath = a.report or os.path.join(a.out, "imputation_report.csv")
    rep.to_csv(rpath, index=False)
    ok = rep[rep["error"] == ""] if "error" in rep else rep
    print(f"report: {rpath}   errors: {len(rep) - len(ok)}")
    for c in ["negative", "nonfinite", "outlier", "frozen", "interpolated", "nan_after"]:
        print(f"  {c:13s}: {int(ok[c].sum()):>12,d} values in {int((ok[c] > 0).sum()):>6,d} files")
    print(f"  keep=1: {int(ok['keep'].sum())} of {len(ok)} files;  min value after cleaning: {ok['min_after'].min():.4g}")


if __name__ == "__main__":
    main()
