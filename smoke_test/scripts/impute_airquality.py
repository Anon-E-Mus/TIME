"""Impute RAW hourly air-quality series with ONE method for every dataset: SoftImpute (low-rank matrix completion) across the stations of a group.

Run (only numpy, pandas and scikit-learn are needed):
  uv run --python 3.11 --with numpy --with pandas --with scikit-learn python impute_airquality.py --src <raw root> --out <out dir> [options]

Input layout (as in aqa-raw): <root>/<NETWORK>/processed/*.csv   and   <root>/<EEA|OpenAQ>/<COUNTRY>/processed/*.csv ; every CSV is one station and one
pollutant, named <station>_<POLLUTANT>.csv (first column = timestamp, second = value). A GROUP = one processed/ folder x one pollutant, and every group is
imputed on its own. Sub-hourly / irregular files (OpenAQ) are averaged to hourly values first.

What is done, in order (every threshold is an option):
  1. CLEAN each series (a bad value becomes missing and is counted): negative (flag 1) | non-finite (2) | sentinel code such as -9999 / 9999 / 9999999 (3) |
     above the hard cap 5000 (4) | log-scale outlier (5): |log1p(x) - median| > z * max(1.4826*MAD, 0.25), statistics from the training part only |
     frozen sensor (6): >= 168 identical consecutive values.
  2. MATRIX: hours x stations of the group, log1p of every value, standardised per station (statistics from visible training values only).
  3. HOLD-OUT: the last --hold-out-hours hours (default 336 = test + validation) up to EVERY series' last valid reading are removed from the fit and are
     never imputed.
  4. SOFTIMPUTE: missing cells start at 0, then repeat: SVD of the filled matrix -> shrink every singular value by lambda (= largest / --lam-div) -> rebuild
     the low-rank matrix -> put the rebuilt values into the missing cells only; stop when the change is < 0.1%. Output = expm1(mean + sd * value), then clamped
     at 0, so every filled value is >= 0. Observed values are never changed.
  5. WHICH GAPS ARE FILLED: only INTERNAL gaps (between a station's first and last valid reading), only before its hold-out window, and only if the gap is
     <= --max-gap-hours (default 720 = 30 days; 0 = no limit). Leading / trailing missing hours (station not yet running / already closed) stay empty.
  6. CHECKS (a station that fails is NOT imputed and gets keep=0): the group has >= --min-stations usable stations (30) | the station has >= --min-valid-share
     valid hours inside its own span (0.3), more than 9 distinct values, is not constant, and has a span of at least hold-out + 1 week | its mean correlation with
     its 3 best-correlated stations is >= --min-corr (0.5).  --validate (default on) also hides real gaps in up to 40 stations, refits, and reports the
     matrix's own relative error per gap length (report only unless --max-val-error is set).
Outputs: <out>/<same relative paths>.csv (timestamp + value, empty = missing) | <out>/imputation_report.csv (per file) | <out>/matrix_report.csv (per group)
         | with --write-flags a sparse <name>.flags.csv per file.
Flags: 1 neg, 2 nonfinite, 3 sentinel, 4 over cap, 5 outlier, 6 frozen, 7 missing in source, 8 FILLED, 9 gap longer than the cap (left empty),
       10 gap inside the hold-out window (left empty), 11 internal gap of a station that was not imputed (failed a check).
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd

E0 = pd.Timestamp("1970-01-01")
OBS, NEG, NONFINITE, SENTINEL, OVERCAP, OUTLIER, FROZEN, MISSING, FILLED, LONGGAP, HOLDOUT, NOFILL = range(12)
SENTINELS = (-9999.0, -999.0, 9999.0, 99999.0, 999999.0, 9999999.0, 99999999.0)
VAL_LENGTHS = (6, 24, 72, 168)
CLEAN_CODES = dict(negative=NEG, nonfinite=NONFINITE, sentinel=SENTINEL, over_cap=OVERCAP, outlier=OUTLIER, frozen=FROZEN)


# ------------------------------------------------------------------------------------------------ reading / cleaning
def read_hourly(path):
    """-> (first hour since 1970-01-01, values on the hourly grid first..last, (time column, value column) names)."""
    df = pd.read_csv(path, usecols=[0, 1])
    tcol, vcol = df.columns[0], df.columns[1]
    ts = pd.to_datetime(df[tcol])
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(dtype="float64"), index=ts.dt.floor("h"))
    s = s.groupby(level=0).mean()                                    # duplicates / sub-hourly readings -> hourly mean
    hrs = ((s.index - E0) // pd.Timedelta("1h")).to_numpy().astype("int64")
    h0, h1 = int(hrs[0]), int(hrs[-1])
    out = np.full(h1 - h0 + 1, np.nan)
    out[hrs - h0] = s.to_numpy()
    return h0, out, (tcol, vcol)


def clean_series(vals, hold_out, z=10.0, scale_floor=0.25, cap=5000.0, frozen_hours=168):
    """-> (cleaned values, flags). flags: 0 observed, 7 missing in the source, 1..6 = the kind of bad value that was removed."""
    x = vals.astype(np.float64).copy()
    flags = np.zeros(len(x), dtype=np.int8)
    flags[np.isnan(x)] = MISSING
    bad = np.isinf(x); flags[bad] = NONFINITE; x[bad] = np.nan
    bad = x < 0; flags[bad] = NEG; x[bad] = np.nan
    bad = np.isin(x, SENTINELS); flags[bad] = SENTINEL; x[bad] = np.nan
    bad = x > cap; flags[bad] = OVERCAP; x[bad] = np.nan
    ok = np.isfinite(x)
    if ok.sum() >= 50:                                                # log-scale outliers, statistics from the training part
        idx = np.flatnonzero(ok); cut = idx[-1] - hold_out
        ref = idx[idx <= cut] if (idx <= cut).sum() >= 50 else idx
        y = np.log1p(x[ref]); med = np.median(y); scale = max(1.4826 * np.median(np.abs(y - med)), scale_floor)
        bad = idx[np.abs(np.log1p(x[idx]) - med) > z * scale]
        flags[bad] = OUTLIER; x[bad] = np.nan
    if frozen_hours:
        ok = np.isfinite(x)
        same = np.r_[False, (x[1:] == x[:-1]) & ok[1:] & ok[:-1]]
        run_id = np.cumsum(ok & ~same); run_id[~ok] = 0
        counts = np.bincount(run_id); long_ids = np.flatnonzero(counts >= frozen_hours); long_ids = long_ids[long_ids > 0]
        if len(long_ids):
            bad = np.isin(run_id, long_ids); flags[bad] = FROZEN; x[bad] = np.nan
    return x, flags


def internal_gaps(x):
    """NaN runs between the first and last valid value: (starts, ends_exclusive)"""
    idx = np.flatnonzero(np.isfinite(x))
    if len(idx) < 2: return np.empty(0, int), np.empty(0, int)
    a, b = idx[0], idx[-1]
    d = np.diff(np.r_[0, (~np.isfinite(x[a:b + 1])).view(np.int8), 0])
    return np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a


# ------------------------------------------------------------------------------------------------ SoftImpute
def soft_impute(Z, rank=25, lam_div=50.0, iters=60, tol=1e-3):
    """Z: standardised float32 matrix, NaN = missing. Returns (low-rank reconstruction, iterations used)."""
    obs = np.isfinite(Z)
    cur = np.where(obs, Z, np.float32(0))
    lam = None; prev = None; n = 0
    for n in range(1, iters + 1):
        U, s, Vt = randomized_svd(cur, n_components=min(rank, min(Z.shape) - 1), n_iter=2, random_state=0)
        if lam is None: lam = s[0] / lam_div
        low = ((U * np.maximum(s - lam, 0)) @ Vt).astype(np.float32)
        if prev is not None and np.linalg.norm(low - prev) / (np.linalg.norm(prev) + 1e-9) < tol: break
        prev = low
        cur = np.where(obs, Z, low)
    return low, n


def top3_corr(Z, min_pairs=300, chunk=250):
    """mean correlation of every station with its 3 best-correlated other stations (over the hours both report)"""
    T, S = Z.shape
    M = np.isfinite(Z).astype(np.float32); Z0 = np.nan_to_num(Z)
    out = np.full(S, np.nan)
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        cov = Z0[:, a:b].T @ Z0; npair = M[:, a:b].T @ M
        c = np.where(npair >= min_pairs, cov / np.maximum(npair, 1), -1.0)
        for i in range(b - a): c[i, a + i] = -1.0
        out[a:b] = np.sort(c, axis=1)[:, -3:].mean(axis=1)
    return out


def standardise(X, hold_start):
    """log1p + per-station standardisation from visible training values (every series' hold-out hours masked). Returns (mean, sd, Z)."""
    L = np.log1p(X)                                                   # new array, X is not touched
    for j, hs in enumerate(hold_start):
        if hs is not None: L[hs:, j] = np.nan
    m = np.nanmean(L, axis=0); sd = np.nanstd(L, axis=0) + 1e-6
    L -= m; L /= sd
    return m, sd, L


def validate(Z, m, sd, X, hold_start, eligible, opts, seed=0):
    """hide real gaps in up to 40 eligible stations, refit, and return ({gap length: [errors %]}, {station index: mean error %})"""
    rng = np.random.default_rng(seed); T = Z.shape[0]; Zv = Z.copy(); hidden = []
    for j in rng.permutation(np.flatnonzero(eligible))[:40]:
        hs = hold_start[j] if hold_start[j] is not None else T
        ok = np.isfinite(Z[:, j]); taken = []
        for g in VAL_LENGTHS:
            for _ in range(40):
                if hs - g - 60 <= 60: break
                s = int(rng.integers(30, hs - g - 30))
                if ok[s - 24:s + g + 24].all() and all(s + g + 24 < a or s - 24 > b for a, b in taken):
                    Zv[s:s + g, j] = np.nan; hidden.append((j, s, s + g, g)); taken.append((s, s + g)); break
    low, _ = soft_impute(Zv, opts["rank"], opts["lam_div"], opts["iters"])
    by_len = {g: [] for g in VAL_LENGTHS}; by_st = {}
    for j, s, e, g in hidden:
        pred = np.maximum(np.expm1(m[j] + sd[j] * low[s:e, j].astype(np.float64)), 0.0)
        err = float(np.abs(pred - X[s:e, j]).mean() / max(float(np.nanmean(X[:, j])), 1e-9) * 100)
        by_len[g].append(err); by_st.setdefault(j, []).append(err)
    return by_len, {j: float(np.mean(v)) for j, v in by_st.items()}


# ------------------------------------------------------------------------------------------------ one group
def process_group(args):
    gname, poll, files, src, out, opts = args
    t0 = time.time(); H = opts["hold_out_hours"]; rows = []; mrow = dict(group=gname, pollutant=poll, files=len(files), status="")
    try:
        st = []
        for f in files:
            rel = os.path.relpath(f, src)
            try:
                h0, v, names = read_hourly(f)
            except Exception as e:
                rows.append(dict(file=rel, group=gname, error=str(e)[:80])); continue
            x, fl = clean_series(v, H, opts["z"], opts["scale_floor"], opts["cap"], opts["frozen_hours"])
            idx = np.flatnonzero(np.isfinite(x))
            st.append(dict(rel=rel, h0=h0, x=x, flags=fl, names=names, first=int(idx[0]) if len(idx) else None, last=int(idx[-1]) if len(idx) else None, nvalid=len(idx),
                           cnt={k: int((fl == c).sum()) for k, c in CLEAN_CODES.items()}, src_missing=int(np.isnan(v).sum()), fill=False, why=""))
        for s in st:                                                  # which stations may enter the matrix
            if s["nvalid"] < 2: s["in"] = False; s["why"] = "no valid data"; continue
            span = s["last"] - s["first"] + 1; xs = s["x"][s["first"]:s["last"] + 1]; xv = xs[np.isfinite(xs)]
            s["in"] = bool(s["nvalid"] / span >= opts["min_valid_share"] and len(np.unique(xv)) > 9 and np.std(xv) > 0 and span >= H + 168)
            s["why"] = "" if s["in"] else "too little, short or constant data"
        inm = [s for s in st if s["in"]]
        mrow.update(stations_total=len(st), stations_in_matrix=len(inm))
        if len(inm) < opts["min_stations"]:
            mrow["status"] = f'not imputed: only {len(inm)} usable stations (< {opts["min_stations"]})'
            for s in st: s["why"] = s["why"] or "group too small"
        else:
            T0 = min(s["h0"] for s in inm); T1 = max(s["h0"] + len(s["x"]) for s in inm)
            X = np.full((T1 - T0, len(inm)), np.nan, dtype=np.float32); hold_start = []
            for j, s in enumerate(inm):
                o = s["h0"] - T0; X[o:o + len(s["x"]), j] = s["x"]; s["col"] = j; s["offset"] = o
                hold_start.append(o + s["last"] - H + 1)             # every series' last H hours up to its last valid reading
            m, sd, Z = standardise(X, hold_start)
            corr = top3_corr(Z)
            low, iters = soft_impute(Z, opts["rank"], opts["lam_div"], opts["iters"])
            mrow.update(hours=T1 - T0, cells=int(X.size), iterations=iters, status="imputed")
            for s in inm:
                s["corr"] = float(corr[s["col"]]); s["fill"] = s["corr"] >= opts["min_corr"]
                if not s["fill"]: s["why"] = f'low correlation with other stations ({s["corr"]:.2f} < {opts["min_corr"]})'
            elig = np.array([s["fill"] for s in inm])
            if opts["validate"] and elig.sum() >= 3:
                by_len, by_st = validate(Z, m, sd, X, hold_start, elig, opts)
                allv = np.array([e for v in by_len.values() for e in v])
                if len(allv):
                    mrow.update(val_gaps=len(allv), val_err_mean=float(allv.mean()), val_err_median=float(np.median(allv)),
                                **{f"val_err_{g}h": (float(np.mean(v)) if v else np.nan) for g, v in by_len.items()})
                    for j, e in by_st.items(): inm[j]["val_err"] = e
                    if opts["max_val_error"] and mrow["val_err_mean"] > opts["max_val_error"]:
                        mrow["status"] = f'not imputed: self-validation error {mrow["val_err_mean"]:.0f}% > {opts["max_val_error"]}%'
                        for s in st: s["fill"] = False; s["why"] = s["why"] or mrow["status"]
            for s in inm:                                              # fill the internal gaps of the stations that passed
                if not s["fill"]: continue
                j, o, x, fl = s["col"], s["offset"], s["x"], s["flags"]
                pred = np.maximum(np.expm1(m[j] + sd[j] * low[o:o + len(x), j].astype(np.float64)), 0.0)    # clamp: every filled value is >= 0
                hs_local = s["last"] - H + 1
                for g0, g1 in zip(*internal_gaps(x)):
                    if opts["max_gap_hours"] and (g1 - g0) > opts["max_gap_hours"]: fl[g0:g1] = LONGGAP; continue
                    e1 = min(g1, hs_local)
                    if e1 > g0: x[g0:e1] = pred[g0:e1]; fl[g0:e1] = FILLED
                    if g1 > e1: fl[max(e1, g0):g1] = HOLDOUT
            del X, Z, low
        for s in st:                                                   # write every file (unfilled ones are written cleaned)
            x, fl = s["x"], s["flags"]
            if not s["fill"]:
                for g0, g1 in zip(*internal_gaps(x)): fl[g0:g1] = NOFILL
            tcol, vcol = s["names"]; grid = E0 + pd.to_timedelta(np.arange(s["h0"], s["h0"] + len(x)), unit="h")
            dst = os.path.join(out, s["rel"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
            pd.DataFrame({tcol: grid, vcol: x}).to_csv(dst, index=False)
            if opts["write_flags"]:
                nz = fl != OBS; pd.DataFrame({tcol: grid[nz], "flag": fl[nz]}).to_csv(dst[:-4] + ".flags.csv", index=False)
            n = len(x); filled = int((fl == FILLED).sum()); lg = int((fl == LONGGAP).sum()); share = filled / max(n, 1)
            rows.append(dict(file=s["rel"], group=gname, rows=n, source_missing=s["src_missing"], **s["cnt"], filled=filled, left_long_gap=lg, left_holdout=int((fl == HOLDOUT).sum()),
                             left_not_imputed=int((fl == NOFILL).sum()), share_filled=round(share, 5), top3_corr=round(s.get("corr", np.nan), 3), imputed=int(s["fill"]), reason=s["why"],
                             val_err=round(s["val_err"], 1) if "val_err" in s else np.nan, keep=int(s["fill"] and share <= opts["max_filled"] and lg == 0),
                             min_value=float(np.nanmin(x)) if np.isfinite(x).any() else np.nan, error=""))
    except Exception as e:
        mrow["status"] = "error: " + str(e)[:100]
    mrow["seconds"] = round(time.time() - t0, 1)
    return rows, mrow


# ------------------------------------------------------------------------------------------------ driver
def find_groups(src):
    pdirs = glob.glob(os.path.join(src, "*", "processed")) + glob.glob(os.path.join(src, "*", "*", "processed"))
    if os.path.basename(os.path.normpath(src)) == "processed": pdirs.append(src)
    groups = []
    for pdir in sorted(set(pdirs)):
        gname = os.path.relpath(os.path.dirname(os.path.normpath(pdir)), src) if os.path.normpath(pdir) != os.path.normpath(src) else os.path.basename(os.path.dirname(os.path.abspath(src)))
        by_poll = {}
        for f in glob.glob(os.path.join(pdir, "*.csv")):
            b = os.path.basename(f)
            if b.endswith(".flags.csv") or "stations" in b or "_" not in b: continue
            by_poll.setdefault(b[:-4].rsplit("_", 1)[1], []).append(f)
        for poll, fs in sorted(by_poll.items()): groups.append((gname, poll, sorted(fs)))
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="substring filter on 'group/pollutant', e.g. AURN/NO2")
    ap.add_argument("--hold-out-hours", type=int, default=336); ap.add_argument("--max-gap-hours", type=int, default=720)
    ap.add_argument("--min-stations", type=int, default=30); ap.add_argument("--min-valid-share", type=float, default=0.3); ap.add_argument("--min-corr", type=float, default=0.5)
    ap.add_argument("--rank", type=int, default=25); ap.add_argument("--lam-div", type=float, default=50.0); ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--z", type=float, default=10.0); ap.add_argument("--scale-floor", type=float, default=0.25); ap.add_argument("--cap", type=float, default=5000.0)
    ap.add_argument("--frozen-hours", type=int, default=168); ap.add_argument("--max-filled", type=float, default=0.3)
    ap.add_argument("--validate", action=argparse.BooleanOptionalAction, default=True); ap.add_argument("--max-val-error", type=float, default=0.0, help="0 = report only")
    ap.add_argument("--write-flags", action="store_true"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    opts = dict(hold_out_hours=a.hold_out_hours, max_gap_hours=a.max_gap_hours, min_stations=a.min_stations, min_valid_share=a.min_valid_share, min_corr=a.min_corr, rank=a.rank,
                lam_div=a.lam_div, iters=a.iters, z=a.z, scale_floor=a.scale_floor, cap=a.cap, frozen_hours=a.frozen_hours, max_filled=a.max_filled, validate=a.validate,
                max_val_error=a.max_val_error, write_flags=a.write_flags)
    groups = [g for g in find_groups(a.src) if a.only in f"{g[0]}/{g[1]}"]
    groups.sort(key=lambda g: -len(g[2]))
    print(f"{len(groups)} groups, {sum(len(g[2]) for g in groups)} files; options: {opts}", flush=True)
    with Pool(a.workers) as p: res = p.map(process_group, [(g[0], g[1], g[2], a.src, a.out, opts) for g in groups], chunksize=1)
    rep = pd.DataFrame([r for rr, _ in res for r in rr]); mr = pd.DataFrame([m for _, m in res])
    os.makedirs(a.out, exist_ok=True)
    rep.to_csv(os.path.join(a.out, "imputation_report.csv"), index=False); mr.to_csv(os.path.join(a.out, "matrix_report.csv"), index=False)
    print(f"groups imputed: {int((mr.status == 'imputed').sum())} of {len(mr)};  files: {len(rep)}, imputed {int(rep.imputed.sum())}, keep=1 {int(rep.keep.sum())}")
    for c in list(CLEAN_CODES) + ["filled", "left_long_gap", "left_holdout", "left_not_imputed"]:
        print(f"  {c:17s}: {int(rep[c].sum()):>12,d} values in {int((rep[c] > 0).sum()):>6,d} files")
    print(f"  lowest value in any output: {rep.min_value.min():.4g}")
    if "val_err_mean" in mr: print(f"  matrix self-validation error (mean over matrices): {mr.val_err_mean.mean():.1f}%")


if __name__ == "__main__":
    main()
