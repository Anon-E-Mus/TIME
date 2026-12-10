"""End-to-end checks of impute_airquality.py on a synthetic network:
  uv run --python 3.11 --with numpy --with pandas --with scikit-learn python test_impute_airquality.py"""
import os
import tempfile

import numpy as np
import pandas as pd

import impute_airquality as ia

rng = np.random.default_rng(0)
T = 1500; H = 336
idx = pd.date_range("2024-01-01", periods=T, freq="h")
tt = np.arange(T)
lat = np.column_stack([np.sin(2 * np.pi * tt / 24), np.cos(2 * np.pi * tt / 24), np.cumsum(rng.normal(0, 0.05, T))])     # shared daily patterns + a slow drift
lat[:, 2] -= lat[:, 2].mean()


def make_station(k, independent=False):
    load = rng.normal(0, 0.6, 3); base = 3.0 + rng.normal(0, 0.3)
    z = base + (rng.normal(0, 0.8, T) if independent else lat @ load) + rng.normal(0, 0.1, T)
    return np.exp(z)                                              # positive, typical level ~20


def write(root, net, k, vals, poll="PM2.5"):
    d = os.path.join(root, net, "processed"); os.makedirs(d, exist_ok=True)
    pd.DataFrame({"Timestamp": idx, f"{poll} (ug/m3)": vals}).to_csv(os.path.join(d, f"site_{k}_{poll}.csv"), index=False)


with tempfile.TemporaryDirectory() as tmp:
    src = os.path.join(tmp, "raw"); out = os.path.join(tmp, "out")
    truth = {}
    for k in range(40):
        v = make_station(k, independent=(k == 1)); truth[k] = v.copy(); x = v.copy()
        if k == 0:                                                 # bad values + frozen sensor
            x[100:104] = -3.0; x[200] = -9999.0; x[300] = 9999.0; x[400] = 1e9; x[500] = 4900.0; x[600:900] = 7.0
        if k == 2:
            x[:50] = np.nan; x[-30:] = np.nan                      # leading / trailing: station not running yet / closed (must stay empty)
        if k in (2, 3):
            x[700:705] = np.nan; x[800:900] = np.nan               # a short and a medium internal gap (must be filled)
        if k in (2, 3, 4):
            x[T - 100:T - 80] = np.nan                             # a gap inside the hold-out window (last 336 h): must stay empty
        if k == 4:
            x[100:900] = np.nan                                    # a gap of 800 h, longer than the 720 h cap: must stay empty
        write(src, "NETA", k, x)
    for k in range(5): write(src, "SMALL", k, make_station(k))     # a group with too few stations
    opts = dict(hold_out_hours=H, max_gap_hours=720, min_stations=30, min_valid_share=0.3, min_corr=0.5, rank=25, lam_div=50.0, iters=60, z=10.0, scale_floor=0.25,
                cap=5000.0, frozen_hours=168, max_filled=0.3, validate=True, max_val_error=0.0, write_flags=True)
    groups = ia.find_groups(src); assert {(g[0], g[1]) for g in groups} == {("NETA", "PM2.5"), ("SMALL", "PM2.5")}, groups
    res = {g[0]: ia.process_group((g[0], g[1], g[2], src, out, opts)) for g in groups}
    rep = pd.DataFrame([r for rr, _ in res.values() for r in rr]).set_index("file"); mrep = {k: m for k, (_, m) in res.items()}
    assert mrep["NETA"]["status"] == "imputed", mrep["NETA"]
    assert mrep["SMALL"]["status"].startswith("not imputed"), mrep["SMALL"]
    outv = lambda net, k: pd.read_csv(os.path.join(out, net, "processed", f"site_{k}_PM2.5.csv")).iloc[:, 1].to_numpy()
    fl = lambda net, k: pd.read_csv(os.path.join(out, net, "processed", f"site_{k}_PM2.5.flags.csv"))

    # 1. never negative; observed values are never changed
    allmin = min(np.nanmin(outv("NETA", k)) for k in range(40)); assert allmin >= 0, allmin
    for k in (3, 5, 6):
        o = outv("NETA", k); src_v = pd.read_csv(os.path.join(src, "NETA", "processed", f"site_{k}_PM2.5.csv")).iloc[:, 1].to_numpy()
        ok = np.isfinite(src_v); assert np.allclose(o[ok], src_v[ok]), "an observed value was changed"
    # 2. cleaning: negative, sentinel, cap, outlier, frozen are removed and counted; and then filled (station 0 passes the checks)
    r0 = rep.loc["NETA/processed/site_0_PM2.5.csv"]
    assert r0["negative"] == 5 and r0["sentinel"] == 1 and r0["over_cap"] == 1 and r0["outlier"] >= 1 and r0["frozen"] >= 280, r0.to_dict()   # -9999 counts as negative
    assert r0["imputed"] == 1 and r0["filled"] >= 300 and not np.isnan(outv("NETA", 0)[100]) and outv("NETA", 0)[100] >= 0
    # 3. leading / trailing hours stay empty; a gap inside the hold-out window and a gap longer than the cap stay empty
    o2 = outv("NETA", 2); assert np.isnan(o2[:50]).all() and np.isnan(o2[-30:]).all(), "leading/trailing gaps must stay empty"
    assert np.isnan(o2[T - 100:T - 80]).all(), "a gap inside the hold-out window must not be filled"
    assert not np.isnan(o2[700:705]).any() and not np.isnan(o2[800:900]).any(), "internal gaps must be filled"
    o4 = outv("NETA", 4); assert np.isnan(o4[100:900]).all(), "a gap longer than the cap must stay empty"; assert rep.loc["NETA/processed/site_4_PM2.5.csv", "left_long_gap"] == 800
    f2 = fl("NETA", 2); assert (f2[(f2["flag"] == ia.HOLDOUT)].shape[0] == 20) and (f2["flag"] == ia.FILLED).sum() == 105
    # 4. a station that does not follow the network is not imputed, and is not kept
    r1 = rep.loc["NETA/processed/site_1_PM2.5.csv"]; assert r1["imputed"] == 0 and r1["keep"] == 0 and "correlation" in r1["reason"], r1.to_dict()
    # 5. a group with too few stations is written cleaned but untouched
    assert (rep.loc[[i for i in rep.index if i.startswith("SMALL")], "imputed"] == 0).all()
    # 6. quality: filled values are closer to the truth than a station-median fill
    errs, base = [], []
    for k in (2, 3):
        o = outv("NETA", k); m_ = np.isfinite(o)
        for a, b in ((700, 705), (800, 900)):
            errs.append(np.abs(o[a:b] - truth[k][a:b]).mean()); base.append(np.abs(np.nanmedian(o) - truth[k][a:b]).mean())
    assert np.mean(errs) < 0.6 * np.mean(base), (np.mean(errs), np.mean(base))
    # 7. self-validation ran
    assert mrep["NETA"].get("val_gaps", 0) > 0 and mrep["NETA"]["val_err_mean"] < 60, mrep["NETA"]
    print("all checks passed; filled error %.1f vs median-fill error %.1f; self-validation error %.1f%%" % (np.mean(errs), np.mean(base), mrep["NETA"]["val_err_mean"]))
