"""Synthetic checks for impute_airquality.py:  python test_impute_airquality.py"""
import numpy as np
import pandas as pd
from impute_airquality import clean_and_impute, NEG, NONFINITE, OUTLIER, FROZEN, MISSING, INTERP, CLIMATOLOGY

rng = np.random.default_rng(0)
n = 24 * 400                                   # 400 days, so every month x hour bucket is well populated
ts = pd.date_range("2022-01-01", periods=n, freq="h")
season = 1 + 0.5 * np.sin((ts.dayofyear.to_numpy() / 365) * 2 * np.pi)
base = season * (20 + 10 * np.sin(np.arange(n) * 2 * np.pi / 24)) + rng.gamma(2, 2, n)
x = base.copy()
x[1000] = -5.0                                 # negative                        -> removed, 1 h hole -> interpolated
x[1100] = np.inf                               # non-finite                      -> removed, interpolated
x[1200] = 1e37                                 # absurd magnitude                -> removed, interpolated
x[1300] = 1e7
x[1500:1502] = np.nan                          # 2 h gap  -> interpolated
x[1600:1603] = np.nan                          # 3 h gap  -> interpolated
x[1700:1704] = np.nan                          # 4 h gap  -> climatology (flag 7)
x[2000:2200] = 7.0                             # frozen 200 h -> removed -> climatology
x[3000:3020] = base[3000:3020] * 8             # real sharp episode (8x for 20 h) -> must survive
x[0:2] = np.nan                                # leading gap -> climatology
x[4000:4500] = np.nan                          # 500 h gap -> climatology

v, f, rem = clean_and_impute(x, ts, hold_out=336)
assert rem == dict(negative=1, nonfinite=1, outlier=2, frozen=200), rem
assert not np.isnan(v).any(), "no NaN may remain when training data exists"
assert (f[1500:1502] == INTERP).all() and (f[1600:1603] == INTERP).all()
assert (f[1700:1704] == CLIMATOLOGY).all() and (f[4000:4500] == CLIMATOLOGY).all() and (f[0:2] == CLIMATOLOGY).all()
assert (f[2000:2200] == CLIMATOLOGY).all()
assert v[1200] < 1e4 and v[1300] < 1e4, "garbage must not survive"
assert f[3000:3020].max() == 0 and np.allclose(v[3000:3020], x[3000:3020]), "real episode must be kept"
assert v.min() >= 0, "never negative"
for s, e in [(1500, 1502), (1600, 1603)]:     # interpolated values lie between their neighbours
    lo, hi = sorted([v[s - 1], v[e]]); assert lo - 1e-9 <= v[s:e].min() and v[s:e].max() <= hi + 1e-9
# climatology is sensible: the 500 h gap (late June -> mid July here) is filled near the real level of that season
real = base[4000:4500].mean(); filled = v[4000:4500].mean()
assert abs(filled - real) / real < 0.35, (filled, real)

# NO LEAKAGE: change everything in the held-out last 336 h (values and gaps) -> nothing before it may change,
# and a gap inside the held-out window is filled from training statistics only.
x2 = x.copy(); x2[-336:] = 5000.0; x2[-100:-80] = np.nan
v2, f2, _ = clean_and_impute(x2, ts, hold_out=336)
assert np.array_equal(v[:-336], v2[:-336]), "held-out data influenced the training part"
assert (f2[-100:-80] == CLIMATOLOGY).all() and v2[-100:-80].max() < 1000, "held-out values leaked into a fill"
# a short gap that touches the held-out window is NOT interpolated across it
x3 = x.copy(); x3[-337:-335] = np.nan
_, f3, _ = clean_and_impute(x3, ts, hold_out=336)
assert (f3[-337:-335] == CLIMATOLOGY).all()
# no training data at all -> stays NaN, does not crash
v4, f4, _ = clean_and_impute(np.full(300, np.nan), pd.date_range("2022-01-01", periods=300, freq="h"), hold_out=336)
assert np.isnan(v4).all()
print("all synthetic checks passed; removed:", rem, ";", {k: int((f == c).sum()) for k, c in
      dict(missing=MISSING, interp=INTERP, climatology=CLIMATOLOGY).items()})
