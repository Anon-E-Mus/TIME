"""Synthetic checks for impute_airquality.py:  python test_impute_airquality.py"""
import numpy as np
from impute_airquality import clean_and_impute, NEG, NONFINITE, OUTLIER, FROZEN, MISSING, INTERP

rng = np.random.default_rng(0)
n = 2000
base = 20 + 10 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.gamma(2, 2, n)
x = base.copy()
x[100] = -5.0                      # negative
x[200] = np.inf                    # non-finite
x[300] = 1e37                      # absurd magnitude
x[400] = 1e7
x[500:502] = np.nan                # 2 h gap  -> interpolated
x[600:603] = np.nan                # 3 h gap  -> interpolated
x[700:704] = np.nan                # 4 h gap  -> stays NaN
x[800:1000] = 7.0                  # frozen 200 h
x[1500:1520] = base[1500:1520] * 8 # real sharp episode (8x for 20 h) -> must survive
x[0:2] = np.nan                    # leading gap -> stays NaN

v, f, rem = clean_and_impute(x)
assert rem == dict(negative=1, nonfinite=1, outlier=2, frozen=200), rem
assert f[100] == NEG and np.isnan(v[100]) or f[100] == INTERP            # single-hour hole is bracketed -> interpolated
assert f[300] in (OUTLIER, INTERP) and f[400] in (OUTLIER, INTERP)
assert (v[300] < 1e4) and (v[400] < 1e4), "garbage must not survive"
assert f[500] == INTERP and f[501] == INTERP and f[600] == INTERP and f[602] == INTERP
assert np.isnan(v[700:704]).all() and (f[700:704] == MISSING).all(), "4 h gap must stay NaN"
assert (f[800:1000] == FROZEN).all() and np.isnan(v[800:1000]).all()
assert np.isnan(v[:2]).all()
assert not np.isnan(v[1500:1520]).any() and np.allclose(v[1500:1520], x[1500:1520]), "real episode must be kept"
assert np.nanmin(v) >= 0, "never negative"
# interpolated values lie between their neighbours
for s, e in [(500, 502), (600, 603)]:
    lo, hi = sorted([v[s - 1], v[e]]); assert lo - 1e-9 <= v[s:e].min() and v[s:e].max() <= hi + 1e-9
print("all synthetic checks passed; removed:", rem, ";", {k: int((f == c).sum()) for k, c in
      dict(neg=NEG, nonfinite=NONFINITE, outlier=OUTLIER, frozen=FROZEN, missing=MISSING, interp=INTERP).items()})
