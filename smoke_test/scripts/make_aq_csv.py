"""Merge the first --n-stations imputed per-station files of one pollutant into one wide CSV (timestamp + one column per station),
keeping the last --n-rows hourly rows. Files are already imputed upstream; nothing else is altered."""
import argparse, glob, os, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--pollutant", default="PM2.5"); ap.add_argument("--out", required=True)
ap.add_argument("--n-stations", type=int, default=10); ap.add_argument("--n-rows", type=int, default=2000)
a = ap.parse_args()
cols = {}
for f in sorted(glob.glob(f"{a.src}/site_*_{a.pollutant}.csv")):
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[-a.n_rows:, 0]
    if s.isna().all() or s.nunique() < 5: continue          # skip dead / constant stations
    cols[os.path.basename(f)[len("site_"):-len(f"_{a.pollutant}.csv")]] = s
    if len(cols) == a.n_stations: break
df = pd.DataFrame(cols); os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out)
print("written", a.out, df.shape, df.index[0], "->", df.index[-1]); print("stations:", list(df.columns)); print("NaN share:", float(df.isna().mean().mean()))
