"""Copy ONE processed ASHRAE site file (TIME-preprocessed, first column = timestamp, other columns = buildings)
into the smoke-data folder, optionally keeping only the last --n-rows rows and the first --max-buildings columns.

Nothing is imputed or altered: missing values stay as NaN exactly as the models will see them in a real run.
The file name is kept (site_04.csv) because TIME's item ids, and therefore the dataset names, derive from it.
"""
import argparse
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-buildings", type=int, default=10)
    ap.add_argument("--n-rows", type=int, default=0, help="keep only the last N rows (0 = all)")
    a = ap.parse_args()

    df = pd.read_csv(a.src, index_col=0, parse_dates=True)
    if a.n_rows:
        df = df.iloc[-a.n_rows:]
    df = df.iloc[:, : a.max_buildings]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out)
    print(f"source   : {a.src}")
    print(f"written  : {a.out}")
    print(f"shape    : {df.shape[0]} hourly rows x {df.shape[1]} buildings  ({df.index[0]} -> {df.index[-1]})")
    print("missing share per building:")
    for c in df.columns:
        print(f"   {c}: {df[c].isna().mean():.3%}")


if __name__ == "__main__":
    main()
