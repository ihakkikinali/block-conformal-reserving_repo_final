# -*- coding: utf-8 -*-
"""
cas_prepare_h12.py
==================
Generates the H=12 rolling-origin summary from the CAS cells file.

USAGE
-----
Run from the project root folder:
    python cas_prepare_h12.py

Or with explicit path (recommended for paths with special characters):
    python cas_prepare_h12.py "C:/path/to/project"

INPUT  : data/processed/cas_all_cells.csv
OUTPUT : data/processed/cas_rolling_origin_summary_h12.csv

RUNTIME: ~30 seconds
"""

import os, sys
import pandas as pd
import numpy as np
from pathlib import Path

# ---- resolve project root ------------------------------------------------
if len(sys.argv) > 1:
    BASE_DIR = Path(sys.argv[1])
elif "BASE_DIR" in os.environ:
    BASE_DIR = Path(os.environ["BASE_DIR"])
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

CELLS_PATH = BASE_DIR / "data" / "processed" / "cas_all_cells.csv"
OUT_PATH   = BASE_DIR / "data" / "processed" / "cas_rolling_origin_summary_h12.csv"

CV_MIN        = 2004
CV_MAX        = 2015
MIN_TRAIN_OBS = 10


def main():
    print(f"BASE_DIR : {BASE_DIR}")
    print(f"INPUT    : {CELLS_PATH}")
    print(f"OUTPUT   : {OUT_PATH}")

    if not CELLS_PATH.exists():
        print(f"\nERROR: File not found:\n  {CELLS_PATH}")
        print("\nFix: provide the project root as argument:")
        print('  python cas_prepare_h12.py "C:/path/to/project"')
        sys.exit(1)

    print("\nLoading cells...")
    cells = pd.read_csv(CELLS_PATH)
    cells["company"] = cells["company"].astype(str)
    print(f"  {len(cells):,} cells loaded, "
          f"{cells['company'].nunique()} companies, "
          f"CY {cells['CY'].min()}-{cells['CY'].max()}")

    records = []
    groups  = cells.groupby(["company", "company_name", "lob", "lob_name"])
    total   = len(groups)

    for i, ((company, company_name, lob, lob_name), g) in enumerate(groups):
        if i % 100 == 0:
            print(f"  {i}/{total} groups...")

        for cv in range(CV_MIN, CV_MAX + 1):
            train  = g[g["CY"] < cv]
            future = g[g["CY"] > cv]

            if len(train) < MIN_TRAIN_OBS:
                continue

            records.append({
                "company":          company,
                "company_name":     company_name,
                "lob":              lob,
                "lob_name":         lob_name,
                "cv":               cv,
                "n_train":          len(train),
                "n_future":         len(future),
                "realized_reserve": float(future["Y"].sum()),
                "train_max_CY":     int(train["CY"].max()),
            })

    df = pd.DataFrame(records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    pos = (df["realized_reserve"] > 0).sum()
    print(f"\nDone!")
    print(f"  Rows    : {len(df):,}")
    print(f"  Groups  : {df.groupby(['company','lob']).ngroups}")
    print(f"  cv range: {df['cv'].min()} - {df['cv'].max()}")
    print(f"  Positive reserve: {pos:,} ({pos/len(df)*100:.1f}%)")
    print(f"\n  Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
