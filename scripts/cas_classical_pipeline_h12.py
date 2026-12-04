# -*- coding: utf-8 -*-
"""
cas_classical_pipeline_h12.py
==============================
Runs the classical reserving pipeline (CL, Mack, ODP + conformal)
on the H=12 rolling-origin summary.

USAGE
-----
Run from the project root folder (same folder that contains data/ and results/):
    python cas_classical_pipeline_h12.py

Or with explicit path:
    python cas_classical_pipeline_h12.py "C:/path/to/project"

INPUT
-----
    data/processed/cas_all_cells.csv
    data/processed/cas_rolling_origin_summary_h12.csv   <- from cas_prepare_h12.py

OUTPUT
------
    results/cas/cas_classical_reserve_results_h12.csv
    results/cas/cas_classical_conformal_results_h12.csv
    results/cas/cas_benchmark_summary_h12.csv

RUNTIME: ~10-15 minutes (N_BOOT=150, 9252 origins)
"""

import os, sys
from pathlib import Path

# ---- resolve project root ------------------------------------------------
if len(sys.argv) > 1:
    BASE_DIR = Path(sys.argv[1])
elif "BASE_DIR" in os.environ:
    BASE_DIR = Path(os.environ["BASE_DIR"])
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

# ---- add project root to path so cas_classical_pipeline can be imported ---
sys.path.insert(0, str(BASE_DIR))

# ---- import the main pipeline module and override its paths ---------------
import cas_classical_pipeline as cp

cp.CELLS_PATH   = BASE_DIR / "data"    / "processed" / "cas_all_cells.csv"
cp.ROLLING_PATH = BASE_DIR / "data"    / "processed" / "cas_rolling_origin_summary_h12.csv"
cp.OUT_RAW      = BASE_DIR / "results" / "cas" / "cas_classical_reserve_results_h12.csv"
cp.OUT_CONF     = BASE_DIR / "results" / "cas" / "cas_classical_conformal_results_h12.csv"
cp.OUT_BENCH    = BASE_DIR / "results" / "cas" / "cas_benchmark_summary_h12.csv"
cp.N_BOOT       = 150

(BASE_DIR / "results" / "cas").mkdir(parents=True, exist_ok=True)

print(f"BASE_DIR      : {BASE_DIR}")
print(f"ROLLING INPUT : {cp.ROLLING_PATH}")
print(f"OUTPUT DIR    : {BASE_DIR / 'results' / 'cas'}")
print()

if not cp.CELLS_PATH.exists():
    sys.exit(f"ERROR: {cp.CELLS_PATH} not found.")
if not cp.ROLLING_PATH.exists():
    sys.exit(f"ERROR: {cp.ROLLING_PATH} not found.\nRun cas_prepare_h12.py first.")

if __name__ == "__main__":
    import pandas as pd
    cells   = pd.read_csv(cp.CELLS_PATH)
    rolling = pd.read_csv(cp.ROLLING_PATH)
    cells["company"]   = cells["company"].astype(str)
    rolling["company"] = rolling["company"].astype(str)
    print(f"Loaded {len(rolling):,} rolling origins, {len(cells):,} cells")
    classical_raw = cp.run_classical_pipeline(cells, rolling)
    conf_result   = cp.run_classical_conformal(classical_raw)
    bench         = cp.build_benchmark(classical_raw, conf_result)
    print("\n=== DONE ===")
    for alpha in [0.10, 0.05]:
        cp.print_table(bench, alpha)
    print("\nOutput files:")
    for f in [cp.OUT_RAW, cp.OUT_CONF, cp.OUT_BENCH]:
        size = f"{f.stat().st_size/1024:.0f} KB" if f.exists() else "missing"
        print(f"  {f}  [{size}]")
