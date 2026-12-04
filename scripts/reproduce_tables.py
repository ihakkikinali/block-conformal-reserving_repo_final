# -*- coding: utf-8 -*-
"""
reproduce_tables.py
===================
Rebuilds article tables directly from the result files stored in this
repository. No model fitting is performed, so the script runs in seconds.

USAGE
-----
    python scripts/reproduce_tables.py

INPUT
-----
    simulation/results/*.csv
    data/processed/cas_triangle_summary.csv
    data/processed/cas_rolling_origin_summary_h12.csv
    results/cas/*.csv

OUTPUT (under results/tables/)
------------------------------
    table2_minimum_k.csv
    table4_simulation_coverage.csv
    table5_triangles_by_line.csv
    table6_protocols.csv
    table7_benchmarks.csv
    table10_block_scores_by_origin.csv
    table11_absolute_score_h12.csv
"""

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "simulation" / "results"
CAS = ROOT / "results" / "cas"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def show(title: str, df: pd.DataFrame, name: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))
    print(df.to_string(index=False))
    df.to_csv(OUT / name, index=False)


# ---- Table 2: minimum K for a finite exact interval (Corollary 3.2) --------
def k_min(alpha: float) -> int:
    k = 1
    while math.ceil(round((k + 1) * (1 - alpha), 10)) > k:
        k += 1
    return k


t2 = pd.DataFrame([{"alpha": a, "coverage_%": round(100 * (1 - a), 1),
                    "K_min": k_min(a)}
                   for a in (0.25, 0.20, 0.15, 0.10, 0.05, 0.01, 0.005)])
show("Table 2  Minimum K for a finite exact block-conformal interval", t2,
     "table2_minimum_k.csv")

# ---- Table 4: controlled simulation (Section 4) -----------------------------
dep = read(SIM / "dependence_coverage.csv")
conf = read(SIM / "dependence_coverage_confirmatory.csv")
t4 = dep[["n_cells", "rho"]].copy()
t4["base_cov_%"] = (100 * dep["base_coverage"]).round(2)
t4["exact_block_cov_%"] = (100 * dep["block_coverage"]).round(2)
t4["exact_block_cov_1e6_%"] = (100 * conf["block_coverage"]).round(2)
t4["width_ratio"] = dep["width_ratio"].round(2)
show("Table 4  Monte Carlo coverage at 95% nominal (K = 39)", t4,
     "table4_simulation_coverage.csv")

# ---- Table 5: company-line triangles by line of business -------------------
tri = read(PROC / "cas_triangle_summary.csv")
t5 = (tri.groupby(["lob", "lob_name"]).size().rename("triangles")
         .reset_index())
t5 = pd.concat([t5, pd.DataFrame([{"lob": "total", "lob_name": "Total",
                                   "triangles": int(t5["triangles"].sum())}])],
               ignore_index=True)
show("Table 5  Company-line triangles by line of business", t5,
     "table5_triangles_by_line.csv")

# ---- Table 6: rolling-origin protocols --------------------------------------
h12 = read(PROC / "cas_rolling_origin_summary_h12.csv")
cc12 = pd.read_csv(CAS / "cas_classical_conformal_results_h12.csv.gz",
                   encoding="utf-8-sig", usecols=["K_calib"])
bc5 = read(CAS / "cas_block_conformal_results.csv")
bc5 = bc5[(bc5["method"] == "empirical_block") & (bc5["alpha"] == 0.05)]
bc5_pos = bc5[bc5["realized_reserve"] > 0]
t6 = pd.DataFrame([
    {"protocol": "Extended H = 12",
     "test_origins": len(h12),
     "positive_reserve": int((h12["realized_reserve"] > 0).sum()),
     "K_range": f"{cc12['K_calib'].min()}-{cc12['K_calib'].max()}"},
    {"protocol": "Late-stage H = 5",
     "test_origins": len(bc5_pos),
     "positive_reserve": len(bc5_pos),
     "K_range": f"{bc5['K_calib'].min()}-{bc5['K_calib'].max()}"},
])
show("Table 6  Rolling-origin protocols", t6, "table6_protocols.csv")

# ---- Table 7: benchmark comparison, H = 12 protocol -------------------------
bench = read(CAS / "cas_benchmark_summary_h12.csv")
raw = bench[bench["type"] == "raw"]
v2 = read(CAS / "paper_table_h12_v2.csv")
cl = v2[v2["type"] == "conformal_empirical"].assign(
    method="CL/Mack/ODP + conformal (empirical)")
rows = []
for method, g in pd.concat([raw, cl]).groupby("method", sort=False):
    row = {"method": method, "n": int(g["n"].iloc[0])}
    for nominal in (0.90, 0.95):
        r = g[(g["nominal"] - nominal).abs() < 1e-9].iloc[0]
        tag = f"{int(round(nominal * 100))}%"
        row[f"cov_{tag}"] = round(100 * r["emp_coverage"], 1)
        row[f"gap_pp_{tag}"] = round(r["gap_pp"], 1)
        row[f"med_width_{tag}"] = round(r["median_width"])
    rows.append(row)
show("Table 7  Coverage and median width, H = 12 (positive-reserve subset)",
     pd.DataFrame(rows), "table7_benchmarks.csv")

# ---- Table 10: block scores by valuation origin (ML base, H = 12) ----------
ml = read(CAS / "cas_ml_reserve_results_h12.csv")
ok = ml[(ml["status"] == "ok") & (ml["realized_reserve"] > 0)].copy()
ok["relative_score"] = ok["abs_block_score"] / ok["pipeline_reserve"].abs()
t10 = (ok.groupby("cv")
         .agg(n=("abs_block_score", "size"),
              median_abs_score=("abs_block_score", "median"),
              median_relative_score=("relative_score", "median"))
         .reset_index())
t10 = t10[t10["cv"].isin([2004, 2006, 2008, 2010, 2012, 2014, 2015])]
t10["median_abs_score"] = t10["median_abs_score"].round(0).astype(int)
t10["median_relative_score"] = t10["median_relative_score"].round(2)
show("Table 10  Median absolute and relative block score by valuation origin",
     t10, "table10_block_scores_by_origin.csv")

# ---- Table 11: absolute-score row, H = 12 ML experiment ---------------------
mls = read(CAS / "cas_ml_conformal_summary_h12.csv")
r = mls[(mls["type"] == "conformal_empirical")
        & ((mls["nominal"] - 0.95).abs() < 1e-9)].iloc[0]
t11 = pd.DataFrame([{
    "score": "absolute, H = 12 (six-origin window)",
    "n": int(r["n"]),
    "emp_cov_95_%": round(100 * r["emp_coverage"], 1),
    "gap_pp": round(r["gap_pp"], 1),
    "median_width": round(r["median_width"]),
}])
show("Table 11  Absolute block score, H = 12 (empirical variant, 95% nominal)",
     t11, "table11_absolute_score_h12.csv")

print(f"\nTables written to {OUT}")
