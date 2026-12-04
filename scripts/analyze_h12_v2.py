# -*- coding: utf-8 -*-
"""
analyze_h12_v2.py
=================
Builds the summary table from cas_benchmark_summary_h12_v2.csv.

USAGE
-----
    python analyze_h12_v2.py
    python analyze_h12_v2.py "C:/path/to/project"

OUTPUT
------
    Summary tables printed to the console
    results/cas/paper_table_h12_v2.csv  (summary table)
"""

import sys, os
import pandas as pd
import numpy as np
from pathlib import Path

# ---- path ------------------------------------------------------------------
if len(sys.argv) > 1:
    BASE_DIR = Path(sys.argv[1])
elif "BASE_DIR" in os.environ:
    BASE_DIR = Path(os.environ["BASE_DIR"])
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

BENCH_PATH = BASE_DIR / "results" / "cas" / "cas_benchmark_summary_h12_v2.csv"
OUT_PATH   = BASE_DIR / "results" / "cas" / "paper_table_h12_v2.csv"

if not BENCH_PATH.exists():
    sys.exit(f"ERROR: {BENCH_PATH} not found.")

df = pd.read_csv(BENCH_PATH)
print(f"Loaded: {len(df)} rows from {BENCH_PATH.name}")
print(f"Methods: {sorted(df['method'].unique())}")
print(f"Alphas:  {sorted(df['alpha'].unique())}")

# ============================================================================
# SECTION 1 — Raw classical coverage (Table A top half)
# ============================================================================
print("\n" + "="*72)
print("  SECTION 1: Raw classical methods (Mack + ODP)")
print("="*72)

raw_methods = ["Mack (raw log-normal)", "ODP Bootstrap (raw)"]
alphas_show = [0.20, 0.10, 0.05, 0.01]

raw = df[df["method"].isin(raw_methods)].copy()
raw_pivot = raw.pivot_table(
    index="method",
    columns="alpha",
    values=["emp_coverage", "gap_pp", "median_width", "n"]
)

print(f"\n  {'Method':<28}", end="")
for a in alphas_show:
    print(f"  {int((1-a)*100)}% cov / gap", end="")
print()
print("  " + "-"*72)

for m in raw_methods:
    sub = raw[raw["method"] == m]
    print(f"  {m:<28}", end="")
    for a in alphas_show:
        r = sub[sub["alpha"] == a]
        if len(r):
            c = r["emp_coverage"].values[0]
            g = r["gap_pp"].values[0]
            n = r["n"].values[0]
            print(f"  {c*100:5.1f}% / {g:5.1f}pp", end="")
        else:
            print(f"  {'n/a':>14}", end="")
    print()

# sample sizes
print("\n  Sample sizes:")
for m in raw_methods:
    for a in [0.05]:
        r = raw[(raw["method"]==m) & (raw["alpha"]==a)]
        if len(r):
            print(f"    {m}: n={r['n'].values[0]:,.0f}")

# ============================================================================
# SECTION 2 — Conformal variants coverage (Table A bottom half)
# ============================================================================
print("\n" + "="*72)
print("  SECTION 2: Conformal calibration layer")
print("="*72)

# Key variants to show
conf_priority = [
    "CL+conformal [empirical]",
    "CL+conformal [empirical_raw]",   # without winsor/window (baseline)
    "CL+conformal [weighted]",
    "Mack+conformal [empirical]",
    "ODP+conformal [empirical]",
    "ML+conformal [empirical]",
    "ML+conformal [weighted]",
]

conf = df[df["method"].str.contains("conformal")].copy()

print(f"\n  {'Method':<46}  {'n':>6}  {'90% cov/gap':>14}  {'95% cov/gap':>14}  {'95% width':>10}")
print("  " + "-"*98)

shown_methods = [m for m in conf_priority if m in conf["method"].values]
# also add any method not in priority list
extra = [m for m in conf["method"].unique() if m not in conf_priority]
all_conf = shown_methods + extra

for m in all_conf:
    sub = conf[conf["method"] == m]
    if len(sub) == 0:
        continue
    r90 = sub[sub["alpha"] == 0.10]
    r95 = sub[sub["alpha"] == 0.05]
    if len(r90) == 0 or len(r95) == 0:
        continue
    n    = r90["n"].values[0]
    c90  = r90["emp_coverage"].values[0]
    g90  = r90["gap_pp"].values[0]
    c95  = r95["emp_coverage"].values[0]
    g95  = r95["gap_pp"].values[0]
    w95  = r95["median_width"].values[0] if pd.notna(r95["median_width"].values[0]) else np.nan
    fin  = r95.get("finite_rate", pd.Series([np.nan])).values[0]
    fin_s = f" [fin={fin:.0%}]" if pd.notna(fin) and fin < 0.99 else ""
    print(f"  {m:<46}  {n:>6,.0f}  "
          f"{c90*100:5.1f}%/{g90:5.1f}pp  "
          f"{c95*100:5.1f}%/{g95:5.1f}pp  "
          f"{w95:>10,.0f}{fin_s}")

# ============================================================================
# SECTION 3 — Paper table: side-by-side 95% nominal
# ============================================================================
print("\n" + "="*72)
print("  SECTION 3: PAPER TABLE (95% nominal — positive-reserve subset)")
print("="*72)
print()
print(f"  {'Method':<46} {'n':>6} {'Coverage':>9} {'Gap(pp)':>8} {'Med.Width':>11}")
print("  " + "-"*84)

# Raw methods first
print("  --- Classical raw (parametric intervals) ---")
for m in raw_methods:
    r = df[(df["method"]==m) & (df["alpha"]==0.05)]
    if len(r) == 0: continue
    c = r["emp_coverage"].values[0]; g = r["gap_pp"].values[0]
    w = r["median_width"].values[0]; n = r["n"].values[0]
    print(f"  {m:<46} {n:>6,.0f} {c*100:>8.1f}% {g:>8.2f} {w:>11,.0f}")

# Conformal — show empirical and weighted only
print("  --- Block-conformal layer (empirical variant) ---")
key_conf = [
    ("CL/Mack/ODP + conformal [empirical]",      "CL+conformal [empirical]"),
    ("CL/Mack/ODP + conformal [weighted]",        "CL+conformal [weighted]"),
    ("ML (HistGBM) + conformal [empirical]",      "ML+conformal [empirical]"),
    ("ML (HistGBM) + conformal [weighted]",       "ML+conformal [weighted]"),
]
for label, method in key_conf:
    r = df[(df["method"]==method) & (df["alpha"]==0.05)]
    if len(r) == 0: continue
    c = r["emp_coverage"].values[0]; g = r["gap_pp"].values[0]
    w = r["median_width"].values[0]; n = r["n"].values[0]
    fin = r["finite_rate"].values[0] if "finite_rate" in r.columns else np.nan
    fin_s = f" [K<Kmin: {1-fin:.0%}]" if pd.notna(fin) and fin < 0.99 else ""
    print(f"  {label:<46} {n:>6,.0f} {c*100:>8.1f}% {g:>8.2f} {w:>11,.0f}{fin_s}")

# ============================================================================
# SECTION 4 — Width reduction table (weighted vs empirical)
# ============================================================================
print("\n" + "="*72)
print("  SECTION 4: Width reduction (weighted vs empirical)")
print("="*72)

emp_vs_wgt = [
    ("CL+conformal",   "CL+conformal [empirical]",   "CL+conformal [weighted]"),
    ("ML+conformal",   "ML+conformal [empirical]",   "ML+conformal [weighted]"),
]
print()
print(f"  {'Method':<20} {'Empirical':>12} {'Weighted':>12} {'Reduction':>10}")
print("  " + "-"*58)
for label, m_emp, m_wgt in emp_vs_wgt:
    for a, nom in [(0.05, "95%"), (0.10, "90%")]:
        re = df[(df["method"]==m_emp) & (df["alpha"]==a)]
        rw = df[(df["method"]==m_wgt) & (df["alpha"]==a)]
        if len(re) == 0 or len(rw) == 0: continue
        we = re["median_width"].values[0]; ww = rw["median_width"].values[0]
        if pd.notna(we) and pd.notna(ww) and we > 0:
            red = (1 - ww/we)*100
            print(f"  {label+' @ '+nom:<20} {we:>12,.0f} {ww:>12,.0f} {red:>9.1f}%")

# ============================================================================
# SECTION 5 — Comparison: v1 (no fix) vs v2 (K_WINDOW + winsor)
# ============================================================================
if "CL+conformal [empirical_raw]" in df["method"].values:
    print("\n" + "="*72)
    print("  SECTION 5: Effect of K_WINDOW + winsorisation fix")
    print("="*72)
    print()
    print(f"  {'Method':<46} {'Width':>10} {'Coverage':>9} {'Gap':>7}")
    print("  " + "-"*72)
    for m, label in [
        ("CL+conformal [empirical_raw]", "CL+conformal (no fix — original)"),
        ("CL+conformal [empirical]",     "CL+conformal (K_window + winsor) "),
        ("CL+conformal [weighted]",      "CL+conformal (weighted, K_window)"),
    ]:
        r = df[(df["method"]==m) & (df["alpha"]==0.05)]
        if len(r) == 0: continue
        c = r["emp_coverage"].values[0]; g = r["gap_pp"].values[0]
        w = r["median_width"].values[0]
        print(f"  {label:<46} {w:>10,.0f} {c*100:>8.1f}% {g:>7.2f}")

# ============================================================================
# SECTION 6 — Save paper-ready CSV
# ============================================================================
paper_rows = []

for m, label in [
    ("Mack (raw log-normal)",        "Mack (raw log-normal)"),
    ("ODP Bootstrap (raw)",           "ODP Bootstrap (raw)"),
    ("CL+conformal [empirical]",      "CL/Mack/ODP + conformal [empirical]"),
    ("CL+conformal [weighted]",       "CL/Mack/ODP + conformal [weighted]"),
    ("ML+conformal [empirical]",      "ML (HistGBM) + conformal [empirical]"),
    ("ML+conformal [weighted]",       "ML (HistGBM) + conformal [weighted]"),
]:
    for alpha in [0.20, 0.10, 0.05, 0.01]:
        r = df[(df["method"]==m) & (df["alpha"]==alpha)]
        if len(r) == 0: continue
        row = r.iloc[0].to_dict()
        row["paper_label"] = label
        paper_rows.append(row)

paper_df = pd.DataFrame(paper_rows)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
paper_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"\n  Paper table saved -> {OUT_PATH}")
print(f"\nDone.")
