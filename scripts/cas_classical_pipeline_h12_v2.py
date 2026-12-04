# -*- coding: utf-8 -*-
"""
cas_classical_pipeline_h12_v2.py
=================================
H=12 classical reserving benchmark — fixed version.

Key fixes vs v1:
  1. Sliding-window conformal: use only the most recent K_WINDOW
     calibration origins instead of all H=12 (prevents early
     cv=2004-2007 outlier block scores from inflating quantile)
  2. Winsorisation option: cap block scores at per-LoB 95th percentile
  3. ML conformal correctly separated from classical benchmark

USAGE
-----
    python cas_classical_pipeline_h12_v2.py
    python cas_classical_pipeline_h12_v2.py "C:/path/to/project"

INPUT
-----
    data/processed/cas_all_cells.csv
    data/processed/cas_rolling_origin_summary_h12.csv

OUTPUT
------
    results/cas/cas_classical_reserve_results_h12.csv
    results/cas/cas_classical_conformal_results_h12_v2.csv
    results/cas/cas_benchmark_summary_h12_v2.csv
"""

import os, sys, warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ---- resolve project root ---------------------------------------------------
if len(sys.argv) > 1:
    BASE_DIR = Path(sys.argv[1])
elif "BASE_DIR" in os.environ:
    BASE_DIR = Path(os.environ["BASE_DIR"])
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

# ---- import base pipeline ---------------------------------------------------
import cas_classical_pipeline as cp

# ---- path overrides ---------------------------------------------------------
cp.CELLS_PATH   = BASE_DIR / "data"    / "processed" / "cas_all_cells.csv"
cp.ROLLING_PATH = BASE_DIR / "data"    / "processed" / "cas_rolling_origin_summary_h12.csv"
cp.OUT_RAW      = BASE_DIR / "results" / "cas" / "cas_classical_reserve_results_h12.csv"
OUT_CONF        = BASE_DIR / "results" / "cas" / "cas_classical_conformal_results_h12_v2.csv"
OUT_BENCH       = BASE_DIR / "results" / "cas" / "cas_benchmark_summary_h12_v2.csv"
(BASE_DIR / "results" / "cas").mkdir(parents=True, exist_ok=True)

# ---- new settings -----------------------------------------------------------
# Sliding window: use only the most recent K_WINDOW calibration origins.
# Prevents early cv=2004-2007 large errors from inflating the quantile.
# Set to None to use all available calibration origins (original behaviour).
K_WINDOW = 6        # last 6 calibration origins

# Winsorisation percentile for block scores within each (lob) group.
# Set to None to disable.
WINSORI_PCT = 0.95  # cap at 95th percentile of all block scores per LoB

ALPHA_LIST   = [0.20, 0.10, 0.05, 0.01]
MIN_CALIB    = 2
WEIGHT_DECAY = 0.35


# ---- winsorisation helper ---------------------------------------------------
def winsorise(scores_abs, cap_value):
    """Cap absolute block scores at a pre-computed cap value."""
    if cap_value is None or len(scores_abs) < 3:
        return scores_abs
    return np.minimum(scores_abs, float(cap_value))


# ---- improved conformal calibration -----------------------------------------
def run_conformal_v2(df, lob_winsor_caps=None):
    """
    Conformal calibration with:
      - sliding window (last K_WINDOW calib origins only)
      - per-LoB winsorisation of block scores
    """
    print("\nConformal calibration (v2: sliding window + winsorisation)...")
    df = df.sort_values(["company", "lob", "cv"]).reset_index(drop=True)

    # Build per-LoB winsorisation caps from all calibration scores
    if WINSORI_PCT is not None and lob_winsor_caps is None:
        lob_winsor_caps = {}
        for lob, g in df.groupby("lob"):
            scores = np.abs(g["cl_block_score"].dropna().values)
            scores = scores[np.isfinite(scores)]
            if len(scores) > 5:
                lob_winsor_caps[lob] = float(np.quantile(scores, WINSORI_PCT))
        print(f"  Winsorisation caps per LoB (95th pct):")
        for lob, cap in sorted(lob_winsor_caps.items()):
            print(f"    {lob}: {cap:,.0f}")

    records = []

    for (company, lob), g in tqdm(df.groupby(["company", "lob"], sort=False),
                                   desc="Conformal v2"):
        g = g.sort_values("cv").reset_index(drop=True)
        if len(g) <= MIN_CALIB:
            continue

        # LoB winsorisation cap
        lob_cap = lob_winsor_caps.get(lob, None) if lob_winsor_caps else None

        for test_idx in range(MIN_CALIB, len(g)):
            calib_all = g.iloc[:test_idx]
            test      = g.iloc[test_idx]
            realized  = float(test["realized_reserve"])
            cv        = int(test["cv"])

            # Sliding window: keep only the most recent K_WINDOW rows
            if K_WINDOW is not None and len(calib_all) > K_WINDOW:
                calib = calib_all.iloc[-K_WINDOW:]
            else:
                calib = calib_all

            for method, sc, bc in [
                ("cl_conformal",   "cl_block_score",   "cl_reserve"),
                ("mack_conformal", "mack_block_score",  "mack_reserve"),
                ("odp_conformal",  "odp_block_score",   "odp_reserve"),
            ]:
                s_raw = calib[sc].astype(float).values
                s_abs = np.abs(s_raw[np.isfinite(s_raw)])
                best  = float(test[bc])
                if not np.isfinite(best) or len(s_abs) == 0:
                    continue

                # Apply winsorisation
                s_abs_w = winsorise(s_abs, lob_cap)

                for alpha in ALPHA_LIST:
                    for variant, q in [
                        ("exact",         cp.exact_q(s_abs_w, alpha)),
                        ("empirical",     cp.empirical_q(s_abs_w, alpha)),
                        ("weighted",      cp.weighted_q(s_abs_w, alpha)),
                        # also compute without winsorisation for comparison
                        ("empirical_raw", cp.empirical_q(s_abs, alpha)),
                    ]:
                        out = cp.conformal_result(best, q, realized)
                        records.append({
                            "company":   company, "lob": lob, "cv": cv,
                            "alpha":     alpha, "nominal_coverage": 1 - alpha,
                            "method":    method, "conformal_variant": variant,
                            "K_calib":   len(s_abs),
                            "K_window":  len(s_abs_w),
                            "min_K_required": cp.minimum_k_required(alpha),
                            "finite_exact_possible": int(
                                len(s_abs_w) >= cp.minimum_k_required(alpha)),
                            "realized_reserve": realized,
                            "best_estimate": best,
                            "q_hat": q,
                            **{f"conf_{k}": v for k, v in out.items()},
                        })

    result = pd.DataFrame(records)
    result.to_csv(OUT_CONF, index=False, encoding="utf-8-sig")
    print(f"  -> {OUT_CONF}  ({len(result):,} rows)")
    return result, lob_winsor_caps


# ---- benchmark table --------------------------------------------------------
def build_benchmark_v2(classical_raw, conf_result):
    print("\nBuilding benchmark table v2...")
    rows = []
    pos  = classical_raw[classical_raw["realized_reserve"] > 0].copy()

    # Classical raw
    for label, cc, wc in [
        ("Mack (raw log-normal)", "mack_covered", "mack_width"),
        ("ODP Bootstrap (raw)",   "odp_covered",  "odp_width"),
    ]:
        for alpha in ALPHA_LIST:
            c_, w_ = f"{cc}_{alpha}", f"{wc}_{alpha}"
            if c_ not in pos.columns:
                continue
            sub = pos[[c_, w_]].dropna()
            if len(sub) == 0:
                continue
            emp = sub[c_].mean()
            rows.append({
                "method": label, "type": "raw",
                "alpha": alpha, "nominal": 1 - alpha,
                "n": len(sub), "emp_coverage": emp,
                "gap_pp": abs(emp - (1 - alpha)) * 100,
                "median_width": sub[w_].median(),
            })

    # Conformal (v2 variants)
    conf_pos = conf_result[conf_result["realized_reserve"] > 0].copy()
    for method, label in [
        ("cl_conformal",   "CL+conformal"),
        ("mack_conformal", "Mack+conformal"),
        ("odp_conformal",  "ODP+conformal"),
    ]:
        for variant in ["empirical", "empirical_raw", "weighted"]:
            sub_all = conf_pos[
                (conf_pos["method"] == method) &
                (conf_pos["conformal_variant"] == variant)
            ]
            for alpha in ALPHA_LIST:
                s = sub_all[sub_all["alpha"] == alpha]
                if len(s) == 0:
                    continue
                fin = s[s["conf_finite"] == 1]
                emp = s["conf_covered"].mean()
                rows.append({
                    "method": f"{label} [{variant}]",
                    "type":   f"conformal_{variant}",
                    "alpha":  alpha, "nominal": 1 - alpha,
                    "n": len(s),
                    "finite_rate": s["conf_finite"].mean(),
                    "emp_coverage": emp,
                    "gap_pp": abs(emp - (1 - alpha)) * 100,
                    "median_width": fin["conf_width"].median() if len(fin) else np.nan,
                })

    bench = pd.DataFrame(rows).sort_values(["alpha", "method"]).reset_index(drop=True)
    bench.to_csv(OUT_BENCH, index=False, encoding="utf-8-sig")
    print(f"  -> {OUT_BENCH}  ({len(bench):,} rows)")
    return bench


# ---- display ----------------------------------------------------------------
def print_comparison(bench, alpha=0.05):
    nom = 1 - alpha
    sub = bench[bench["alpha"] == alpha]
    # Show only key variants
    keep = sub[sub["method"].str.contains(
        r"raw|empirical\]|weighted\]", regex=True
    ) & ~sub["method"].str.contains("empirical_raw")]

    print(f"\n{'='*72}")
    print(f"  @ {nom*100:.0f}% nominal  (positive-reserve subset)")
    print(f"{'='*72}")
    print(f"  {'Method':<42} {'n':>6} {'Cov.':>7} {'Gap':>6} {'Width':>10}")
    print(f"  {'-'*72}")
    for _, r in keep.iterrows():
        c = r.get("emp_coverage", np.nan)
        g = r.get("gap_pp", np.nan)
        w = r.get("median_width", np.nan)
        n = r.get("n", np.nan)
        print(f"  {r['method']:<42} {n:>6,.0f} {c*100:>6.1f}% {g:>6.2f} {w:>10,.0f}")
    print(f"  {'='*72}")


# ---- main -------------------------------------------------------------------
def main():
    if not cp.CELLS_PATH.exists():
        sys.exit(f"ERROR: {cp.CELLS_PATH} not found.")
    if not cp.ROLLING_PATH.exists():
        sys.exit(f"ERROR: {cp.ROLLING_PATH} not found. Run cas_prepare_h12.py first.")

    cells   = pd.read_csv(cp.CELLS_PATH)
    rolling = pd.read_csv(cp.ROLLING_PATH)
    cells["company"]   = cells["company"].astype(str)
    rolling["company"] = rolling["company"].astype(str)
    print(f"Loaded {len(rolling):,} H=12 rolling origins")

    # Step 1: classical raw (reuse existing if available, else run fresh)
    if cp.OUT_RAW.exists():
        print(f"\nLoading existing raw results from {cp.OUT_RAW}")
        classical_raw = pd.read_csv(cp.OUT_RAW)
        classical_raw["company"] = classical_raw["company"].astype(str)
    else:
        classical_raw = cp.run_classical_pipeline(cells, rolling)

    # Step 2: conformal v2
    conf_result, lob_caps = run_conformal_v2(classical_raw)

    # Step 3: benchmark
    bench = build_benchmark_v2(classical_raw, conf_result)

    print("\n" + "=" * 72 + "\nRESULTS\n" + "=" * 72)
    for alpha in [0.10, 0.05]:
        print_comparison(bench, alpha)

    print(f"\nSettings used:")
    print(f"  K_WINDOW     = {K_WINDOW}  (sliding window for conformal)")
    print(f"  WINSORI_PCT  = {WINSORI_PCT}  (block score winsorisation)")
    print(f"\nOutput files:")
    for f in [cp.OUT_RAW, OUT_CONF, OUT_BENCH]:
        size = f"{f.stat().st_size/1024:.0f} KB" if f.exists() else "missing"
        print(f"  {f}  [{size}]")


if __name__ == "__main__":
    main()
