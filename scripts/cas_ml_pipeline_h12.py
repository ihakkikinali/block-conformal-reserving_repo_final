# -*- coding: utf-8 -*-
"""
cas_ml_pipeline_h12.py
=======================
ML pipeline (HistGBM) + block-conformal on H=12 rolling origins.

This script runs BOTH steps in sequence:
  Step 1: cas_pipeline_reserve.py logic -> ML block scores
  Step 2: cas_block_conformal.py logic  -> conformal intervals

USAGE
-----
    python cas_ml_pipeline_h12.py
    python cas_ml_pipeline_h12.py "C:/path/to/project"

INPUT
-----
    data/processed/cas_all_cells.csv
    data/processed/cas_rolling_origin_summary_h12.csv

OUTPUT
------
    results/cas/cas_ml_reserve_results_h12.csv       (ML block scores)
    results/cas/cas_ml_conformal_results_h12.csv     (conformal intervals)
    results/cas/cas_ml_conformal_summary_h12.csv     (coverage summary)

RUNTIME: ~20-30 minutes (9252 origins, HistGBM)
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ---- resolve project root --------------------------------------------------
if len(sys.argv) > 1:
    BASE_DIR = Path(sys.argv[1])
elif "BASE_DIR" in os.environ:
    BASE_DIR = Path(os.environ["BASE_DIR"])
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

# ---- paths -----------------------------------------------------------------
CELLS_PATH   = BASE_DIR / "data" / "processed" / "cas_all_cells.csv"
ROLLING_PATH = BASE_DIR / "data" / "processed" / "cas_rolling_origin_summary_h12.csv"
OUT_ML       = BASE_DIR / "results" / "cas" / "cas_ml_reserve_results_h12.csv"
OUT_CONF     = BASE_DIR / "results" / "cas" / "cas_ml_conformal_results_h12.csv"
OUT_SUMMARY  = BASE_DIR / "results" / "cas" / "cas_ml_conformal_summary_h12.csv"
(BASE_DIR / "results" / "cas").mkdir(parents=True, exist_ok=True)

# ---- conformal settings ----------------------------------------------------
ALPHA_LIST        = [0.20, 0.10, 0.05, 0.01]
MIN_CALIB_BLOCKS  = 2
WEIGHT_DECAY      = 0.35
K_WINDOW          = 6     # sliding window: use only last K_WINDOW calib origins
RANDOM_STATE      = 42


# ============================================================================
# STEP 1: ML PIPELINE (same logic as cas_pipeline_reserve.py)
# ============================================================================

def signed_log1p(y):
    y = np.asarray(y, dtype=float)
    return np.sign(y) * np.log1p(np.abs(y))

def inverse_signed_log1p(z):
    z = np.asarray(z, dtype=float)
    return np.sign(z) * np.expm1(np.abs(z))

def make_features(df, min_ay, min_cy):
    X = pd.DataFrame({
        "AY_rel":         df["AY"].astype(float) - float(min_ay),
        "DY":             df["DY"].astype(float),
        "CY_rel":         df["CY"].astype(float) - float(min_cy),
        "log_EP":         df["log_EP"].astype(float),
        "earned_premium": df["earned_premium"].astype(float),
    })
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        med = X[col].median()
        X[col] = X[col].fillna(med if np.isfinite(med) else 0.0)
    return X

def fit_model(train_df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.dummy import DummyRegressor

    y_raw = train_df["Y"].astype(float).values
    mask  = np.isfinite(y_raw)
    train_df = train_df.loc[mask].copy()
    y_raw    = y_raw[mask]
    if len(train_df) == 0:
        return None, None, None, 0

    min_ay = int(train_df["AY"].min())
    min_cy = int(train_df["CY"].min())
    X_train = make_features(train_df, min_ay, min_cy)
    y_train = signed_log1p(y_raw)

    if len(train_df) < 25 or len(np.unique(y_train)) < 3:
        model = DummyRegressor(strategy="median")
    else:
        model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05,
            max_iter=250, max_leaf_nodes=15,
            min_samples_leaf=8, l2_regularization=0.05,
            random_state=RANDOM_STATE,
        )
    model.fit(X_train, y_train)
    return model, min_ay, min_cy, len(train_df)

def predict_reserve(model, future_df, min_ay, min_cy):
    if model is None or future_df.empty:
        return np.nan
    X_fut = make_features(future_df, min_ay, min_cy)
    pred  = inverse_signed_log1p(model.predict(X_fut))
    return float(np.nansum(pred))


def run_ml_pipeline(cells, rolling):
    print("=" * 70)
    print(f"Step 1: ML pipeline  ({len(rolling):,} origins)")
    print("=" * 70)

    cells["company"]   = cells["company"].astype(str)
    rolling["company"] = rolling["company"].astype(str)

    records = []
    for _, row in tqdm(rolling.iterrows(), total=len(rolling), desc="ML pipeline"):
        company, lob, cv = str(row["company"]), str(row["lob"]), int(row["cv"])
        g = cells[(cells["company"]==company) & (cells["lob"]==lob)].copy()

        if g.empty:
            records.append({**row.to_dict(), "pipeline_reserve": np.nan,
                            "block_score": np.nan, "abs_block_score": np.nan,
                            "model": "none", "status": "no_cells"})
            continue

        train  = g[g["CY"] < cv]
        future = g[g["CY"] > cv]

        if len(train) < 5 or future.empty:
            records.append({**row.to_dict(), "pipeline_reserve": np.nan,
                            "block_score": np.nan, "abs_block_score": np.nan,
                            "model": "none", "status": "insufficient_data"})
            continue

        try:
            model, min_ay, min_cy, n_tr = fit_model(train)
            if model is None:
                raise RuntimeError("fit_failed")
            pred     = predict_reserve(model, future, min_ay, min_cy)
            realized = float(row["realized_reserve"])
            score    = realized - pred
            records.append({**row.to_dict(),
                            "pipeline_reserve": pred,
                            "block_score":      score,
                            "abs_block_score":  abs(score),
                            "model":            type(model).__name__,
                            "n_train_used":     n_tr,
                            "status":           "ok"})
        except Exception as e:
            records.append({**row.to_dict(), "pipeline_reserve": np.nan,
                            "block_score": np.nan, "abs_block_score": np.nan,
                            "model": "error", "status": f"error:{e}"})

    df = pd.DataFrame(records)
    df.to_csv(OUT_ML, index=False, encoding="utf-8-sig")
    ok = (df["status"]=="ok").sum()
    print(f"  -> {OUT_ML}  ({ok:,} OK / {len(df):,} total)")
    return df


# ============================================================================
# STEP 2: BLOCK-CONFORMAL (same logic as cas_block_conformal.py)
# ============================================================================

def minimum_k_required(alpha):
    k = 1
    while int(np.ceil((k+1)*(1-alpha))) > k:
        k += 1
    return k

def exact_q(s, a):
    k = len(s)
    if k == 0: return np.inf
    r = int(np.ceil((k+1)*(1-a)))
    return float(np.sort(s)[r-1]) if r <= k else np.inf

def empirical_q(s, a):
    if len(s) == 0: return np.inf
    try:    return float(np.quantile(s, 1-a, method="higher"))
    except: return float(np.quantile(s, 1-a, interpolation="higher"))

def weighted_q(s, a, decay=WEIGHT_DECAY):
    k = len(s)
    if k == 0: return np.inf
    w = np.exp(decay * np.arange(k)); w /= w.sum()
    o = np.argsort(s); c = np.cumsum(w[o])
    return float(s[o[min(np.searchsorted(c, 1-a, "left"), k-1)]])

def make_interval(best, q, realized):
    if not np.isfinite(q):
        return {"lower": -np.inf, "upper": np.inf, "width": np.inf,
                "covered": 1, "finite": 0}
    lo, hi = best-q, best+q
    return {"lower": lo, "upper": hi, "width": hi-lo,
            "covered": int(lo <= realized <= hi), "finite": 1}


def run_conformal(ml_df):
    print("\n" + "=" * 70)
    print(f"Step 2: Block-conformal  (K_WINDOW={K_WINDOW})")
    print("=" * 70)

    df = ml_df[ml_df["status"]=="ok"].copy()
    df["company"] = df["company"].astype(str)
    df = df.sort_values(["company","lob","cv"]).reset_index(drop=True)

    records = []
    for (company, lob), g in tqdm(df.groupby(["company","lob"], sort=False),
                                   desc="Conformal"):
        g = g.sort_values("cv").reset_index(drop=True)
        if len(g) <= MIN_CALIB_BLOCKS:
            continue

        for test_idx in range(MIN_CALIB_BLOCKS, len(g)):
            calib_all = g.iloc[:test_idx]
            test      = g.iloc[test_idx]
            realized  = float(test["realized_reserve"])
            best      = float(test["pipeline_reserve"])
            cv        = int(test["cv"])

            if not np.isfinite(best):
                continue

            # Sliding window
            calib = calib_all.iloc[-K_WINDOW:] if len(calib_all) > K_WINDOW else calib_all
            s_abs = np.abs(calib["block_score"].astype(float).values)
            s_abs = s_abs[np.isfinite(s_abs)]

            if len(s_abs) == 0:
                continue

            for alpha in ALPHA_LIST:
                for variant, q in [("exact",     exact_q(s_abs, alpha)),
                                   ("empirical",  empirical_q(s_abs, alpha)),
                                   ("weighted",   weighted_q(s_abs, alpha))]:
                    out = make_interval(best, q, realized)
                    records.append({
                        "company": company, "lob": lob, "cv": cv,
                        "alpha": alpha, "nominal_coverage": 1-alpha,
                        "method": variant,
                        "K_calib": len(s_abs),
                        "K_window": min(len(calib_all), K_WINDOW),
                        "min_K_required": minimum_k_required(alpha),
                        "finite_exact_possible": int(len(s_abs) >= minimum_k_required(alpha)),
                        "realized_reserve": realized, "best_estimate": best,
                        "q_hat": q,
                        **{f"conf_{k}": v for k, v in out.items()},
                    })

    result = pd.DataFrame(records)
    result.to_csv(OUT_CONF, index=False, encoding="utf-8-sig")
    print(f"  -> {OUT_CONF}  ({len(result):,} rows)")

    # Summary
    rows = []
    pos = result[result["realized_reserve"] > 0]
    for (variant, alpha), g in pos.groupby(["method","alpha"]):
        fin = g[g["conf_finite"]==1]
        emp = g["conf_covered"].mean()
        rows.append({
            "method": f"ML+conformal [{variant}]",
            "type": f"conformal_{variant}",
            "alpha": alpha, "nominal": 1-alpha,
            "n": len(g),
            "finite_rate": g["conf_finite"].mean(),
            "emp_coverage": emp,
            "gap_pp": abs(emp-(1-alpha))*100,
            "median_width": fin["conf_width"].median() if len(fin) else np.nan,
        })
    summary = pd.DataFrame(rows).sort_values(["alpha","method"])
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    # Print key results
    print("\n  ML+conformal @ 95% nominal (positive-reserve subset):")
    print(f"  {'Method':<32} {'n':>6} {'Coverage':>9} {'Gap(pp)':>8} {'Width':>10}")
    print("  " + "-"*68)
    for _, r in summary[summary["alpha"]==0.05].iterrows():
        print(f"  {r['method']:<32} {r['n']:>6,.0f} {r['emp_coverage']*100:>8.1f}% "
              f"{r['gap_pp']:>8.2f} {r['median_width']:>10,.0f}")

    return result, summary


# ============================================================================
# MAIN
# ============================================================================

def main():
    for path in [CELLS_PATH, ROLLING_PATH]:
        if not path.exists():
            sys.exit(f"ERROR: {path} not found.")

    cells   = pd.read_csv(CELLS_PATH)
    rolling = pd.read_csv(ROLLING_PATH)

    print(f"BASE_DIR     : {BASE_DIR}")
    print(f"Rolling rows : {len(rolling):,}  (H=12)")
    print()

    # Step 1 — run ML pipeline (skip if already done)
    if OUT_ML.exists():
        print(f"Loading existing ML results: {OUT_ML}")
        ml_df = pd.read_csv(OUT_ML)
        ml_df["company"] = ml_df["company"].astype(str)
    else:
        ml_df = run_ml_pipeline(cells, rolling)

    ok_n = (ml_df["status"]=="ok").sum()
    print(f"\n  ML results: {ok_n:,} OK origins")

    # Step 2 — conformal
    conf_result, summary = run_conformal(ml_df)

    print(f"\nOutput files:")
    for f in [OUT_ML, OUT_CONF, OUT_SUMMARY]:
        size = f"{f.stat().st_size/1024:.0f} KB" if f.exists() else "missing"
        print(f"  {f}  [{size}]")


if __name__ == "__main__":
    main()
