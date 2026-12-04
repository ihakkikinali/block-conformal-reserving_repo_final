# cas_pipeline_reserve.py
# HistGBM base reserve predictor on the late-stage rolling-origin protocol.
# Uses data/processed/cas_all_cells.csv and
# data/processed/cas_rolling_origin_summary.csv to compute the predicted
# reserve (pipeline_reserve) and the block score of every valuation origin.
#
# Usage (from the repository root):
#     python scripts/cas_pipeline_reserve.py

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor


# ============================================================
# 0. SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "cas"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CELLS_PATH = PROCESSED_DIR / "cas_all_cells.csv"
ROLLING_PATH = PROCESSED_DIR / "cas_rolling_origin_summary.csv"

OUT_PATH = RESULTS_DIR / "cas_pipeline_reserve_results.csv"
SUMMARY_PATH = RESULTS_DIR / "cas_pipeline_reserve_summary.csv"

RANDOM_STATE = 42

# Use a DummyRegressor instead of GBM for very small training sets
MIN_TRAIN_ROWS_FOR_GBM = 25


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def signed_log1p(y: np.ndarray) -> np.ndarray:
    """
    Target transform that also handles negative increments:
    log1p(y) for positive y, -log1p(abs(y)) for negative y.
    """
    y = np.asarray(y, dtype=float)
    return np.sign(y) * np.log1p(np.abs(y))


def inverse_signed_log1p(z: np.ndarray) -> np.ndarray:
    """
    Inverse of signed_log1p.
    """
    z = np.asarray(z, dtype=float)
    return np.sign(z) * np.expm1(np.abs(z))


def make_features(df: pd.DataFrame, min_ay: int, min_cy: int) -> pd.DataFrame:
    """
    Feature matrix of the model.
    Models are fitted per company and line, so company and line are not features.
    """
    X = pd.DataFrame({
        "AY_rel": df["AY"].astype(float) - float(min_ay),
        "DY": df["DY"].astype(float),
        "CY_rel": df["CY"].astype(float) - float(min_cy),
        "log_EP": df["log_EP"].astype(float),
        "earned_premium": df["earned_premium"].astype(float),
    })

    # Replace infinite / missing values
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        med = X[col].median()
        if not np.isfinite(med):
            med = 0.0
        X[col] = X[col].fillna(med)

    return X


def fit_bulk_model(train_df: pd.DataFrame):
    """
    Base model.
    HistGradientBoostingRegressor by default;
    DummyRegressor (median) when the training data are insufficient.
    """
    y_raw = train_df["Y"].astype(float).values
    finite_mask = np.isfinite(y_raw)

    train_df = train_df.loc[finite_mask].copy()
    y_raw = y_raw[finite_mask]

    if len(train_df) == 0:
        return None, None, None, None

    min_ay = int(train_df["AY"].min())
    min_cy = int(train_df["CY"].min())

    X_train = make_features(train_df, min_ay=min_ay, min_cy=min_cy)
    y_train = signed_log1p(y_raw)

    if len(train_df) < MIN_TRAIN_ROWS_FOR_GBM or len(np.unique(y_train)) < 3:
        model = DummyRegressor(strategy="median")
    else:
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=15,
            min_samples_leaf=8,
            l2_regularization=0.05,
            random_state=RANDOM_STATE,
        )

    model.fit(X_train, y_train)

    return model, min_ay, min_cy, len(train_df)


def predict_reserve(model, future_df: pd.DataFrame, min_ay: int, min_cy: int) -> float:
    """
    Predicts the future cells and returns the total reserve.
    """
    if model is None or future_df.empty:
        return np.nan

    X_future = make_features(future_df, min_ay=min_ay, min_cy=min_cy)
    pred_transformed = model.predict(X_future)
    pred_y = inverse_signed_log1p(pred_transformed)

    # Negative predictions are kept as they are.
    return float(np.nansum(pred_y))


def get_company_lob_cells(cells: pd.DataFrame, company, lob: str) -> pd.DataFrame:
    """
    The company column may be read as int or str; normalise it for matching.
    """
    company_str = str(company)
    tmp = cells[
        (cells["company"].astype(str) == company_str)
        & (cells["lob"].astype(str) == str(lob))
    ].copy()
    return tmp


# ============================================================
# 2. MAIN COMPUTATION
# ============================================================

def compute_pipeline_reserves() -> pd.DataFrame:
    if not CELLS_PATH.exists():
        raise FileNotFoundError(f"Not found: {CELLS_PATH}")

    if not ROLLING_PATH.exists():
        raise FileNotFoundError(f"Not found: {ROLLING_PATH}")

    print("=" * 80)
    print("Computing pipeline reserves")
    print("=" * 80)
    print(f"Cells file   : {CELLS_PATH}")
    print(f"Rolling file : {ROLLING_PATH}")
    print(f"Output file  : {OUT_PATH}")
    print("=" * 80)

    cells = pd.read_csv(CELLS_PATH)
    rolling = pd.read_csv(ROLLING_PATH)

    # Fix dtypes
    cells["company"] = cells["company"].astype(str)
    rolling["company"] = rolling["company"].astype(str)

    required_cell_cols = {"company", "lob", "AY", "DY", "CY", "log_EP", "earned_premium", "Y"}
    required_roll_cols = {"company", "lob", "cv", "realized_reserve"}

    missing_cells = required_cell_cols - set(cells.columns)
    missing_roll = required_roll_cols - set(rolling.columns)

    if missing_cells:
        raise ValueError(f"Columns not found in cas_all_cells.csv: {missing_cells}")

    if missing_roll:
        raise ValueError(f"Columns not found in cas_rolling_origin_summary.csv: {missing_roll}")

    records = []

    for _, row in tqdm(rolling.iterrows(), total=len(rolling), desc="Valuation origins"):
        company = str(row["company"])
        lob = str(row["lob"])
        cv = int(row["cv"])

        group = get_company_lob_cells(cells, company=company, lob=lob)

        if group.empty:
            records.append({
                **row.to_dict(),
                "model": "none",
                "pipeline_reserve": np.nan,
                "block_score": np.nan,
                "abs_block_score": np.nan,
                "status": "no_cells_for_company_lob",
            })
            continue

        train_df = group[group["CY"] < cv].copy()
        calib_df = group[group["CY"] == cv].copy()
        future_df = group[group["CY"] > cv].copy()

        if len(train_df) < 5 or len(future_df) == 0:
            records.append({
                **row.to_dict(),
                "model": "none",
                "pipeline_reserve": np.nan,
                "block_score": np.nan,
                "abs_block_score": np.nan,
                "status": "insufficient_train_or_future",
            })
            continue

        try:
            model, min_ay, min_cy, n_train_used = fit_bulk_model(train_df)

            if model is None:
                raise RuntimeError("model_fit_failed")

            pipeline_reserve = predict_reserve(
                model=model,
                future_df=future_df,
                min_ay=min_ay,
                min_cy=min_cy,
            )

            realized_from_summary = float(row["realized_reserve"])
            realized_from_cells = float(future_df["Y"].sum(skipna=True))

            block_score = realized_from_summary - pipeline_reserve

            model_name = type(model).__name__

            records.append({
                **row.to_dict(),
                "model": model_name,
                "n_train_used": n_train_used,
                "n_calib_recomputed": len(calib_df),
                "n_future_recomputed": len(future_df),
                "realized_reserve_from_cells": realized_from_cells,
                "pipeline_reserve": pipeline_reserve,
                "block_score": block_score,
                "abs_block_score": abs(block_score),
                "relative_error": block_score / (abs(realized_from_summary) + 1.0),
                "status": "ok",
            })

        except Exception as e:
            records.append({
                **row.to_dict(),
                "model": "error",
                "pipeline_reserve": np.nan,
                "block_score": np.nan,
                "abs_block_score": np.nan,
                "status": f"error: {str(e)}",
            })

    result = pd.DataFrame(records)

    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    return result


def summarize_results(result: pd.DataFrame) -> pd.DataFrame:
    """
    Short summary by line of business and model.
    """
    ok = result[result["status"] == "ok"].copy()

    if ok.empty:
        summary = pd.DataFrame({"message": ["No successful rows"]})
        summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
        return summary

    summary = (
        ok.groupby(["lob", "model"])
        .agg(
            n_origins=("cv", "count"),
            n_companies=("company", "nunique"),
            mean_realized=("realized_reserve", "mean"),
            mean_pipeline_reserve=("pipeline_reserve", "mean"),
            mean_abs_block_score=("abs_block_score", "mean"),
            median_abs_block_score=("abs_block_score", "median"),
            mean_relative_error=("relative_error", "mean"),
            median_relative_error=("relative_error", "median"),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


# ============================================================
# 3. RUN
# ============================================================

def main():
    warnings.filterwarnings("ignore")

    result = compute_pipeline_reserves()
    summary = summarize_results(result)

    print("\n" + "=" * 80)
    print("TAMAMLANDI")
    print("=" * 80)

    print("\nStatus counts:")
    print(result["status"].value_counts(dropna=False))

    print("\nFirst 10 successful rows:")
    ok = result[result["status"] == "ok"]
    print(
        ok[
            [
                "company",
                "lob",
                "cv",
                "model",
                "realized_reserve",
                "pipeline_reserve",
                "block_score",
                "abs_block_score",
            ]
        ].head(10)
    )

    print("\nSummary:")
    print(summary.head(20))

    print("\nFiles written:")
    print(f"1) {OUT_PATH}")
    print(f"2) {SUMMARY_PATH}")

    print("\nNext: python scripts/cas_block_conformal.py")


if __name__ == "__main__":
    main()