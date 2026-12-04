# cas_block_conformal.py
# Block-conformal intervals and coverage from the block scores in
# results/cas/cas_pipeline_reserve_results.csv (late-stage protocol).
#
# Usage (from the repository root):
#     python scripts/cas_block_conformal.py

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 0. SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "results" / "cas" / "cas_pipeline_reserve_results.csv"
OUT_DIR = BASE_DIR / "results" / "cas"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_RESULTS = OUT_DIR / "cas_block_conformal_results.csv"
OUT_SUMMARY = OUT_DIR / "cas_block_conformal_summary.csv"
OUT_BY_LOB = OUT_DIR / "cas_block_conformal_by_lob.csv"
OUT_SMALL_K = OUT_DIR / "cas_block_conformal_small_k_table.csv"

# 0.20 = 80%, 0.10 = 90%, 0.05 = 95%, 0.01 = 99%, 0.005 = 99.5%
ALPHA_LIST = [0.20, 0.10, 0.05, 0.01, 0.005]

# Minimum number of past block scores for a test origin.
# With a rolling horizon of 5, K is at most 4.
MIN_CALIB_BLOCKS = 2

# Decay of the weights in the weighted empirical variant
WEIGHT_DECAY = 0.35


# ============================================================
# 1. CONFORMAL HELPER FUNCTIONS
# ============================================================

def minimum_k_required(alpha: float) -> int:
    """
    Minimum K for the exact split-conformal quantile to be finite.

    q = order statistic rank ceil((K+1)(1-alpha)).
    The quantile is finite iff rank <= K.

    95%: K >= 19
    99%: K >= 99
    99.5%: K >= 199
    """
    k = 1
    while True:
        rank = int(np.ceil((k + 1) * (1.0 - alpha)))
        if rank <= k:
            return k
        k += 1


def exact_conformal_q_abs(scores_abs: np.ndarray, alpha: float) -> float:
    """
    Exact finite-sample conformal quantile.

    Returns q = inf when K is too small (finite-sample granularity).
    """
    scores_abs = np.asarray(scores_abs, dtype=float)
    scores_abs = scores_abs[np.isfinite(scores_abs)]

    k = len(scores_abs)
    if k == 0:
        return np.inf

    rank = int(np.ceil((k + 1) * (1.0 - alpha)))

    if rank > k:
        return np.inf

    sorted_scores = np.sort(scores_abs)
    return float(sorted_scores[rank - 1])


def empirical_q_abs(scores_abs: np.ndarray, alpha: float) -> float:
    """
    Finite empirical quantile.
    No finite-sample guarantee; always finite, also for small K.
    """
    scores_abs = np.asarray(scores_abs, dtype=float)
    scores_abs = scores_abs[np.isfinite(scores_abs)]

    if len(scores_abs) == 0:
        return np.inf

    q_level = 1.0 - alpha

    try:
        return float(np.quantile(scores_abs, q_level, method="higher"))
    except TypeError:
        return float(np.quantile(scores_abs, q_level, interpolation="higher"))


def weighted_empirical_q_abs(scores_abs: np.ndarray, alpha: float, decay: float = 0.35) -> float:
    """
    Weighted empirical quantile with more weight on recent origins.
    Robustness variant without a finite-sample guarantee.
    """
    scores_abs = np.asarray(scores_abs, dtype=float)
    scores_abs = scores_abs[np.isfinite(scores_abs)]

    k = len(scores_abs)
    if k == 0:
        return np.inf

    # Lower weight on older scores, higher weight on recent scores
    weights = np.exp(decay * np.arange(k))
    weights = weights / weights.sum()

    order = np.argsort(scores_abs)
    sorted_scores = scores_abs[order]
    sorted_weights = weights[order]

    cum_weights = np.cumsum(sorted_weights)
    target = 1.0 - alpha

    idx = np.searchsorted(cum_weights, target, side="left")
    idx = min(idx, k - 1)

    return float(sorted_scores[idx])


def make_interval(pipeline_reserve: float, q: float) -> tuple[float, float, float]:
    """
    Symmetric block-conformal interval:
    [pipeline_reserve - q, pipeline_reserve + q]
    """
    if not np.isfinite(q):
        return -np.inf, np.inf, np.inf

    lower = pipeline_reserve - q
    upper = pipeline_reserve + q
    width = upper - lower
    return float(lower), float(upper), float(width)


# ============================================================
# 2. SMALL-K TABLE
# ============================================================

def make_small_k_table() -> pd.DataFrame:
    records = []

    k_grid = [1, 2, 3, 4, 5, 10, 19, 20, 50, 99, 100, 199, 200]

    for alpha in ALPHA_LIST:
        min_k = minimum_k_required(alpha)
        for k in k_grid:
            rank = int(np.ceil((k + 1) * (1.0 - alpha)))
            finite = rank <= k

            records.append({
                "alpha": alpha,
                "nominal_coverage": 1.0 - alpha,
                "nominal_coverage_percent": 100.0 * (1.0 - alpha),
                "K": k,
                "rank_needed": rank,
                "finite_exact_interval_possible": finite,
                "minimum_K_required": min_k,
            })

    return pd.DataFrame(records)


# ============================================================
# 3. BLOCK-CONFORMAL CALIBRATION
# ============================================================

def run_block_conformal() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required_cols = {
        "company",
        "lob",
        "cv",
        "realized_reserve",
        "pipeline_reserve",
        "block_score",
        "abs_block_score",
        "status",
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Columns not found in the input file: {missing}")

    df = df[df["status"] == "ok"].copy()

    df["company"] = df["company"].astype(str)
    df["lob"] = df["lob"].astype(str)
    df["cv"] = df["cv"].astype(int)

    df = df.sort_values(["company", "lob", "cv"]).reset_index(drop=True)

    records = []

    groups = list(df.groupby(["company", "lob"], sort=False))

    for (company, lob), g in tqdm(groups, desc="Company-LoB groups"):
        g = g.sort_values("cv").reset_index(drop=True)

        if len(g) <= MIN_CALIB_BLOCKS:
            continue

        # Within each group, earlier origins are calibration and the current origin is the test
        for test_idx in range(MIN_CALIB_BLOCKS, len(g)):
            calib = g.iloc[:test_idx].copy()
            test = g.iloc[test_idx].copy()

            scores_abs = calib["abs_block_score"].astype(float).values

            realized = float(test["realized_reserve"])
            pipeline = float(test["pipeline_reserve"])
            cv = int(test["cv"])

            for alpha in ALPHA_LIST:
                q_exact = exact_conformal_q_abs(scores_abs, alpha)
                q_emp = empirical_q_abs(scores_abs, alpha)
                q_weighted = weighted_empirical_q_abs(scores_abs, alpha, decay=WEIGHT_DECAY)

                methods = {
                    "exact_block_conformal": q_exact,
                    "empirical_block": q_emp,
                    "weighted_empirical_block": q_weighted,
                }

                for method, q in methods.items():
                    lower, upper, width = make_interval(pipeline, q)
                    covered = int(lower <= realized <= upper)

                    records.append({
                        "company": company,
                        "company_name": test.get("company_name", ""),
                        "lob": lob,
                        "lob_name": test.get("lob_name", ""),
                        "cv": cv,
                        "alpha": alpha,
                        "nominal_coverage": 1.0 - alpha,
                        "method": method,
                        "K_calib": len(scores_abs),
                        "minimum_K_required_exact": minimum_k_required(alpha),
                        "exact_interval_finite_possible": bool(len(scores_abs) >= minimum_k_required(alpha)),
                        "realized_reserve": realized,
                        "pipeline_reserve": pipeline,
                        "test_block_score": float(test["block_score"]),
                        "test_abs_block_score": float(test["abs_block_score"]),
                        "q_hat": q,
                        "lower": lower,
                        "upper": upper,
                        "width": width,
                        "covered": covered,
                        "finite_interval": int(np.isfinite(width)),
                    })

    result = pd.DataFrame(records)
    return result


# ============================================================
# 4. SUMMARY TABLES
# ============================================================

def summarize_overall(result: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (method, alpha), g in result.groupby(["method", "alpha"]):
        nominal = 1.0 - alpha

        finite_g = g[g["finite_interval"] == 1].copy()

        coverage_all = g["covered"].mean() if len(g) else np.nan
        finite_rate = g["finite_interval"].mean() if len(g) else np.nan

        if len(finite_g):
            coverage_finite = finite_g["covered"].mean()
            mean_width = finite_g["width"].mean()
            median_width = finite_g["width"].median()
        else:
            coverage_finite = np.nan
            mean_width = np.nan
            median_width = np.nan

        rows.append({
            "method": method,
            "alpha": alpha,
            "nominal_coverage": nominal,
            "n_tests": len(g),
            "finite_interval_rate": finite_rate,
            "coverage_all": coverage_all,
            "coverage_finite_only": coverage_finite,
            "coverage_error_pp_all": 100.0 * abs(coverage_all - nominal) if np.isfinite(coverage_all) else np.nan,
            "coverage_error_pp_finite": 100.0 * abs(coverage_finite - nominal) if np.isfinite(coverage_finite) else np.nan,
            "mean_width_finite": mean_width,
            "median_width_finite": median_width,
            "mean_K_calib": g["K_calib"].mean(),
            "min_K_calib": g["K_calib"].min(),
            "max_K_calib": g["K_calib"].max(),
            "minimum_K_required_exact": g["minimum_K_required_exact"].iloc[0],
        })

    return pd.DataFrame(rows).sort_values(["alpha", "method"])


def summarize_by_lob(result: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (lob, method, alpha), g in result.groupby(["lob", "method", "alpha"]):
        nominal = 1.0 - alpha
        finite_g = g[g["finite_interval"] == 1].copy()

        coverage_all = g["covered"].mean() if len(g) else np.nan
        finite_rate = g["finite_interval"].mean() if len(g) else np.nan

        if len(finite_g):
            coverage_finite = finite_g["covered"].mean()
            mean_width = finite_g["width"].mean()
            median_width = finite_g["width"].median()
        else:
            coverage_finite = np.nan
            mean_width = np.nan
            median_width = np.nan

        rows.append({
            "lob": lob,
            "method": method,
            "alpha": alpha,
            "nominal_coverage": nominal,
            "n_tests": len(g),
            "finite_interval_rate": finite_rate,
            "coverage_all": coverage_all,
            "coverage_finite_only": coverage_finite,
            "coverage_error_pp_all": 100.0 * abs(coverage_all - nominal) if np.isfinite(coverage_all) else np.nan,
            "coverage_error_pp_finite": 100.0 * abs(coverage_finite - nominal) if np.isfinite(coverage_finite) else np.nan,
            "mean_width_finite": mean_width,
            "median_width_finite": median_width,
            "mean_K_calib": g["K_calib"].mean(),
        })

    return pd.DataFrame(rows).sort_values(["alpha", "lob", "method"])


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("=" * 80)
    print("Block-conformal analysis")
    print("=" * 80)
    print(f"Girdi : {INPUT_PATH}")
    print(f"Output: {OUT_DIR}")
    print("=" * 80)

    small_k = make_small_k_table()
    small_k.to_csv(OUT_SMALL_K, index=False, encoding="utf-8-sig")

    result = run_block_conformal()
    result.to_csv(OUT_RESULTS, index=False, encoding="utf-8-sig")

    summary = summarize_overall(result)
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    by_lob = summarize_by_lob(result)
    by_lob.to_csv(OUT_BY_LOB, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("TAMAMLANDI")
    print("=" * 80)

    print("\nSmall-K table:")
    print(
        small_k[
            small_k["K"].isin([4, 5, 19, 99, 199])
        ][
            [
                "alpha",
                "nominal_coverage_percent",
                "K",
                "finite_exact_interval_possible",
                "minimum_K_required",
            ]
        ].head(30)
    )

    print("\nOverall summary:")
    print(summary)

    print("\nSummary by line of business, first 20 rows:")
    print(by_lob.head(20))

    print("\nFiles written:")
    print(f"1) {OUT_RESULTS}")
    print(f"2) {OUT_SUMMARY}")
    print(f"3) {OUT_BY_LOB}")
    print(f"4) {OUT_SMALL_K}")

    print("\nNote: with a rolling horizon of 5, test origins have K = 2-4 calibration")
    print("blocks, so exact block-conformal intervals at 90% and above are infinite")
    print("(Corollary 3.2 of the article).")


if __name__ == "__main__":
    main()