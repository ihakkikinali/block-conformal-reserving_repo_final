# cas_prepare.py
# Prepares the CAS Loss Reserve Database for the analysis.
#
# Input : data/raw/<lob>.csv  (see scripts/download_cas_data.py)
# Output: data/processed/cas_all_cells.csv
#         data/processed/cas_quality_report.csv
#         data/processed/cas_triangle_summary.csv
#         data/processed/cas_rolling_origin_summary.csv
#
# Usage (from the repository root):
#     python scripts/cas_prepare.py

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# 0. SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Policy for negative incremental losses:
# "keep"      : keep them unchanged (used in the article).
# "clip_zero" : set negative increments to 0.
NEGATIVE_INCREMENTAL_POLICY = "keep"

# Number of past valuation origins in the rolling-origin protocol
ROLLING_HORIZON = 5
MIN_TRAIN_DIAG = 4


CAS_LINES = {
    "comauto": "Commercial Auto",
    "medmal": "Medical Malpractice",
    "othliab": "Other Liability",
    "ppauto": "Private Passenger Auto",
    "prodliab": "Products Liability",
    "wkcomp": "Workers Compensation",
}

# Line-of-business column suffixes in the CAS files
LOB_SUFFIX = {
    "ppauto": "B",
    "comauto": "C",
    "wkcomp": "D",
    "medmal": "F2",
    "othliab": "H1",
    "prodliab": "R1",
}


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def normalize_colname(x: str) -> str:
    """Normalises a column name to lower-case alphanumerics."""
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z0-9]+", "", x)
    return x


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Reads a CSV file, trying several encodings."""
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1254"]
    last_err = None

    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Could not read CSV: {path}\nLast error: {last_err}")


def build_colmap(df: pd.DataFrame) -> dict[str, str]:
    """
    Map from normalised column name to the actual column name.
    Example: 'CumPaidLoss_H1' -> 'cumpaidlossh1'
    """
    return {normalize_colname(c): c for c in df.columns}


def find_column(
    df: pd.DataFrame,
    exact_candidates: list[str] | None = None,
    contains_candidates: list[str] | None = None,
    required: bool = True,
    label: str = "column",
) -> Optional[str]:
    """
    Finds a column by candidate names.
    Tries an exact normalised match first, then a substring match.
    """
    exact_candidates = exact_candidates or []
    contains_candidates = contains_candidates or []

    colmap = build_colmap(df)

    # Exact candidates
    for cand in exact_candidates:
        key = normalize_colname(cand)
        if key in colmap:
            return colmap[key]

    # Substring candidates
    for key, original in colmap.items():
        for cand in contains_candidates:
            if normalize_colname(cand) in key:
                return original

    if required:
        raise KeyError(
            f"Required column not found: {label}\n"
            f"Aranan exact: {exact_candidates}\n"
            f"Aranan contains: {contains_candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def find_lob_file(raw_dir: Path, lob: str) -> Optional[Path]:
    """
    Locates the file of a line of business under data/raw.
    Supported file names:
    - comauto.csv
    - comauto_pos_98-07.csv
    - ppauto_pos98-07 (1).csv
    vb.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data folder not found: {raw_dir}")

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}.")

    # Exact file name first
    exact = raw_dir / f"{lob}.csv"
    if exact.exists():
        return exact

    # Then any file whose name contains the line code
    lob_lower = lob.lower()
    matches = [p for p in csv_files if lob_lower in p.name.lower()]
    if matches:
        return matches[0]

    return None


def convert_dev_to_annual(dev_values: pd.Series) -> pd.Series:
    """
    Converts development lags 12, 24, ..., 120 to 1, 2, ..., 10.
    Lags already given as 1, 2, ..., 10 are left unchanged.
    """
    vals = pd.to_numeric(dev_values, errors="coerce")

    finite_vals = vals.dropna()
    if finite_vals.empty:
        return vals

    max_val = finite_vals.max()

    # In the CAS files DevelopmentLag may be coded as 12, 24, ...
    if max_val > 20:
        converted = vals / 12.0
        if np.allclose(converted.dropna(), np.round(converted.dropna())):
            return converted.round().astype("Int64")

    return vals.round().astype("Int64")


def safe_numeric(s: pd.Series) -> pd.Series:
    """Converts a column to numeric."""
    return pd.to_numeric(s, errors="coerce")


# ============================================================
# 2. TRIANGLE OBJECT
# ============================================================

@dataclass
class Triangle:
    """Loss triangle for one company and one line of business."""

    company_id: str
    company_name: str
    lob: str
    lob_name: str
    accident_years: np.ndarray
    dev_years: np.ndarray
    cum_paid: np.ndarray
    incr_paid: np.ndarray
    earned_premium: np.ndarray
    final_calendar_year: int

    @property
    def A(self) -> int:
        return len(self.accident_years)

    @property
    def D(self) -> int:
        return len(self.dev_years)

    def observed_mask(self, cv: Optional[int] = None) -> np.ndarray:
        """
        Mask of cells observed up to valuation year cv.
        Calendar year = AY + DY - 1.
        """
        if cv is None:
            cv = self.final_calendar_year

        mask = np.zeros((self.A, self.D), dtype=bool)

        for i, ay in enumerate(self.accident_years):
            for j, dy in enumerate(self.dev_years):
                cy = int(ay) + int(dy) - 1
                if cy <= cv and np.isfinite(self.incr_paid[i, j]):
                    mask[i, j] = True

        return mask

    def get_feature_matrix(self, cv: Optional[int] = None) -> pd.DataFrame:
        """
        Builds the feature vector of each observed cell.
        """
        mask = self.observed_mask(cv)
        rows = []

        for i, ay in enumerate(self.accident_years):
            for j, dy in enumerate(self.dev_years):
                if not mask[i, j]:
                    continue

                y = self.incr_paid[i, j]
                cum_y = self.cum_paid[i, j]

                if not np.isfinite(y):
                    continue

                cy = int(ay) + int(dy) - 1
                ep = self.earned_premium[i] if i < len(self.earned_premium) else np.nan

                rows.append({
                    "company": self.company_id,
                    "company_name": self.company_name,
                    "lob": self.lob,
                    "lob_name": self.lob_name,
                    "AY": int(ay),
                    "DY": int(dy),
                    "CY": int(cy),
                    "log_EP": np.log(float(ep) + 1.0) if np.isfinite(ep) else np.nan,
                    "earned_premium": ep,
                    "Y": y,
                    "cum_Y": cum_y,
                })

        return pd.DataFrame(rows)


# ============================================================
# 3. CAS DATA LOADING
# ============================================================

def load_cas_database(data_dir: Path, lob: str) -> list[Triangle]:
    """
    Loads the CAS CSV file of one line of business and returns one triangle per company.
    """
    filepath = find_lob_file(data_dir, lob)
    if filepath is None:
        warnings.warn(f"No CSV file found for {lob}. Skipping.")
        return []

    print(f"[OK] {lob} file found: {filepath.name}")

    df = read_csv_safely(filepath)

    suffix = LOB_SUFFIX.get(lob, "")

    # Locate columns
    grcode_col = find_column(
        df,
        exact_candidates=["GRCODE", "GR_CODE", "groupcode"],
        contains_candidates=["grcode"],
        label="GRCODE",
    )

    grname_col = find_column(
        df,
        exact_candidates=["GRNAME", "GR_NAME", "groupname"],
        contains_candidates=["grname"],
        required=False,
        label="GRNAME",
    )

    ay_col = find_column(
        df,
        exact_candidates=["AccidentYear", "Accident_Year", "AY"],
        contains_candidates=["accidentyear"],
        label="AccidentYear",
    )

    # Prefer DevelopmentLag; otherwise use DevelopmentYear
    dev_col = find_column(
        df,
        exact_candidates=["DevelopmentLag", "Development_Lag", "DevelopmentYear", "Development_Year", "DY"],
        contains_candidates=["developmentlag", "developmentyear"],
        label="DevelopmentLag/DevelopmentYear",
    )

    # CumPaidLoss may appear with or without the line suffix
    cum_col = find_column(
        df,
        exact_candidates=[
            f"CumPaidLoss_{suffix}",
            f"CumPaidLoss{suffix}",
            "CumPaidLoss",
            "CumulativePaidLoss",
            "PaidLoss",
        ],
        contains_candidates=[
            f"cumpaidloss{suffix}",
            "cumpaidloss",
            "cumulativepaidloss",
        ],
        label="CumPaidLoss",
    )

    # Earned premium: try Net first, then DIR
    ep_col = find_column(
        df,
        exact_candidates=[
            f"EarnedPremNet_{suffix}",
            f"EarnedPremNet{suffix}",
            f"EarnedPremDIR_{suffix}",
            f"EarnedPremDIR{suffix}",
            "EarnedPremNet",
            "EarnedPremDIR",
            "EarnedPremium",
        ],
        contains_candidates=[
            f"earnedpremnet{suffix}",
            f"earnedpremdir{suffix}",
            "earnedpremnet",
            "earnedpremdir",
            "earnedpremium",
        ],
        required=False,
        label="EarnedPremium",
    )

    # Normalise the core columns
    work = pd.DataFrame()
    work["GRCODE"] = df[grcode_col].astype(str)
    work["GRNAME"] = df[grname_col].astype(str) if grname_col else work["GRCODE"]
    work["AccidentYear"] = safe_numeric(df[ay_col]).astype("Int64")
    work["DevelopmentYear"] = convert_dev_to_annual(df[dev_col])
    work["CumPaidLoss"] = safe_numeric(df[cum_col])
    work["EarnedPremium"] = safe_numeric(df[ep_col]) if ep_col else np.nan

    work = work.dropna(subset=["GRCODE", "AccidentYear", "DevelopmentYear"])
    work["AccidentYear"] = work["AccidentYear"].astype(int)
    work["DevelopmentYear"] = work["DevelopmentYear"].astype(int)

    triangles: list[Triangle] = []

    for grcode, grp in work.groupby("GRCODE"):
        grp = grp.sort_values(["AccidentYear", "DevelopmentYear"]).copy()

        company_name = str(grp["GRNAME"].dropna().iloc[0]) if grp["GRNAME"].notna().any() else str(grcode)

        accident_years = np.array(sorted(grp["AccidentYear"].unique()), dtype=int)
        dev_years = np.array(sorted(grp["DevelopmentYear"].unique()), dtype=int)

        A, D = len(accident_years), len(dev_years)

        ay_idx = {ay: i for i, ay in enumerate(accident_years)}
        dy_idx = {dy: j for j, dy in enumerate(dev_years)}

        cum_paid = np.full((A, D), np.nan)
        ep_by_ay = np.full(A, np.nan)

        for _, row in grp.iterrows():
            i = ay_idx[int(row["AccidentYear"])]
            j = dy_idx[int(row["DevelopmentYear"])]

            cum_paid[i, j] = row["CumPaidLoss"]

            if np.isfinite(row["EarnedPremium"]):
                ep_by_ay[i] = row["EarnedPremium"]

        # Fill missing premium with the accident-year median, then the overall median
        if np.all(~np.isfinite(ep_by_ay)):
            ep_by_ay = np.ones(A)
        else:
            med_ep = np.nanmedian(ep_by_ay)
            ep_by_ay = np.where(np.isfinite(ep_by_ay), ep_by_ay, med_ep)

        # Incremental paid loss is derived from cumulative paid loss
        incr_paid = np.full_like(cum_paid, np.nan, dtype=float)

        for i in range(A):
            row = cum_paid[i, :]
            for j in range(D):
                if not np.isfinite(row[j]):
                    incr_paid[i, j] = np.nan
                elif j == 0:
                    incr_paid[i, j] = row[j]
                else:
                    if np.isfinite(row[j - 1]):
                        incr_paid[i, j] = row[j] - row[j - 1]
                    else:
                        incr_paid[i, j] = np.nan

        if NEGATIVE_INCREMENTAL_POLICY == "clip_zero":
            incr_paid = np.where(np.isfinite(incr_paid), np.maximum(incr_paid, 0), np.nan)

        final_calendar_year = int(np.nanmax(accident_years) + np.nanmax(dev_years) - 1)

        triangles.append(
            Triangle(
                company_id=str(grcode),
                company_name=company_name,
                lob=lob,
                lob_name=CAS_LINES[lob],
                accident_years=accident_years,
                dev_years=dev_years,
                cum_paid=cum_paid,
                incr_paid=incr_paid,
                earned_premium=ep_by_ay,
                final_calendar_year=final_calendar_year,
            )
        )

    return triangles


def load_all_lines(data_dir: Path) -> dict[str, list[Triangle]]:
    """Loads all line-of-business files."""
    all_data = {}
    for lob in CAS_LINES:
        all_data[lob] = load_cas_database(data_dir, lob)
    return all_data


# ============================================================
# 4. DATA QUALITY CHECKS
# ============================================================

def _hill_estimator(y: np.ndarray, k: int = 10) -> float:
    """
    Simple Hill estimator.
    Quick tail-heaviness indicator.
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    y = y[y > 0]

    if len(y) < k + 1:
        return np.nan

    y_sorted = np.sort(y)[::-1]

    if y_sorted[k] <= 0:
        return np.nan

    return 1.0 / np.mean(np.log(y_sorted[:k] / y_sorted[k]))


def run_quality_checks(triangles: list[Triangle]) -> pd.DataFrame:
    """
    Computes quality metrics for each triangle.
    """
    records = []

    for t in triangles:
        mask = t.observed_mask()
        y = t.incr_paid[mask]
        y = y[np.isfinite(y)]

        cum_last = t.cum_paid[:, -1]
        ep = t.earned_premium

        max_cum_lr = np.nan
        if len(cum_last) == len(ep):
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = cum_last / (ep + 1.0)
                max_cum_lr = np.nanmax(lr)

        records.append({
            "company": t.company_id,
            "company_name": t.company_name,
            "lob": t.lob,
            "lob_name": t.lob_name,
            "A": t.A,
            "D": t.D,
            "n_cells": int(mask.sum()),
            "n_finite_y": int(len(y)),
            "pct_zero": float(np.mean(y == 0)) if len(y) else np.nan,
            "pct_negative": float(np.mean(y < 0)) if len(y) else np.nan,
            "pct_missing_in_triangle": float(np.mean(~np.isfinite(t.incr_paid[mask]))) if mask.sum() else np.nan,
            "max_cum_LR": max_cum_lr,
            "tail_index_est": _hill_estimator(y[y > 0]),
            "min_AY": int(np.min(t.accident_years)),
            "max_AY": int(np.max(t.accident_years)),
            "min_DY": int(np.min(t.dev_years)),
            "max_DY": int(np.max(t.dev_years)),
            "final_calendar_year": int(t.final_calendar_year),
        })

    return pd.DataFrame(records)


def filter_triangles(
    triangles: list[Triangle],
    min_cells: int = 30,
    max_zero_pct: float = 0.80,
    max_missing_pct: float = 0.30,
) -> list[Triangle]:
    """
    Simple quality filter.
    Note: only light filtering is applied to the CAS data.
    """
    if not triangles:
        return []

    qc = run_quality_checks(triangles)

    valid_ids = qc[
        (qc["n_cells"] >= min_cells)
        & (qc["pct_zero"].fillna(1.0) <= max_zero_pct)
        & (qc["pct_missing_in_triangle"].fillna(1.0) <= max_missing_pct)
    ]["company"].tolist()

    return [t for t in triangles if t.company_id in valid_ids]


# ============================================================
# 5. ROLLING-ORIGIN SPLITS
# ============================================================

@dataclass
class ValuationOriginSplit:
    """
    Train/calibration/test split for one valuation origin.
    """
    company: str
    lob: str
    cv: int
    train_df: pd.DataFrame
    calib_df: pd.DataFrame
    future_df: pd.DataFrame
    realized_reserve: float
    pipeline_reserve: float = np.nan


def make_rolling_origin_splits(
    triangle: Triangle,
    horizon: int = 5,
    min_train_diag: int = 4,
) -> list[ValuationOriginSplit]:
    """
    Rolling valuation-origin splits.

    Train: CY < cv
    Calibration: CY == cv
    Future/test reserve: CY > cv
    """
    feat_full = triangle.get_feature_matrix(cv=triangle.final_calendar_year)

    if feat_full.empty:
        return []

    min_cv = int(feat_full["CY"].min() + min_train_diag)
    max_cv = int(feat_full["CY"].max())

    candidate_cvs = list(range(max(min_cv, max_cv - horizon), max_cv))

    splits: list[ValuationOriginSplit] = []

    for cv in candidate_cvs:
        train_df = feat_full[feat_full["CY"] < cv].copy()
        calib_df = feat_full[feat_full["CY"] == cv].copy()
        future_df = feat_full[feat_full["CY"] > cv].copy()

        if len(train_df) < 10 or len(calib_df) == 0 or len(future_df) == 0:
            continue

        realized = float(future_df["Y"].sum(skipna=True))

        splits.append(
            ValuationOriginSplit(
                company=triangle.company_id,
                lob=triangle.lob,
                cv=int(cv),
                train_df=train_df,
                calib_df=calib_df,
                future_df=future_df,
                realized_reserve=realized,
                pipeline_reserve=np.nan,
            )
        )

    return splits


# ============================================================
# 6. OUTPUTS
# ============================================================

def export_all_cells(all_triangles: dict[str, list[Triangle]]) -> pd.DataFrame:
    """
    Writes all company-line cells to a single CSV file.
    """
    frames = []

    for lob, triangles in all_triangles.items():
        for t in triangles:
            df = t.get_feature_matrix(cv=t.final_calendar_year)
            if not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    cells = pd.concat(frames, ignore_index=True)
    out_path = PROCESSED_DIR / "cas_all_cells.csv"
    cells.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[YAZILDI] {out_path}")

    return cells


def export_quality_report(all_triangles: dict[str, list[Triangle]]) -> pd.DataFrame:
    """
    Writes the quality report for all lines.
    """
    frames = []

    for lob, triangles in all_triangles.items():
        if triangles:
            frames.append(run_quality_checks(triangles))

    if not frames:
        return pd.DataFrame()

    qc = pd.concat(frames, ignore_index=True)
    out_path = PROCESSED_DIR / "cas_quality_report.csv"
    qc.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[YAZILDI] {out_path}")

    return qc


def export_rolling_origin_summary(all_triangles: dict[str, list[Triangle]]) -> pd.DataFrame:
    """
    Writes the rolling-origin split summary.
    """
    records = []

    for lob, triangles in all_triangles.items():
        for t in triangles:
            splits = make_rolling_origin_splits(
                t,
                horizon=ROLLING_HORIZON,
                min_train_diag=MIN_TRAIN_DIAG,
            )

            for sp in splits:
                records.append({
                    "company": sp.company,
                    "company_name": t.company_name,
                    "lob": sp.lob,
                    "lob_name": t.lob_name,
                    "cv": sp.cv,
                    "n_train": len(sp.train_df),
                    "n_calib": len(sp.calib_df),
                    "n_future": len(sp.future_df),
                    "realized_reserve": sp.realized_reserve,
                    "train_min_CY": int(sp.train_df["CY"].min()) if len(sp.train_df) else np.nan,
                    "train_max_CY": int(sp.train_df["CY"].max()) if len(sp.train_df) else np.nan,
                    "calib_CY": int(sp.calib_df["CY"].iloc[0]) if len(sp.calib_df) else np.nan,
                    "future_min_CY": int(sp.future_df["CY"].min()) if len(sp.future_df) else np.nan,
                    "future_max_CY": int(sp.future_df["CY"].max()) if len(sp.future_df) else np.nan,
                })

    summary = pd.DataFrame(records)
    out_path = PROCESSED_DIR / "cas_rolling_origin_summary.csv"
    summary.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[YAZILDI] {out_path}")

    return summary


def export_triangle_summary(all_triangles: dict[str, list[Triangle]]) -> pd.DataFrame:
    """
    Company-line triangle summary table.
    """
    records = []

    for lob, triangles in all_triangles.items():
        for t in triangles:
            records.append({
                "company": t.company_id,
                "company_name": t.company_name,
                "lob": t.lob,
                "lob_name": t.lob_name,
                "A": t.A,
                "D": t.D,
                "min_AY": int(np.min(t.accident_years)),
                "max_AY": int(np.max(t.accident_years)),
                "min_DY": int(np.min(t.dev_years)),
                "max_DY": int(np.max(t.dev_years)),
                "final_calendar_year": int(t.final_calendar_year),
                "n_finite_incremental": int(np.isfinite(t.incr_paid).sum()),
                "n_negative_incremental": int(np.sum(t.incr_paid[np.isfinite(t.incr_paid)] < 0)),
                "total_paid_incremental": float(np.nansum(t.incr_paid)),
                "total_cum_last": float(np.nansum(t.cum_paid[:, -1])),
            })

    df = pd.DataFrame(records)
    out_path = PROCESSED_DIR / "cas_triangle_summary.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[YAZILDI] {out_path}")

    return df


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:
    print("=" * 70)
    print("CAS Loss Reserve Database preparation")
    print("=" * 70)
    print(f"BASE_DIR      : {BASE_DIR}")
    print(f"RAW_DIR       : {RAW_DIR}")
    print(f"PROCESSED_DIR : {PROCESSED_DIR}")
    print(f"NEGATIVE_INCREMENTAL_POLICY: {NEGATIVE_INCREMENTAL_POLICY}")
    print("=" * 70)

    if not RAW_DIR.exists():
        print(f"[ERROR] Raw data folder not found: {RAW_DIR}")
        print("Run scripts/download_cas_data.py first.")
        sys.exit(1)

    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        print(f"[ERROR] No CSV files found in {RAW_DIR}.")
        sys.exit(1)

    print("\nCSV files found:")
    for p in csv_files:
        print(f" - {p.name}")

    print("\nLoading line-of-business files...\n")
    all_triangles = load_all_lines(RAW_DIR)

    total_triangles = sum(len(v) for v in all_triangles.values())
    print("\n" + "=" * 70)
    print("Loading summary")
    print("=" * 70)
    for lob, triangles in all_triangles.items():
        print(f"{lob:10s}: {len(triangles):4d} triangle")

    print(f"\nTotal number of triangles: {total_triangles}")

    if total_triangles == 0:
        print("[ERROR] No triangles loaded. Check file names and columns.")
        sys.exit(1)

    print("\nWriting outputs...\n")

    triangle_summary = export_triangle_summary(all_triangles)
    quality_report = export_quality_report(all_triangles)
    all_cells = export_all_cells(all_triangles)
    rolling_summary = export_rolling_origin_summary(all_triangles)

    print("\n" + "=" * 70)
    print("Quick check")
    print("=" * 70)

    print("\nTriangle summary, first 5 rows:")
    print(triangle_summary.head())

    print("\nQuality report, first 5 rows:")
    print(quality_report.head())

    print("\nAll cells, first 5 rows:")
    print(all_cells.head())

    print("\nRolling-origin summary, first 5 rows:")
    print(rolling_summary.head())

    print("\n" + "=" * 70)
    print("TAMAMLANDI")
    print("=" * 70)
    print("Files written:")
    print(f"1) {PROCESSED_DIR / 'cas_triangle_summary.csv'}")
    print(f"2) {PROCESSED_DIR / 'cas_quality_report.csv'}")
    print(f"3) {PROCESSED_DIR / 'cas_all_cells.csv'}")
    print(f"4) {PROCESSED_DIR / 'cas_rolling_origin_summary.csv'}")



if __name__ == "__main__":
    main()