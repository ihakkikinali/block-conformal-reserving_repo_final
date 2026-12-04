"""Monte Carlo study for valuation-origin block conformal calibration.

The data-generating process is deliberately defined at the future-cell level.
At valuation origin t, cell errors are

    E[t,j] = sqrt(rho) * G[t] + sqrt(1-rho) * eps[t,j],

where all Gaussian factors are independent across valuation origins.  The
aggregate reserve error is S[t] = sum_j E[t,j].  This yields continuous cell
errors, exchangeable aggregate block scores across origins, and an exact
aggregate variance n * (1 + (n-1) * rho).

The script reproduces the simulation tables and the controlled-simulation
figure (Figure 3) of the article. Outputs are written to
simulation/results/ and simulation/figures/.

The dependence table also reports Monte Carlo standard errors and the
theoretical exact coverage r/(K+1), where r = ceil((K+1)(1-alpha)).  A confirmatory run with 10^6
replications per configuration is drawn from an independent random stream
(CONFIRM_SEED) *after* the original experiments, so the original tabulated
outputs are reproduced bit-for-bit.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


SEED = 2495
REPLICATIONS = 50_000
K = 39
ALPHA = 0.05
N_CELLS = (5, 20, 50)
RHO_VALUES = (0.0, 0.1, 0.3)
SCALE_MULTIPLIERS = (1.0, 1.10, 1.25, 1.50)
CONFIRM_SEED = 24951
CONFIRM_REPLICATIONS = 1_000_000
CONFIRM_CHUNK = 100_000


def exact_half_width(calibration_scores: np.ndarray, alpha: float) -> np.ndarray:
    """Finite-sample conformal half-width with the +infinity correction."""
    k = calibration_scores.shape[1]
    rank = math.ceil((k + 1) * (1 - alpha))
    if rank > k:
        return np.full(calibration_scores.shape[0], np.inf)
    return np.partition(np.abs(calibration_scores), rank - 1, axis=1)[:, rank - 1]


def empirical_half_width(calibration_scores: np.ndarray, alpha: float) -> np.ndarray:
    """Uncorrected empirical half-width used only for the small-K contrast."""
    k = calibration_scores.shape[1]
    rank = math.ceil(k * (1 - alpha))
    return np.partition(np.abs(calibration_scores), rank - 1, axis=1)[:, rank - 1]


def exact_theoretical_coverage(k: int, alpha: float) -> float:
    """Exact marginal coverage r/(K+1) for exchangeable continuous scores."""
    rank = math.ceil((k + 1) * (1 - alpha))
    return min(rank, k + 1) / (k + 1)


def mc_se(p: float, replications: int) -> float:
    return math.sqrt(p * (1 - p) / replications)


def aggregate_sd(n_cells: int, rho: float) -> float:
    return math.sqrt(n_cells * (1 + (n_cells - 1) * rho))


def dependence_experiment(rng: np.random.Generator) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    z = norm.ppf(1 - ALPHA / 2)
    for n_cells in N_CELLS:
        for rho in RHO_VALUES:
            sd = aggregate_sd(n_cells, rho)
            scores = rng.normal(scale=sd, size=(REPLICATIONS, K + 1))
            calibration = scores[:, :K]
            future = scores[:, K]

            q_base = z * math.sqrt(n_cells)
            q_block = exact_half_width(calibration, ALPHA)
            rows.append(
                {
                    "n_cells": n_cells,
                    "rho": rho,
                    "base_coverage": float(np.mean(np.abs(future) <= q_base)),
                    "block_coverage": float(np.mean(np.abs(future) <= q_block)),
                    "base_median_width": float(2 * q_base),
                    "block_median_width": float(2 * np.median(q_block)),
                    "width_ratio": float(np.median(q_block) / q_base),
                }
            )
            row = rows[-1]
            row["base_mcse"] = mc_se(row["base_coverage"], REPLICATIONS)
            row["block_mcse"] = mc_se(row["block_coverage"], REPLICATIONS)
            row["block_theoretical_coverage"] = exact_theoretical_coverage(K, ALPHA)
    return rows


def confirmatory_experiment(rng: np.random.Generator) -> list[dict[str, float]]:
    """Independent high-replication check of exact block coverage (K=39)."""
    rows: list[dict[str, float]] = []
    z = norm.ppf(1 - ALPHA / 2)
    for n_cells in N_CELLS:
        for rho in RHO_VALUES:
            sd = aggregate_sd(n_cells, rho)
            q_base = z * math.sqrt(n_cells)
            hits_base = hits_block = 0
            done = 0
            while done < CONFIRM_REPLICATIONS:
                m = min(CONFIRM_CHUNK, CONFIRM_REPLICATIONS - done)
                scores = rng.normal(scale=sd, size=(m, K + 1))
                q_block = exact_half_width(scores[:, :K], ALPHA)
                future = np.abs(scores[:, K])
                hits_base += int(np.sum(future <= q_base))
                hits_block += int(np.sum(future <= q_block))
                done += m
            base_cov = hits_base / CONFIRM_REPLICATIONS
            block_cov = hits_block / CONFIRM_REPLICATIONS
            rows.append(
                {
                    "n_cells": n_cells,
                    "rho": rho,
                    "replications": CONFIRM_REPLICATIONS,
                    "base_coverage": base_cov,
                    "base_mcse": mc_se(base_cov, CONFIRM_REPLICATIONS),
                    "block_coverage": block_cov,
                    "block_mcse": mc_se(block_cov, CONFIRM_REPLICATIONS),
                    "block_theoretical_coverage": exact_theoretical_coverage(K, ALPHA),
                }
            )
    return rows


def exchangeability_stress_experiment(
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    n_cells, rho = 20, 0.1
    sd = aggregate_sd(n_cells, rho)
    calibration = rng.normal(scale=sd, size=(REPLICATIONS, K))
    q_block = exact_half_width(calibration, ALPHA)

    rows: list[dict[str, float]] = []
    for multiplier in SCALE_MULTIPLIERS:
        future = rng.normal(scale=multiplier * sd, size=REPLICATIONS)
        rows.append(
            {
                "future_scale_multiplier": multiplier,
                "block_coverage": float(np.mean(np.abs(future) <= q_block)),
                "block_median_width": float(2 * np.median(q_block)),
            }
        )
    return rows


def small_k_experiment(rng: np.random.Generator) -> list[dict[str, float]]:
    k_small = 20
    n_cells, rho = 20, 0.1
    sd = aggregate_sd(n_cells, rho)
    scores = rng.normal(scale=sd, size=(REPLICATIONS, k_small + 1))
    calibration, future = scores[:, :k_small], scores[:, k_small]
    q_exact = exact_half_width(calibration, ALPHA)
    q_empirical = empirical_half_width(calibration, ALPHA)
    return [
        {
            "variant": "Exact (+infinity correction)",
            "coverage": float(np.mean(np.abs(future) <= q_exact)),
            "median_width": float(2 * np.median(q_exact)),
        },
        {
            "variant": "Empirical (uncorrected)",
            "coverage": float(np.mean(np.abs(future) <= q_empirical)),
            "median_width": float(2 * np.median(q_empirical)),
        },
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(
    dependence_rows: list[dict[str, float]],
    stress_rows: list[dict[str, float]],
    output_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )
    colors = {5: "#1b9e77", 20: "#d95f02", 50: "#7570b3"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))

    left = axes[0]
    for n_cells in N_CELLS:
        rows = [row for row in dependence_rows if row["n_cells"] == n_cells]
        rho = [row["rho"] for row in rows]
        base = [100 * row["base_coverage"] for row in rows]
        block = [100 * row["block_coverage"] for row in rows]
        left.plot(
            rho,
            base,
            marker="o",
            linewidth=1.6,
            color=colors[n_cells],
            label=f"Base, n={n_cells}",
        )
        left.plot(
            rho,
            block,
            marker="s",
            linestyle="--",
            linewidth=1.2,
            color=colors[n_cells],
            alpha=0.85,
            label=f"Block, n={n_cells}",
        )
    left.axhline(95, color="#555555", linestyle=":", linewidth=1.2)
    left.set_xlabel("Within-origin cell correlation (rho)")
    left.set_ylabel("Empirical coverage (%)")
    left.set_title("(a) Dependence and aggregate coverage")
    left.set_ylim(30, 100)
    left.grid(alpha=0.2)
    left.legend(ncol=2, frameon=False, loc="lower left")

    right = axes[1]
    x = [row["future_scale_multiplier"] for row in stress_rows]
    y = [100 * row["block_coverage"] for row in stress_rows]
    right.plot(x, y, marker="o", color="#1f78b4", linewidth=1.8)
    right.axhline(95, color="#555555", linestyle=":", linewidth=1.2)
    right.set_xlabel("Future/calibration score-scale ratio")
    right.set_ylabel("Exact block coverage (%)")
    right.set_title("(b) Exchangeability stress test")
    right.set_ylim(65, 100)
    right.set_xticks(x)
    right.grid(alpha=0.2)

    fig.tight_layout(w_pad=2.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    rng = np.random.default_rng(SEED)
    dependence = dependence_experiment(rng)
    stress = exchangeability_stress_experiment(rng)
    small_k = small_k_experiment(rng)
    confirm = confirmatory_experiment(np.random.default_rng(CONFIRM_SEED))

    write_csv(root / "results" / "dependence_coverage.csv", dependence)
    write_csv(root / "results" / "exchangeability_stress.csv", stress)
    write_csv(root / "results" / "small_k_comparison.csv", small_k)
    write_csv(
        root / "results" / "dependence_coverage_confirmatory.csv",
        confirm,
    )
    make_figure(dependence, stress, root / "figures" / "fig07_simulation.pdf")

    print("Dependence experiment")
    for row in dependence:
        print(row)
    print("Exchangeability stress experiment")
    for row in stress:
        print(row)
    print("Small-K experiment")
    for row in small_k:
        print(row)
    print("Confirmatory experiment (10^6 replications, independent seed)")
    for row in confirm:
        print(row)


if __name__ == "__main__":
    main()
