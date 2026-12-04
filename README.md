# Conformal Calibration for Aggregate Claims Reserving

Code and result files accompanying the article

> Kinalioglu, I. H. *Conformal Calibration for Aggregate Claims Reserving: Feasibility, Exchangeability, and Classical Benchmarks.* North American Actuarial Journal.

The article studies valuation-origin **block-conformal calibration**: aggregate reserve prediction errors from past valuation origins are used as conformity scores, and the conformal rank correction turns them into an aggregate reserve interval around any base reserve predictor. The repository contains

* a fully reproducible **controlled Monte Carlo study** (Section 4 of the article), and
* the **CAS Loss Reserve Database pipeline** (Section 5): Chain-Ladder, Mack and ODP bootstrap benchmarks, a histogram gradient boosting base predictor, and the block-conformal layer, together with the result files it produced.

## Repository structure

```
block-conformal-reserving/
├── simulation/
│   ├── simulation_study.py               # controlled Monte Carlo study (Section 4)
│   └── results/                          # tabulated Monte Carlo outputs
├── scripts/
│   ├── download_cas_data.py              # downloads the CAS Schedule P files
│   ├── cas_prepare.py                    # raw files -> processed cells, late-stage protocol
│   ├── cas_prepare_h12.py                # extended protocol, H = 12 (cv = 2004-2015)
│   ├── cas_pipeline_reserve.py           # HistGBM base predictor, late-stage protocol
│   ├── cas_block_conformal.py            # block-conformal layer, late-stage protocol
│   ├── cas_ml_pipeline_h12.py            # HistGBM base predictor + block-conformal layer, H = 12
│   ├── cas_classical_pipeline.py         # CL / Mack / ODP + block-conformal layer (core module)
│   ├── cas_classical_pipeline_h12.py     # classical pipeline, H = 12
│   ├── cas_classical_pipeline_h12_v2.py  # classical pipeline, H = 12, six-origin window
│   ├── analyze_h12_v2.py                 # summary table of the six-origin-window run
│   ├── reproduce_tables.py               # rebuilds article tables from the stored results
│   └── make_figures.py                   # draws Figures 1-7 (EPS, TIFF, PDF) from the stored results
├── data/
│   ├── raw/                              # CAS Loss Reserve Database, six lines of business
│   └── processed/                        # cells, triangle summaries, rolling-origin summaries
├── figures/                              # Figures 1-7 written by make_figures.py
├── results/
│   ├── cas/                              # CAS pipeline outputs
│   └── tables/                           # tables written by reproduce_tables.py
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

The code was run with Python 3.12, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9, Matplotlib 3.11 and tqdm 4.70.

## Quick start

All commands are run from the repository root.

**Rebuild article tables from the stored results** (seconds):

```bash
python scripts/reproduce_tables.py
```

**Redraw Figures 1-7** (about 15 seconds; monochrome EPS, 600 dpi TIFF and PDF in `figures/`):

```bash
python scripts/make_figures.py
```

**Re-run the controlled simulation** (a few minutes; includes the 10⁶-replication confirmatory run):

```bash
python simulation/simulation_study.py
```

The simulation is seeded (seed 2495 for the main experiments, seed 24951 for the confirmatory run) and reproduces the files in `simulation/results/` bit for bit.

**Re-run the CAS analysis** from the raw data: see [CAS pipeline](#cas-pipeline).

## Mapping to the article

| Article | Source in this repository |
|---|---|
| Table 2 | computed in `scripts/reproduce_tables.py` (Corollary 3.2) |
| Section 4, Table 4 | `simulation/results/dependence_coverage.csv`, `simulation/results/dependence_coverage_confirmatory.csv` |
| Section 4.2, small-*K* comparison | `simulation/results/small_k_comparison.csv` |
| Section 4.3, exchangeability stress test | `simulation/results/exchangeability_stress.csv` |
| Figures 1-7 | `scripts/make_figures.py` -> `figures/Figure1`-`Figure7`; values drawn in `figures/figure_data.csv` |
| Figures 4-7, Tables 5, 8, 9 | `results/cas/cas_ml_reserve_results_h12.csv` (ML base predictor, H = 12, expanding calibration window, K = 2-11), recomputed in `scripts/make_figures.py` |
| Table 5, company–line triangles by line | `data/processed/cas_triangle_summary.csv` |
| Table 6 | `data/processed/cas_rolling_origin_summary_h12.csv`, `results/cas/cas_classical_conformal_results_h12.csv.gz`, `results/cas/cas_block_conformal_results.csv` |
| Table 7, Mack log-normal and ODP bootstrap rows | `results/cas/cas_benchmark_summary_h12.csv` |
| Table 7, CL/Mack/ODP + conformal row | `results/cas/paper_table_h12_v2.csv` |
| Table 10 | `results/cas/cas_ml_reserve_results_h12.csv` (positive realized reserves) |
| Table 11, absolute score row (H = 12) | `results/cas/cas_ml_conformal_summary_h12.csv` |

`scripts/reproduce_tables.py` builds each of these tables and writes them to `results/tables/`.

## Controlled simulation

At valuation origin *t*, the *n* future-cell errors are

E<sub>t,j</sub> = √ρ · G<sub>t</sub> + √(1−ρ) · ε<sub>t,j</sub>,  j = 1, …, n,

with independent standard normal factors, independent across origins. The aggregate block score is S<sub>t</sub> = Σ<sub>j</sub> E<sub>t,j</sub>. The script compares an independence-based Gaussian aggregate interval (half-width z<sub>0.975</sub>√n) with the exact block-conformal interval calibrated on K = 39 past origins, for n ∈ {5, 20, 50} and ρ ∈ {0, 0.1, 0.3}, using 50,000 replications per configuration. It also runs a small-*K* comparison (K = 20, exact versus uncorrected empirical quantile), a scale-shift stress test, and an independent 10⁶-replication confirmatory run.

| Output | Content |
|---|---|
| `dependence_coverage.csv` | coverage, Monte Carlo standard errors, median widths and width ratio for the nine (n, ρ) configurations; `block_theoretical_coverage` is the exact value r/(K+1) |
| `dependence_coverage_confirmatory.csv` | the same configurations with 10⁶ replications from an independent stream |
| `small_k_comparison.csv` | exact (+∞ correction) versus uncorrected empirical interval, K = 20 |
| `exchangeability_stress.csv` | exact block coverage when the future score scale is multiplied by λ ∈ {1, 1.10, 1.25, 1.50} |

## CAS data

The CAS Loss Reserve Database is publicly available from the [Casualty Actuarial Society](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p). It contains Schedule P triangles (accident years 1998–2007, development years 1–10) for six lines of business: `comauto`, `medmal`, `othliab`, `ppauto`, `prodliab`, `wkcomp`. The six files used in the article are in `data/raw/`; `scripts/download_cas_data.py` downloads them again from the CAS website.

`scripts/cas_prepare.py` reads the raw files and writes `data/processed/`:

| File | Content |
|---|---|
| `cas_all_cells.csv` | one row per company × line × accident year × development year (71,650 cells, 772 triangles) |
| `cas_triangle_summary.csv` | one row per company–line triangle |
| `cas_quality_report.csv` | data-quality metrics per triangle |
| `cas_rolling_origin_summary.csv` | late-stage rolling-origin protocol (rolling horizon 5) |

`scripts/cas_prepare_h12.py` adds `cas_rolling_origin_summary_h12.csv`, the extended protocol with valuation years 2004–2015. Re-running both scripts on `data/raw/` reproduces the files in `data/processed/`.

Columns of `cas_all_cells.csv`:

| Column | Description |
|---|---|
| `company`, `company_name` | NAIC group code and name |
| `lob`, `lob_name` | line-of-business code and name |
| `AY`, `DY`, `CY` | accident year, development year (1–10), calendar year `AY + DY − 1` |
| `Y` | incremental paid loss (negative increments kept) |
| `cum_Y` | cumulative paid loss |
| `earned_premium`, `log_EP` | earned premium and its logarithm |

## CAS pipeline

Run in this order from the repository root:

```bash
python scripts/download_cas_data.py              # optional: data/raw/ is included
python scripts/cas_prepare.py                    # -> data/processed/
python scripts/cas_prepare_h12.py                # -> data/processed/cas_rolling_origin_summary_h12.csv

# late-stage protocol
python scripts/cas_pipeline_reserve.py           # -> results/cas/cas_pipeline_reserve_*.csv
python scripts/cas_block_conformal.py            # -> results/cas/cas_block_conformal_*.csv
python scripts/cas_classical_pipeline.py         # -> results/cas/cas_classical_*.csv, cas_benchmark_summary.csv

# extended protocol, H = 12
python scripts/cas_ml_pipeline_h12.py            # -> results/cas/cas_ml_*_h12.csv
python scripts/cas_classical_pipeline_h12.py     # -> results/cas/cas_classical_*_h12.csv, cas_benchmark_summary_h12.csv
python scripts/cas_classical_pipeline_h12_v2.py  # -> results/cas/*_h12_v2.csv
python scripts/analyze_h12_v2.py                 # -> results/cas/paper_table_h12_v2.csv
```

Running the scripts in this order from `data/raw/` reproduces the files in `data/processed/` and `results/cas/` (interval-level files are written uncompressed). `cas_classical_pipeline.py` writes the late-stage classical files (`cas_classical_reserve_results.csv`, `cas_classical_conformal_results.csv`, `cas_benchmark_summary.csv`).

The classical pipelines add the late-stage HistGBM rows to their benchmark summaries when `results/cas/cas_block_conformal_results.csv` is present, so the late-stage steps are run first. The H = 12 scripts and `cas_classical_pipeline.py` accept a different project root through the `BASE_DIR` environment variable; the H = 12 scripts also accept it as their first argument.

### Rolling-origin protocols

For a valuation year cv, the base predictor is fitted on cells with calendar year < cv, and the realized reserve is the sum of incremental payments with calendar year > cv. The block score of an origin is realized reserve minus predicted reserve. Each test origin is calibrated on the block scores of the earlier origins of the same company–line triangle (at least two).

* **Late-stage protocol** (`cas_prepare.py`): the five valuation years preceding the last calendar year of each triangle, with at least four calendar years and 10 cells of training data, so that test origins have K = 2–4 calibration blocks.
* **Extended protocol** (`cas_prepare_h12.py`): valuation years 2004–2015 with at least 10 training cells, so that test origins have K = 2–11 calibration blocks.

### Base predictors

* **Chain-Ladder** with volume-weighted development factors; **Mack** log-normal intervals from the Mack mean squared error of prediction; **ODP bootstrap** fitted by iterative proportional fitting, with scaled Pearson residual resampling and gamma process noise. Mack and ODP use the Chain-Ladder point prediction, so their block-conformal layers share the same block scores.
* **HistGBM**: `HistGradientBoostingRegressor` (absolute-error loss, learning rate 0.05, 250 iterations, 15 leaf nodes, min. 8 samples per leaf, L2 = 0.05) on the signed log transform sign(y)·log(1+|y|) of incremental payments, with features accident year, development year, calendar year, earned premium and log earned premium. Triangles with fewer than 25 training cells or fewer than 3 distinct target values use a `DummyRegressor` median fallback.

### Conformal variants (as implemented)

For K calibration scores |s<sub>1</sub>|, …, |s<sub>K</sub>|:

* **exact**: the ⌈(K+1)(1−α)⌉-th order statistic of {|s<sub>1</sub>|, …, |s<sub>K</sub>|, +∞}; the interval is infinite when that rank exceeds K;
* **empirical**: `numpy.quantile(|s|, 1−α, method="higher")`;
* **weighted**: weighted quantile with weights proportional to exp(0.35·k), k = 0, …, K−1 (most recent origin weighted most).

Interval rows record coverage, width and whether the interval is finite; the summary files report the share of finite intervals.

### Settings

| Setting | Value | Scripts |
|---|---|---|
| Nominal levels | 80%, 90%, 95%, 99% (late-stage: also 99.5%) | all CAS scripts |
| Minimum calibration origins | 2 | all CAS scripts |
| Calibration window | all earlier origins | `cas_block_conformal.py`, `cas_classical_pipeline.py`, `cas_classical_pipeline_h12.py` |
| Calibration window | most recent 6 origins | `cas_ml_pipeline_h12.py`, `cas_classical_pipeline_h12_v2.py` |
| Score winsorisation | per-line 95th percentile of absolute CL block scores | `cas_classical_pipeline_h12_v2.py` (also reports the unwinsorised `empirical_raw` variant) |
| Weighted-variant decay | 0.35 | all CAS scripts |
| ODP bootstrap replications | 150 | classical pipelines |
| Random seeds | 42 | all CAS scripts |
| Negative incremental losses | kept | `cas_prepare.py` |

### Result files

The largest interval-level files are stored gzip-compressed (`.csv.gz`); pandas reads them directly.

| File | Content |
|---|---|
| `cas_pipeline_reserve_results.csv`, `cas_pipeline_reserve_summary.csv` | HistGBM predicted and realized reserves and block scores, late-stage protocol |
| `cas_block_conformal_results.csv` | block-conformal intervals per test origin, variant and level, late-stage protocol |
| `cas_block_conformal_summary.csv`, `cas_block_conformal_by_lob.csv` | coverage and width summaries, late-stage protocol |
| `cas_block_conformal_small_k_table.csv` | rank needed and finiteness of the exact interval by K and level |
| `cas_ml_reserve_results_h12.csv` | HistGBM predicted and realized reserves and block scores, H = 12 (9,252 rows) |
| `cas_ml_conformal_results_h12.csv.gz`, `cas_ml_conformal_summary_h12.csv` | HistGBM block-conformal intervals and summary, H = 12 |
| `cas_classical_reserve_results_h12.csv` | CL, Mack and ODP reserves, block scores and raw intervals, H = 12 |
| `cas_classical_conformal_results_h12.csv.gz`, `cas_benchmark_summary_h12.csv` | classical block-conformal intervals and benchmark summary, H = 12 |
| `cas_classical_conformal_results_h12_v2.csv.gz`, `cas_benchmark_summary_h12_v2.csv`, `paper_table_h12_v2.csv` | the same with the six-origin window |
| `cas_classical_reserve_results.csv`, `cas_classical_conformal_results.csv.gz`, `cas_benchmark_summary.csv` | classical pipeline, block-conformal intervals and benchmark summary on the late-stage rolling-origin summary |

## Citation

Please cite the article; citation metadata is in `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The CAS Loss Reserve Database is published by the Casualty Actuarial Society; the result files in this repository are derived from it for replication purposes.
