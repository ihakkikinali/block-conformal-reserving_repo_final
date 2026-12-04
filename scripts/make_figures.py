# -*- coding: utf-8 -*-
"""
make_figures.py
===============
Draws Figures 1-7 of the article from the result files stored in this
repository, in the form required for print production: monochrome
(series are told apart by line style, marker shape and hatching, never by
colour), Times-compatible fonts embedded as TrueType (Type 42), drawn at
final printed size, and saved as EPS (vector), TIFF (600 dpi, greyscale)
and PDF (for compiling the LaTeX source).

USAGE
-----
    python scripts/make_figures.py [REPO_ROOT] [OUTPUT_DIR]

Defaults: REPO_ROOT is the parent of this script's folder; OUTPUT_DIR is
REPO_ROOT/figures.

INPUT
-----
    simulation/results/dependence_coverage.csv
    simulation/results/exchangeability_stress.csv
    results/cas/cas_ml_reserve_results_h12.csv

The CAS figures (4-7) use the ML base predictor on the H = 12 protocol with
an expanding calibration window (all past valuation origins of the
company-line group, K = 2-11), recomputed here with the quantile rules of
scripts/cas_ml_pipeline_h12.py. Coverage and width are reported on the
positive-realized-reserve subset; finite-interval rates on all test origins.

OUTPUT
------
    Figure1..Figure7 .eps / .tif / .pdf, and figure_data.csv with every
    number drawn.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator, FixedLocator, FuncFormatter
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style ----
FULL_W = 6.5      # inches: full text width
HALF_W = 4.6      # inches: single-panel figures
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 5,
    "hatch.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "savefig.dpi": 600,
})
GRID = dict(color="0.88", linewidth=0.4)
NOMINAL = dict(color="0.55", linewidth=0.8, linestyle="-", zorder=1)
DATA = []   # (figure, series, x, y)


def record(fig, series, xs, ys):
    for x, y in zip(xs, ys):
        DATA.append({"figure": fig, "series": series, "x": x, "y": y})


def save(fig, name):
    for ext in ("eps", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    png = OUT / f"{name}.tmp.png"
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.02)
    from PIL import Image
    Image.open(png).convert("L").save(OUT / f"{name}.tif", compression="tiff_lzw",
                                       dpi=(600, 600))
    png.unlink()
    plt.close(fig)


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=9)


# ------------------------------------------------- conformal recompute ----
ALPHAS = [0.20, 0.10, 0.05, 0.01, 0.005]
DECAY = 0.35   # WEIGHT_DECAY in scripts/cas_ml_pipeline_h12.py


def k_min(alpha):
    k = 1
    while int(np.ceil(round((k + 1) * (1 - alpha), 10))) > k:
        k += 1
    return k


def exact_q(s, a):
    k = len(s)
    r = int(np.ceil(round((k + 1) * (1 - a), 10)))
    return float(np.sort(s)[r - 1]) if r <= k else np.inf


def empirical_q(s, a):
    return float(np.quantile(s, 1 - a, method="higher"))


def weighted_q(s, a, decay=DECAY):
    k = len(s)
    w = np.exp(decay * np.arange(k)); w /= w.sum()
    o = np.argsort(s); c = np.cumsum(w[o])
    return float(s[o[min(np.searchsorted(c, 1 - a, "left"), k - 1)]])


def cas_conformal(ml):
    df = ml[ml["status"] == "ok"].copy()
    df["company"] = df["company"].astype(str)
    rows = []
    for (comp, lob), g in df.sort_values(["company", "lob", "cv"]).groupby(
            ["company", "lob"], sort=False):
        g = g.reset_index(drop=True)
        for i in range(2, len(g)):
            s = np.abs(g["block_score"].iloc[:i].astype(float).values)
            s = s[np.isfinite(s)]
            best = float(g["pipeline_reserve"].iloc[i])
            real = float(g["realized_reserve"].iloc[i])
            for a in ALPHAS:
                for v, q in (("exact", exact_q(s, a)), ("empirical", empirical_q(s, a)),
                             ("weighted", weighted_q(s, a))):
                    fin = np.isfinite(q)
                    rows.append({"company": comp, "lob": lob, "cv": int(g["cv"].iloc[i]),
                                 "alpha": a, "variant": v, "K": len(s), "realized": real,
                                 "finite": int(fin), "width": 2 * q if fin else np.nan,
                                 "covered": int((not fin) or (best - q <= real <= best + q))})
    return pd.DataFrame(rows)


ml = pd.read_csv(ROOT / "results/cas/cas_ml_reserve_results_h12.csv", encoding="utf-8-sig")
conf = cas_conformal(ml)
tests = conf[(conf.alpha == 0.10) & (conf.variant == "exact")]
pos = conf[conf.realized > 0]
N_TESTS, N_POS = len(tests), int((tests.realized > 0).sum())
K_MEAN = tests.K.mean()
print(f"CAS sample: {N_TESTS} test origins, {N_POS} positive, K {tests.K.min()}-{tests.K.max()} "
      f"(mean {K_MEAN:.2f}), {tests[['company','lob']].drop_duplicates().shape[0]} groups")

# ===================================================== Figure 1 ===========
fig, ax = plt.subplots(figsize=(HALF_W, 3.0))
a_grid = np.linspace(0.0025, 0.25, 2000)
kk = np.array([k_min(a) for a in a_grid])
ax.axhspan(2, 11, color="0.90", lw=0, zorder=0)
ax.plot(100 * a_grid, kk, color="black", lw=1.2, zorder=3, drawstyle="steps-post")
ax.axhline(K_MEAN, color="black", lw=0.8, ls=(0, (1.5, 1.5)), zorder=2)
pts = [(0.005, "^", "black", r"99.5% (Solvency II)"), (0.01, "s", "black", "99%"),
       (0.05, "o", "white", "95%"), (0.10, "D", "white", "90%"), (0.20, "v", "0.5", "80%")]
for a, m, fc, lab in pts:
    k = k_min(a)
    ax.plot(100 * a, k, marker=m, ms=6, mfc=fc, mec="black", mew=0.9, ls="none", zorder=4,
            label=f"{lab}: $K_{{\\min}}={k}$")
record("Figure1", "K_min", list(100 * a_grid[::100]), list(kk[::100]))
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([2, 4, 9, 19, 99, 199]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(1.6, 450)
ax.set_xlim(0, 25.5)
ax.set_xlabel(r"Miscoverage level $\alpha$ (%)")
ax.set_ylabel(r"Minimum $K$ (log scale)")
ax.grid(axis="y", **GRID)
h, l = ax.get_legend_handles_labels()
h += [Patch(facecolor="0.90", edgecolor="none"),
      Line2D([], [], color="black", lw=0.8, ls=(0, (1.5, 1.5)))]
l += [r"CAS range, $K=2$–$11$", rf"CAS mean, $K\approx{K_MEAN:.1f}$"]
ax.legend(h, l, loc="upper right", handlelength=1.8, labelspacing=0.35)
save(fig, "Figure1")

# ===================================================== Figure 2 ===========
DIAG_COMPANY, DIAG_LOB, DIAG_CV = 13501, "wkcomp", (2006, 2014)
g = ml[(ml.company == DIAG_COMPANY) & (ml.lob == DIAG_LOB) &
       ml.cv.between(*DIAG_CV)].sort_values("cv")
s = g["block_score"].astype(float).values
cv = g["cv"].values
K9 = len(s)
assert K9 == 9


def mann_kendall_p(x):
    n = len(x)
    S = sum(np.sign(x[j] - x[i]) for i in range(n) for j in range(i + 1, n))
    var = n * (n - 1) * (2 * n + 5) / 18
    z = (S - np.sign(S)) / np.sqrt(var) if S else 0.0
    return 2 * (1 - stats.norm.cdf(abs(z)))


def acf(x, L):
    x = x - x.mean(); d = (x ** 2).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / d for k in range(1, L + 1)])


half = K9 // 2
diag = {"KS_p": stats.ks_2samp(s[:half], s[-half:]).pvalue,
        "Levene_p": stats.levene(s[:half], s[-half:]).pvalue,
        "MannKendall_p": mann_kendall_p(s)}
r = acf(s, 4)
diag["max_abs_acf"] = np.abs(r[1:]).max()
diag["acf_band"] = 1.96 / np.sqrt(K9)
print("Figure 2 diagnostics:", {k: round(v, 3) for k, v in diag.items()})
s_k = s / 1000.0   # USD millions

fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.1), gridspec_kw={"wspace": 0.42})
ax = axes[0]
ax.axhline(0, **NOMINAL)
ax.plot(cv, s_k, color="black", lw=1.0, zorder=2)
ax.plot(cv[s > 0], s_k[s > 0], "o", mfc="black", mec="black", ms=4.5, zorder=3)
ax.plot(cv[s <= 0], s_k[s <= 0], "o", mfc="white", mec="black", ms=4.5, zorder=3)
ax.set_xticks(cv[::2])
ax.set_xlabel("Valuation origin")
ax.set_ylabel("Block score (USD millions)")
panel_label(ax, "(a) Block scores over time")
record("Figure2", "block_score_thousands", list(cv), list(s))

ax = axes[1]
edges = np.histogram_bin_edges(s_k, bins=5)
ax.hist(s_k, bins=edges, color="0.75", edgecolor="black", linewidth=0.6)
ax.axvline(s_k.mean(), color="black", ls="--", lw=0.9)
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
ax.text(0.03, 0.97, f"mean = {s_k.mean():.2f}\n(dashed line)", transform=ax.transAxes,
        va="top", ha="left", fontsize=7.5)
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlabel("Block score (USD millions)")
ax.set_ylabel("Count")
panel_label(ax, "(b) Score distribution")

ax = axes[2]
lags = np.arange(len(r))
ax.vlines(lags, 0, r, color="black", lw=1.2)
ax.plot(lags, r, "o", color="black", ms=3.5)
ax.axhline(0, color="black", lw=0.6)
for sgn in (1, -1):
    ax.axhline(sgn * diag["acf_band"], color="black", ls="--", lw=0.8)
ax.set_xticks(lags)
ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("Lag")
ax.set_ylabel("Autocorrelation")
panel_label(ax, "(c) Sample ACF")
record("Figure2", "acf", list(lags), list(r))
save(fig, "Figure2")

# ===================================================== Figure 3 ===========
dep = pd.read_csv(ROOT / "simulation/results/dependence_coverage.csv")
stress = pd.read_csv(ROOT / "simulation/results/exchangeability_stress.csv")
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5), gridspec_kw={"wspace": 0.30})
ax = axes[0]
ax.axhline(95, **NOMINAL)
markers = {5: "o", 20: "^", 50: "s"}
offset = {5: -0.006, 20: 0.0, 50: 0.006}
for n, d in dep.groupby("n_cells"):
    d = d.sort_values("rho")
    ax.plot(d.rho, 100 * d.base_coverage, color="black", lw=1.1, marker=markers[n],
            mfc="black", mec="black", ms=5)
    ax.plot(d.rho + offset[n], 100 * d.block_coverage, color="black", lw=0.9, ls="--",
            marker=markers[n], mfc="white", mec="black", ms=5)
    record("Figure3a", f"base_n{n}", list(d.rho), list(100 * d.base_coverage))
    record("Figure3a", f"block_n{n}", list(d.rho), list(100 * d.block_coverage))
ax.set_xticks([0, 0.1, 0.2, 0.3])
ax.set_xlim(-0.02, 0.32)
ax.set_ylim(30, 100)
ax.set_xlabel(r"Within-origin cell correlation $\rho$")
ax.set_ylabel("Empirical coverage (%)")
ax.grid(axis="y", **GRID)
panel_label(ax, "(a) Dependence and aggregate coverage")
h = [Line2D([], [], color="black", lw=1.1, marker="o", mfc="black", ms=4.5),
     Line2D([], [], color="black", lw=0.9, ls="--", marker="o", mfc="white", ms=4.5),
     Line2D([], [], ls="none", marker="o", mfc="0.6", mec="black", ms=4.5),
     Line2D([], [], ls="none", marker="^", mfc="0.6", mec="black", ms=4.5),
     Line2D([], [], ls="none", marker="s", mfc="0.6", mec="black", ms=4.5)]
fig.legend(h, ["Base interval (independence)", "Exact block-conformal", r"$n=5$ cells",
                r"$n=20$ cells", r"$n=50$ cells"], loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, -0.17), columnspacing=1.4, handlelength=2.4)

ax = axes[1]
ax.axhline(95, **NOMINAL)
ax.plot(stress.future_scale_multiplier, 100 * stress.block_coverage, color="black",
        lw=1.1, marker="o", mfc="black", ms=5)
record("Figure3b", "block_stress", list(stress.future_scale_multiplier),
       list(100 * stress.block_coverage))
ax.set_xticks([1.0, 1.1, 1.25, 1.5])
ax.set_xticklabels(["1.00", "1.10", "1.25", "1.50"])
ax.set_ylim(65, 100)
ax.set_xlabel(r"Future/calibration score-scale ratio $\lambda$")
ax.set_ylabel("Exact block coverage (%)")
ax.grid(axis="y", **GRID)
panel_label(ax, "(b) Exchangeability stress test")
save(fig, "Figure3")

# ===================================================== Figure 4 ===========
fr = (conf[conf.variant == "exact"].groupby("alpha").finite.mean() * 100)
levels = [0.005, 0.01, 0.05, 0.10, 0.20]
fig, ax = plt.subplots(figsize=(HALF_W, 2.4))
ypos = np.arange(len(levels))[::-1]
vals = [fr[a] for a in levels]
ax.barh(ypos, vals, height=0.55, color="0.65", edgecolor="black", linewidth=0.6)
for y, v in zip(ypos, vals):
    if v == 0:
        ax.text(1.0, y, "0% (infeasible)", va="center", ha="left", fontsize=8, style="italic")
    else:
        ax.text(v + 1.0, y, f"{v:.1f}%", va="center", ha="left", fontsize=8)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{100*(1-a):g}%  ($K\\geq{k_min(a)}$)" for a in levels])
ax.set_xlim(0, 100)
ax.set_xlabel("Test origins with a finite exact interval (%)")
ax.set_ylabel("Nominal coverage")
ax.grid(axis="x", **GRID)
ax.set_axisbelow(True)
record("Figure4", "finite_rate_pct", [1 - a for a in levels], vals)
save(fig, "Figure4")

# ===================================================== Figure 5 ===========
noms = [0.80, 0.90, 0.95, 0.99]
cov = pos.groupby(["variant", "alpha"]).covered.mean() * 100
cov_fin = pos[pos.finite == 1].groupby(["variant", "alpha"]).covered.mean() * 100
fig, ax = plt.subplots(figsize=(3.6, 3.5))
ax.plot([75, 100], [75, 100], **NOMINAL)
ax.text(96.0, 95.2, "ideal", fontsize=7.5, color="0.35", rotation=0, ha="left", va="top")
styles = {"empirical": dict(ls="-", marker="o", mfc="black", dx=-0.25),
          "weighted": dict(ls="--", marker="s", mfc="white", dx=0.25),
          "exact": dict(ls=":", marker="^", mfc="0.55", dx=0.0)}
labels = {"empirical": "Empirical block", "weighted": "Weighted empirical block",
          "exact": "Exact block-conformal (finite cases)"}
for v in ("empirical", "weighted", "exact"):
    st = styles[v]
    xs = [100 * n for n in noms if (v != "exact" or n <= 0.90)]
    src = cov_fin if v == "exact" else cov
    ys = [src[(v, round(1 - x / 100, 3))] for x in xs]
    ax.plot(np.array(xs) + st["dx"], ys, color="black", lw=1.0, ls=st["ls"],
            marker=st["marker"], mfc=st["mfc"], mec="black", ms=5.5, label=labels[v])
    record("Figure5", v, xs, ys)
ax.set_xlim(78, 100.5)
ax.set_ylim(78, 100.5)
ax.set_xticks([80, 85, 90, 95, 99])
ax.set_yticks([80, 85, 90, 95, 100])
ax.set_xlabel(r"Nominal coverage $1-\alpha$ (%)")
ax.set_ylabel("Empirical coverage (%)")
ax.grid(**GRID)
ax.set_aspect("equal")
ax.legend(loc="lower right", handlelength=2.6)
save(fig, "Figure5")

# ===================================================== Figure 6 ===========
lob_names = {"comauto": "Commercial Auto", "medmal": "Medical Malpractice",
             "othliab": "Other Liability", "ppauto": "Private Passenger Auto",
             "prodliab": "Products Liability", "wkcomp": "Workers Compensation"}
cols = [("empirical", 0.05), ("weighted", 0.05), ("empirical", 0.10), ("weighted", 0.10)]
lc = pos.groupby(["lob", "variant", "alpha"]).covered.mean() * 100
M = np.array([[abs(lc[(l, v, a)] - 100 * (1 - a)) for v, a in cols] for l in lob_names])
fig, ax = plt.subplots(figsize=(HALF_W, 2.7))
im = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, M,
                   cmap="Greys", vmin=0, vmax=10, edgecolors="none")
ax.set_xlim(-0.5, M.shape[1] - 0.5)
ax.set_ylim(M.shape[0] - 0.5, -0.5)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                color="white" if M[i, j] > 5.5 else "black")
        record("Figure6", f"{list(lob_names)[i]}|{cols[j][0]}|{1-cols[j][1]:.2f}", [j], [M[i, j]])
ax.set_yticks(range(len(lob_names)))
ax.set_yticklabels(lob_names.values())
ax.set_xticks(range(4))
ax.set_xticklabels(["Empirical\n95%", "Weighted\n95%", "Empirical\n90%", "Weighted\n90%"])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.axvline(1.5, color="white", lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label("Coverage error (pp)")
cb.outline.set_linewidth(0.5)
save(fig, "Figure6")

# ===================================================== Figure 7 ===========
wd = pos[pos.finite == 1].groupby(["variant", "alpha"]).width.median() / 1000  # USD m
fig, ax = plt.subplots(figsize=(HALF_W, 3.0))
x = np.arange(len(noms)); bw = 0.26
spec = {"empirical": dict(fc="0.35", hatch=None, off=-bw),
        "weighted": dict(fc="white", hatch="////", off=0.0),
        "exact": dict(fc="0.85", hatch="xx", off=bw)}
for v in ("empirical", "weighted", "exact"):
    sp = spec[v]
    for i, n in enumerate(noms):
        a = round(1 - n, 3)
        val = wd.get((v, a), np.nan)
        if np.isnan(val):
            ax.text(i + sp["off"], 0.8, "n/a", ha="center", va="bottom", fontsize=7.5,
                    style="italic", rotation=90)
            continue
        ax.bar(i + sp["off"], val, width=bw, color=sp["fc"], hatch=sp["hatch"],
               edgecolor="black", linewidth=0.6)
        record("Figure7", v, [n], [val])
for i, n in enumerate(noms):
    a = round(1 - n, 3)
    e, w = wd[("empirical", a)], wd[("weighted", a)]
    ax.text(i - bw / 2, max(e, w) + 1.2, f"{100*(w/e-1):+.0f}%".replace("-", "−"),
            ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{100*n:g}%" for n in noms])
ax.set_xlabel("Nominal coverage")
ax.set_ylabel("Median interval width (USD millions)")
ax.grid(axis="y", **GRID)
ax.set_axisbelow(True)
ax.legend(handles=[Patch(facecolor=spec[v]["fc"], hatch=spec[v]["hatch"], edgecolor="black",
                         linewidth=0.6, label=lab) for v, lab in
                   (("empirical", "Empirical"), ("weighted", "Weighted empirical"),
                    ("exact", "Exact (finite cases)"))],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.0,
          columnspacing=1.2)
ax.set_ylim(0, max(wd.max() * 1.10, 10))
save(fig, "Figure7")

pd.DataFrame(DATA).to_csv(OUT / "figure_data.csv", index=False)
print(f"Figures written to {OUT}")
