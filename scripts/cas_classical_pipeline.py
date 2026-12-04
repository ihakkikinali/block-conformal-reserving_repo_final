"""
cas_classical_pipeline.py
=========================
Classical actuarial reserving methods + block-conformal calibration.

USAGE
-----
    python cas_classical_pipeline.py

    or with a path override:
    BASE_DIR=/path/to/project python cas_classical_pipeline.py

INPUT (under data/processed/)
-----------------------------
    cas_all_cells.csv
    cas_rolling_origin_summary.csv
    results/cas/cas_pipeline_reserve_results.csv  (ML pipeline – optional)

OUTPUT (under results/cas/)
---------------------------
    cas_classical_reserve_results.csv    – per-origin best estimates + raw intervals
    cas_classical_conformal_results.csv  – conformal coverage/width
    cas_benchmark_summary.csv            – benchmark summary table

RUNTIME  ~ 10-15 minutes (N_BOOT=150, 3830 origins)
"""

from __future__ import annotations
import os, sys, warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

BASE_DIR     = Path(os.environ.get("BASE_DIR", Path(__file__).resolve().parents[1]))
PROC_DIR     = BASE_DIR / "data"    / "processed"
RES_DIR      = BASE_DIR / "results" / "cas"
RES_DIR.mkdir(parents=True, exist_ok=True)

CELLS_PATH   = PROC_DIR / "cas_all_cells.csv"
ROLLING_PATH = PROC_DIR / "cas_rolling_origin_summary.csv"
ML_PIPE_PATH = RES_DIR  / "cas_pipeline_reserve_results.csv"
OUT_RAW      = RES_DIR  / "cas_classical_reserve_results.csv"
OUT_CONF     = RES_DIR  / "cas_classical_conformal_results.csv"
OUT_BENCH    = RES_DIR  / "cas_benchmark_summary.csv"

N_BOOT       = 150
ALPHA_LIST   = [0.20, 0.10, 0.05, 0.01]
MIN_CALIB    = 2
WEIGHT_DECAY = 0.35
np.random.seed(42)


def build_cum_triangle(group, cv):
    train = group[group["CY"] < cv].copy()
    if train.empty: return None, None, None, None
    AYs = np.sort(train["AY"].unique())
    DYs = np.sort(train["DY"].unique())
    A, D = len(AYs), len(DYs)
    ay_idx = {ay: i for i, ay in enumerate(AYs)}
    dy_idx = {dy: i for i, dy in enumerate(DYs)}
    C = np.full((A, D), np.nan)
    for _, row in train.iterrows():
        C[ay_idx[row["AY"]], dy_idx[row["DY"]]] = row["cum_Y"]
    return C, AYs, DYs, D


def cl_factors(C):
    _, D = C.shape
    f = np.ones(D - 1)
    for d in range(D - 1):
        mask = np.isfinite(C[:, d]) & np.isfinite(C[:, d+1]) & (C[:, d] > 0)
        if not mask.any(): continue
        den = C[:, d][mask].sum()
        f[d] = C[:, d+1][mask].sum() / den if den > 0 else 1.0
    return f


def cl_reserve(C, f):
    A, D = C.shape
    reserves = np.zeros(A)
    for a in range(A):
        obs = np.where(np.isfinite(C[a, :]))[0]
        if len(obs) == 0 or obs[-1] == D - 1: continue
        ult = C[a, obs[-1]]
        for d in range(obs[-1], D - 1): ult *= f[d]
        reserves[a] = max(ult - C[a, obs[-1]], 0.0)
    return float(reserves.sum()), reserves


def mack_sigma(C, f):
    _, D = C.shape
    s2 = np.zeros(D - 1)
    for d in range(D - 1):
        mask = np.isfinite(C[:, d]) & np.isfinite(C[:, d+1]) & (C[:, d] > 0)
        if mask.sum() < 2:
            s2[d] = s2[d-1] * f[d-1]**2 if d > 0 else 0.0
            continue
        s2[d] = (C[mask, d] * ((C[mask, d+1] / C[mask, d]) - f[d])**2).sum() / (mask.sum()-1)
    return s2


def mack_msep(C, f, sigma2):
    A, D = C.shape
    C_proj = C.copy()
    for a in range(A):
        obs = np.where(np.isfinite(C[a, :]))[0]
        if len(obs) == 0: continue
        for d in range(obs[-1]+1, D):
            C_proj[a, d] = C_proj[a, d-1] * f[d-1]

    res_a = np.zeros(A); ult_a = np.zeros(A); last_obs = np.full(A, -1, dtype=int)
    for a in range(A):
        obs = np.where(np.isfinite(C[a, :]))[0]
        if len(obs) == 0: continue
        last_obs[a] = obs[-1]
        if obs[-1] == D - 1: continue
        ult_a[a] = C_proj[a, D-1]
        res_a[a] = ult_a[a] - C[a, obs[-1]]

    total = res_a.sum()
    if total <= 0: return 0.0, 0.0

    mse_a = np.zeros(A)
    for a in range(A):
        if last_obs[a] < 0 or last_obs[a] == D - 1: continue
        for d in range(last_obs[a], D - 1):
            if f[d] <= 0 or sigma2[d] <= 0: continue
            col = C_proj[:, d]
            col_sum = col[np.isfinite(col) & (col > 0)].sum()
            if col_sum <= 0 or C_proj[a, d] <= 0: continue
            mse_a[a] += (sigma2[d] / f[d]**2) * (1.0/C_proj[a, d] + 1.0/col_sum)
        mse_a[a] *= ult_a[a]**2

    cross = 0.0
    for d in range(D - 1):
        if f[d] <= 0 or sigma2[d] <= 0: continue
        col = C_proj[:, d]
        col_sum = col[np.isfinite(col) & (col > 0)].sum()
        if col_sum <= 0: continue
        fut = [a for a in range(A) if 0 <= last_obs[a] <= d < D-1]
        if len(fut) < 2: continue
        cross += (sigma2[d] / f[d]**2) * sum(ult_a[a] for a in fut)**2 / col_sum

    msep = mse_a.sum() + 2.0 * cross
    return float(msep), float(np.sqrt(max(msep, 0)) / total)


def mack_interval(reserve, cv, alpha):
    from scipy import stats
    if reserve <= 0 or not (np.isfinite(cv) and cv > 0):
        z = stats.norm.ppf(1-alpha/2)
        se = cv * abs(reserve) if np.isfinite(cv) else 0.0
        return reserve-z*se, reserve+z*se
    s2 = np.log(1 + cv**2); s = np.sqrt(s2); mu = np.log(reserve) - 0.5*s2
    return (float(np.exp(stats.norm.ppf(alpha/2,   mu, s))),
            float(np.exp(stats.norm.ppf(1-alpha/2, mu, s))))


def _ipf_fit(C_inc, obs_pos, max_iter=80):
    A, D = C_inc.shape
    Y = np.where(obs_pos, C_inc, 0.0)
    a_ = np.where(obs_pos.any(1), Y.sum(1)/obs_pos.sum(1).clip(1), 1.0)
    b_ = np.where(obs_pos.any(0), Y.sum(0)/obs_pos.sum(0).clip(1), 1.0)
    a_ = np.where(a_ > 0, a_, 1.0); b_ = np.where(b_ > 0, b_, 1.0)
    for _ in range(max_iter):
        mu = np.outer(a_, b_); rs = (mu*obs_pos).sum(1)
        a_ = np.where(rs>0, a_*Y.sum(1)/rs, a_)
        mu = np.outer(a_, b_); cs = (mu*obs_pos).sum(0)
        b_ = np.where(cs>0, b_*Y.sum(0)/cs, b_)
    mu = np.outer(a_, b_)
    np_ = (obs_pos.any(1).sum()-1)+(obs_pos.any(0).sum()-1)
    phi = ((C_inc[obs_pos]-mu[obs_pos])**2/mu[obs_pos]).sum() / max(obs_pos.sum()-np_, 1)
    return mu, float(phi)


def odp_bootstrap_reserve(C_inc, C_cum, n_boot=150, alpha_list=None):
    if alpha_list is None: alpha_list = ALPHA_LIST
    A, D = C_cum.shape
    f_obs = cl_factors(C_cum); best, _ = cl_reserve(C_cum, f_obs)
    result = {"best_estimate": best}

    obs_pos = np.isfinite(C_inc) & np.isfinite(C_cum) & (C_inc > 0)
    if obs_pos.sum() < 5:
        for a in alpha_list: result[f"lower_{a}"] = np.nan; result[f"upper_{a}"] = np.nan
        result["boot_reserves"] = np.array([best]); return result

    mu, phi = _ipf_fit(C_inc, obs_pos)
    if mu is None or phi <= 0:
        for a in alpha_list: result[f"lower_{a}"] = np.nan; result[f"upper_{a}"] = np.nan
        result["boot_reserves"] = np.array([best]); return result

    raw_r = (C_inc[obs_pos] - mu[obs_pos]) / np.sqrt(phi * mu[obs_pos])
    n_obs = obs_pos.sum()
    np_   = (obs_pos.any(1).sum()-1) + (obs_pos.any(0).sum()-1)
    adj_r = raw_r * np.sqrt(n_obs / max(n_obs-np_, 1))

    future_mask = np.full((A, D), False)
    for a in range(A):
        od = np.where(np.isfinite(C_inc[a, :]))[0]
        if len(od) == 0: continue
        for d in range(od[-1]+1, D): future_mask[a, d] = True

    rng = np.random.default_rng(42)
    boots = np.zeros(n_boot)
    pos_idx = np.argwhere(obs_pos)

    for b in range(n_boot):
        sr = rng.choice(adj_r, size=obs_pos.sum(), replace=True)
        C_p = C_inc.copy()
        for i, (a, d) in enumerate(pos_idx):
            C_p[a, d] = max(mu[a, d] + sr[i]*np.sqrt(phi*mu[a, d]), 0.0)

        C_pc = np.full((A, D), np.nan)
        for a in range(A):
            cum = 0.0
            for d in range(D):
                if np.isfinite(C_inc[a, d]):
                    cum += C_p[a, d]; C_pc[a, d] = max(cum, 1e-6)
                else: break

        try: fb = cl_factors(C_pc); rb, _ = cl_reserve(C_pc, fb)
        except: rb = best

        if future_mask.sum() > 0:
            fm = np.clip(mu[future_mask], 1e-6, None)
            sh = np.clip(fm/phi, 1e-8, None)
            rb += (rng.gamma(sh, phi, future_mask.sum()) - fm).sum()

        boots[b] = max(rb, 0.0)

    result["boot_reserves"] = boots
    for a in alpha_list:
        result[f"lower_{a}"] = float(np.quantile(boots, a/2))
        result[f"upper_{a}"] = float(np.quantile(boots, 1-a/2))
    return result


def minimum_k_required(alpha):
    k = 1
    while int(np.ceil((k+1)*(1-alpha))) > k: k += 1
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
    w = np.exp(decay*np.arange(k)); w /= w.sum()
    o = np.argsort(s); c = np.cumsum(w[o])
    return float(s[o[min(np.searchsorted(c, 1-a, "left"), k-1)]])

def conformal_result(best, q, realized):
    if not np.isfinite(q):
        return {"lower": -np.inf, "upper": np.inf, "width": np.inf, "covered": 1, "finite": 0}
    lo, hi = best-q, best+q
    return {"lower": lo, "upper": hi, "width": hi-lo, "covered": int(lo<=realized<=hi), "finite": 1}


def run_classical_pipeline(cells, rolling):
    print("="*70)
    print(f"Classical Pipeline  |  {len(rolling)} origins  |  N_BOOT={N_BOOT}")
    print("="*70)
    records = []; t0 = time.time()

    for _, row in tqdm(rolling.iterrows(), total=len(rolling), desc="Origins"):
        company, lob, cv = str(row["company"]), str(row["lob"]), int(row["cv"])
        realized = float(row["realized_reserve"])
        g = cells[(cells["company"]==company) & (cells["lob"]==lob)].copy()
        if g.empty: continue

        C_cum, AYs, DYs, D = build_cum_triangle(g, cv)
        if C_cum is None or C_cum.shape[0] < 2: continue

        C_inc = np.full_like(C_cum, np.nan)
        ay_idx = {ay:i for i,ay in enumerate(AYs)}
        dy_idx = {dy:i for i,dy in enumerate(DYs)}
        for _, cell in g[g["CY"]<cv].iterrows():
            ai, di = ay_idx.get(cell["AY"]), dy_idx.get(cell["DY"])
            if ai is not None and di is not None: C_inc[ai, di] = cell["Y"]

        try:
            f     = cl_factors(C_cum)
            cl_r, _ = cl_reserve(C_cum, f)
            sig2  = mack_sigma(C_cum, f)
            _, mcv = mack_msep(C_cum, f, sig2)
            odp   = odp_bootstrap_reserve(C_inc, C_cum, n_boot=N_BOOT)
        except: continue

        rec = {
            "company": company, "company_name": row.get("company_name",""),
            "lob": lob, "lob_name": row.get("lob_name",""),
            "cv": cv, "realized_reserve": realized,
            "cl_reserve": cl_r, "mack_reserve": cl_r, "odp_reserve": odp["best_estimate"],
            "cl_block_score": realized-cl_r, "mack_block_score": realized-cl_r,
            "odp_block_score": realized-odp["best_estimate"], "mack_cv": mcv,
        }
        for alpha in ALPHA_LIST:
            lo, hi = mack_interval(cl_r, mcv, alpha) if mcv > 0 else (np.nan, np.nan)
            rec[f"mack_lower_{alpha}"] = lo; rec[f"mack_upper_{alpha}"] = hi
            rec[f"mack_width_{alpha}"] = hi-lo if np.isfinite(lo) else np.nan
            rec[f"mack_covered_{alpha}"] = int(np.isfinite(lo) and lo<=realized<=hi)
            olo = odp.get(f"lower_{alpha}", np.nan); ohi = odp.get(f"upper_{alpha}", np.nan)
            rec[f"odp_lower_{alpha}"] = olo; rec[f"odp_upper_{alpha}"] = ohi
            rec[f"odp_width_{alpha}"] = ohi-olo if np.isfinite(olo) else np.nan
            rec[f"odp_covered_{alpha}"] = int(np.isfinite(olo) and olo<=realized<=ohi)
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(OUT_RAW, index=False, encoding="utf-8-sig")
    print(f"\n  → {OUT_RAW}  ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def run_classical_conformal(df):
    print("\nConformal calibration layer...")
    df = df.sort_values(["company","lob","cv"]).reset_index(drop=True)
    records = []

    for (company, lob), g in tqdm(df.groupby(["company","lob"], sort=False),
                                   desc="Conformal"):
        g = g.sort_values("cv").reset_index(drop=True)
        if len(g) <= MIN_CALIB: continue

        for test_idx in range(MIN_CALIB, len(g)):
            calib = g.iloc[:test_idx]; test = g.iloc[test_idx]
            realized = float(test["realized_reserve"]); cv = int(test["cv"])

            for method, sc, bc in [("cl_conformal","cl_block_score","cl_reserve"),
                                    ("mack_conformal","mack_block_score","mack_reserve"),
                                    ("odp_conformal","odp_block_score","odp_reserve")]:
                s_raw = calib[sc].astype(float).values
                s_abs = np.abs(s_raw[np.isfinite(s_raw)])
                best  = float(test[bc])
                if not np.isfinite(best) or len(s_abs) == 0: continue

                for alpha in ALPHA_LIST:
                    for variant, q in [("exact", exact_q(s_abs, alpha)),
                                       ("empirical", empirical_q(s_abs, alpha)),
                                       ("weighted",  weighted_q(s_abs, alpha))]:
                        out = conformal_result(best, q, realized)
                        records.append({
                            "company": company, "lob": lob, "cv": cv,
                            "alpha": alpha, "nominal_coverage": 1-alpha,
                            "method": method, "conformal_variant": variant,
                            "K_calib": len(s_abs), "min_K_required": minimum_k_required(alpha),
                            "finite_exact_possible": int(len(s_abs) >= minimum_k_required(alpha)),
                            "realized_reserve": realized, "best_estimate": best, "q_hat": q,
                            **{f"conf_{k}": v for k, v in out.items()},
                        })

    result = pd.DataFrame(records)
    result.to_csv(OUT_CONF, index=False, encoding="utf-8-sig")
    print(f"  → {OUT_CONF}  ({len(result)} rows)")
    return result


def build_benchmark(classical_raw, conf_result):
    print("\nBuilding benchmark table...")
    rows = []
    pos = classical_raw[classical_raw["realized_reserve"] > 0].copy()

    for label, cc, wc in [("Mack (raw log-normal)","mack_covered","mack_width"),
                           ("ODP Bootstrap (raw)",  "odp_covered", "odp_width")]:
        for alpha in ALPHA_LIST:
            c_, w_ = f"{cc}_{alpha}", f"{wc}_{alpha}"
            if c_ not in pos.columns: continue
            sub = pos[[c_, w_]].dropna()
            if len(sub) == 0: continue
            emp = sub[c_].mean()
            rows.append({"method": label, "type": "raw", "alpha": alpha,
                         "nominal": 1-alpha, "n": len(sub), "emp_coverage": emp,
                         "gap_pp": abs(emp-(1-alpha))*100, "median_width": sub[w_].median()})

    conf_pos = conf_result[conf_result["realized_reserve"] > 0].copy()
    for method, label in [("cl_conformal","CL+conformal"),
                           ("mack_conformal","Mack+conformal"),
                           ("odp_conformal","ODP+conformal")]:
        for variant in ["exact","empirical","weighted"]:
            sub_all = conf_pos[(conf_pos["method"]==method) & (conf_pos["conformal_variant"]==variant)]
            for alpha in ALPHA_LIST:
                s = sub_all[sub_all["alpha"]==alpha]
                if len(s) == 0: continue
                fin = s[s["conf_finite"]==1]; emp = s["conf_covered"].mean()
                rows.append({"method": f"{label} [{variant}]", "type": f"conformal_{variant}",
                             "alpha": alpha, "nominal": 1-alpha, "n": len(s),
                             "finite_rate": s["conf_finite"].mean(), "emp_coverage": emp,
                             "gap_pp": abs(emp-(1-alpha))*100,
                             "median_width": fin["conf_width"].median() if len(fin) else np.nan})

    ml_conf_path = RES_DIR / "cas_block_conformal_results.csv"
    if ml_conf_path.exists():
        ml = pd.read_csv(ml_conf_path)
        ml_pos = ml[ml["realized_reserve"] > 0]
        for mc, label in [("empirical_block","ML+conformal [empirical]"),
                           ("weighted_empirical_block","ML+conformal [weighted]")]:
            sub = ml_pos[ml_pos["method"]==mc]
            for alpha in ALPHA_LIST:
                s = sub[sub["alpha"]==alpha]; fin = s[s["finite_interval"]==1]
                if len(s) == 0: continue
                emp = s["covered"].mean()
                rows.append({"method": label, "type": "conformal_ml", "alpha": alpha,
                             "nominal": 1-alpha, "n": len(s),
                             "finite_rate": s["finite_interval"].mean(), "emp_coverage": emp,
                             "gap_pp": abs(emp-(1-alpha))*100,
                             "median_width": fin["width"].median() if len(fin) else np.nan})

    bench = pd.DataFrame(rows).sort_values(["alpha","method"]).reset_index(drop=True)
    bench.to_csv(OUT_BENCH, index=False, encoding="utf-8-sig")
    print(f"  → {OUT_BENCH}  ({len(bench)} rows)")
    return bench


def print_table(bench, alpha=0.05):
    sub = bench[bench["alpha"]==alpha]
    print(f"\n{'─'*76}\n  @ {(1-alpha)*100:.0f}% nominal\n{'─'*76}")
    print(f"  {'Method':<42} {'EmpCov':>7} {'Gap(pp)':>8} {'Med.Width':>11}")
    print(f"{'─'*76}")
    for _, r in sub.iterrows():
        c=r.get('emp_coverage',np.nan); g=r.get('gap_pp',np.nan); w=r.get('median_width',np.nan)
        print(f"  {r['method']:<42} {c*100:>6.1f}% {g:>8.2f} {w if np.isnan(w) else f'{w:>11,.0f}'}")
    print(f"{'─'*76}")


def main():
    if not CELLS_PATH.exists():
        sys.exit(f"ERROR: {CELLS_PATH} not found.")

    cells   = pd.read_csv(CELLS_PATH)
    rolling = pd.read_csv(ROLLING_PATH)
    cells["company"]   = cells["company"].astype(str)
    rolling["company"] = rolling["company"].astype(str)

    classical_raw = run_classical_pipeline(cells, rolling)
    conf_result   = run_classical_conformal(classical_raw)
    bench         = build_benchmark(classical_raw, conf_result)

    print("\n" + "="*70 + "\nRESULTS\n" + "="*70)
    for alpha in [0.10, 0.05]:
        print_table(bench, alpha)

    print(f"\nOutput files:")
    for f in [OUT_RAW, OUT_CONF, OUT_BENCH]:
        size = f"{f.stat().st_size/1024:.0f} KB" if f.exists() else "missing"
        print(f"  {f}  [{size}]")


if __name__ == "__main__":
    main()
