"""
Top-N best and worst predicted test patients of one run.

How "best/worst predicted" is measured (per patient, test set only):
  * per-patient C-index: among all comparable pairs that involve this patient
    (one patient died before the other), the fraction the model ordered correctly
    (shorter survival -> higher predicted risk). 1.0 = always right, 0.0 = always wrong.
  * rank error: |predicted risk rank - true risk rank| in percent (0 = perfect),
    where the true risk rank comes from OS (shortest survival = highest true risk).
  * group check: predicted group (Short/Long OS from the median predicted risk)
    vs. actual group (OS below / at-or-above the cohort median OS).
  * predicted OS (days), from the Cox model itself:
        lambda(t | V) = lambda0(t) * exp(beta * r)        r = predicted log hazard (risk score)
        S(t | V)      = exp(-Lambda0(t) * exp(beta * r))
        predicted OS  = median survival = first t with S(t | V) <= 0.5
    beta (calibration slope) and the Breslow baseline Lambda0(t) are estimated on the VALIDATION
    set (no test survival time is used). beta corrects the over-confident spread of the network's
    risk scores; with beta = 1 the formula is applied unchanged (use --beta 1).

Usage (Command Prompt):
    pip install pandas numpy
    python best_worst_patients.py --run "<run folder>" --clin "<clinical csv>" [--n 10]
Writes best_worst_patients.csv (all test patients, sorted) into the run folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run folder that contains predictions.csv")
ap.add_argument("--clin", required=True, help="UPENN-GBM_clinical_info_v2.1_cleaned.csv")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--beta", type=float, default=None,
                help="fix the calibration slope (e.g. 1 = raw Cox formula); default: fitted on validation")
a = ap.parse_args()

allp = pd.read_csv(Path(a.run) / "predictions.csv")
p = allp[allp["split"] == "test"].reset_index(drop=True)
t = p["time_days"].to_numpy(float)
e = p["event"].to_numpy(int)
r = p["log_hazard"].to_numpy(float)

# per-patient concordance
n = len(p)
conc = np.zeros(n)
pairs = np.zeros(n)
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        # comparable pair: the one with the shorter time must have died
        if t[i] < t[j] and e[i] == 1:
            s = 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
        elif t[j] < t[i] and e[j] == 1:
            s = 1.0 if r[j] > r[i] else 0.5 if r[i] == r[j] else 0.0
        else:
            continue
        conc[i] += s
        pairs[i] += 1
p["patient_cindex"] = np.where(pairs > 0, conc / np.maximum(pairs, 1), np.nan)

# rank error (both ranks in 0..100 %, 100 = highest risk)
p["pred_risk_rank_%"] = 100 * pd.Series(r).rank(pct=True)
p["true_risk_rank_%"] = 100 * pd.Series(-t).rank(pct=True)
p["rank_error_%"] = (p["pred_risk_rank_%"] - p["true_risk_rank_%"]).abs()

# predicted OS in days from the Cox formula (validation set = calibration set)
def fit_beta(tt, ee, rr, iters=50):
    """1-D Cox regression of survival on the risk score (Breslow ties), Newton-Raphson. Returns beta, SE."""
    order = np.argsort(-tt); tt, ee, rr = tt[order], ee[order], rr[order]
    b = 0.0
    for _ in range(iters):
        w = np.exp(b * rr)
        s0 = np.cumsum(w); s1 = np.cumsum(w * rr); s2 = np.cumsum(w * rr * rr)
        # risk set of each subject = everyone with time >= its time (ties: take the last index with equal time)
        last = np.searchsorted(-tt, -tt, side="right") - 1
        S0, S1, S2 = s0[last], s1[last], s2[last]
        g = np.sum(ee * (rr - S1 / S0)); h = -np.sum(ee * (S2 / S0 - (S1 / S0) ** 2))
        step = g / h; b -= step
        if abs(step) < 1e-10: break
    return b, np.sqrt(-1.0 / h)

def breslow(tt, ee, rr, b):
    ut = np.unique(tt[ee == 1])
    dH = [((tt == u) & (ee == 1)).sum() / np.exp(b * rr[tt >= u]).sum() for u in ut]
    return ut, np.cumsum(dH)

vt = allp.loc[allp["split"] == "val", "time_days"].to_numpy(float)
ve = allp.loc[allp["split"] == "val", "event"].to_numpy(int)
vr = allp.loc[allp["split"] == "val", "log_hazard"].to_numpy(float)
if a.beta is None:
    beta, beta_se = fit_beta(vt, ve, vr)
else:
    beta, beta_se = a.beta, float("nan")
ut, H0 = breslow(vt, ve, vr, beta)

def median_os(ri):
    S = np.exp(-H0 * np.exp(beta * ri))
    k = np.where(S <= 0.5)[0]
    return float(ut[k[0]]) if len(k) else np.nan       # NaN = median not reached within follow-up

p["pred_OS_days"] = [median_os(x) for x in r]
p["abs_error_days"] = (p["pred_OS_days"] - p["time_days"]).abs()

# predicted vs actual group
c = pd.read_csv(a.clin, encoding="utf-8-sig")
os_cut = c["Survival_from_surgery_days_UPDATED"].median()
p["pred_group"] = np.where(r > np.median(r), "Short OS", "Long OS")
p["true_group"] = np.where(t < os_cut, "Short OS", "Long OS")
p["group_correct"] = p["pred_group"] == p["true_group"]

keep = [k for k in ["ID", "Gender", "Age_at_scan_years", "IDH1", "MGMT", "KPS", "GTR_over90percent"]
        if k in c.columns]
p = p.merge(c[keep], on="ID", how="left")

cols = ["ID", "time_days", "pred_OS_days", "abs_error_days", "log_hazard", "patient_cindex", "rank_error_%",
        "pred_group", "true_group", "group_correct"] + keep[1:]
p = p.sort_values(["patient_cindex", "rank_error_%"], ascending=[False, True])
p[cols].to_csv(Path(a.run) / "best_worst_patients.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
fmt = {"patient_cindex": "{:.3f}".format, "rank_error_%": "{:.1f}".format,
       "log_hazard": "{:.3f}".format, "pred_OS_days": "{:.0f}".format, "abs_error_days": "{:.0f}".format}
print(f"Test patients: {n} | OS cut-off for true group: {os_cut:.0f} days | "
      f"group accuracy: {p['group_correct'].mean() * 100:.1f}%")
nr = int(p["pred_OS_days"].isna().sum())
print(f"Cox formula: beta = {beta:.3f}" + (f" (SE {beta_se:.3f})" if beta_se == beta_se else " (fixed)")
      + f" | baseline from {len(vt)} validation patients | predicted OS: median abs error "
      f"{np.nanmedian(p['abs_error_days']):.0f} d, mean {np.nanmean(p['abs_error_days']):.0f} d"
      + (f" | median not reached for {nr} patients" if nr else ""))
print(f"\n=== {a.n} BEST predicted patients ===")
print(p[cols].head(a.n).to_string(index=False, formatters=fmt))
print(f"\n=== {a.n} WORST predicted patients ===")
print(p[cols].tail(a.n).iloc[::-1].to_string(index=False, formatters=fmt))
print(f"\nFull sorted list saved to: {Path(a.run) / 'best_worst_patients.csv'}")
