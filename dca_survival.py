#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Decision curve analysis (DCA) for Cox survival models at a fixed time horizon.

For each run folder (must contain predictions.csv with columns
split, ID, time_days, event, log_hazard):
  1. On the VALIDATION patients, fit a one-covariate Cox model
         h(t | r) = h0(t) * exp(beta * r),   r = log_hazard
     (beta by Newton-Raphson, baseline cumulative hazard by Breslow).
  2. For each TEST patient, predicted probability of death by T days:
         p = 1 - exp( -H0(T) * exp(beta * r) )
  3. Net benefit at threshold pt (test set):
         NB(pt) = TP/n - FP/n * pt / (1 - pt)
     where "positive" = p >= pt and "event" = died by T.
     Test patients censored before T are excluded (a warning is printed).
  4. Reference curves: all patients assumed to die by T ("treat all"),
     no patient assumed to die by T ("treat none"); labels set by --label-all / --label-none.

Outputs (in --out folder):
  DCA_<T>d.png / .pdf          decision curves
  DCA_<T>d_net_benefit.csv      net benefit at every threshold
  DCA_<T>d_predicted_prob.csv   predicted probability per test patient and model

Usage (Windows example):
  python dca_survival.py --t 365 --out DCA ^
      --run "FLAIR (Swin-3D-B)=runs\\v1FLAIR_swin3d_b" ^
      --run "Age + Gender=runs\\v1combine_age_gender" ^
      --run "Age=runs\\v1combine_age" ^
      --run "Gender=runs\\v1combine_gender"

Dependencies: numpy, pandas, matplotlib (no lifelines needed).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#D55E00", "#CC79A7", "#0072B2", "#009E73", "#E69F00",
          "#56B4E9", "#8C564B", "#7F7F7F"]          # one per model, in --run order


# ---------------------------------------------------------------------------
# Cox model with one covariate (the risk score) on the validation set
# ---------------------------------------------------------------------------

def fit_beta(t, e, r, iters=50):
    """Newton-Raphson for the Cox partial likelihood (Breslow ties)."""
    order = np.argsort(-t)                       # descending time -> cumulative sums = risk sets
    t, e, r = t[order], e[order], r[order]
    beta = 0.0
    for _ in range(iters):
        w = np.exp(beta * r)
        S0, S1, S2 = np.cumsum(w), np.cumsum(w * r), np.cumsum(w * r * r)
        # with tied times the risk set includes everyone with t_j >= t_i -> last index of that time
        last = np.searchsorted(-t, -t, side="right") - 1   # -t is ascending
        S0, S1, S2 = S0[last], S1[last], S2[last]
        m = S1 / S0
        g = np.sum(e * (r - m))                  # gradient
        h = np.sum(e * (S2 / S0 - m * m))        # minus curvature (information)
        if h <= 1e-12:
            break
        step = g / h
        beta += step
        if abs(step) < 1e-9:
            break
    se = 1.0 / np.sqrt(h) if h > 1e-12 else float("nan")
    return beta, se


def breslow_H0(t, e, r, beta):
    """Breslow estimate of the baseline cumulative hazard; returns (event times, H0)."""
    w = np.exp(beta * r)
    ut = np.unique(t[e == 1])
    dH = np.array([((t == u) & (e == 1)).sum() / w[t >= u].sum() for u in ut])
    return ut, np.cumsum(dH)


def H0_at(ut, H0, T):
    i = np.searchsorted(ut, T, side="right") - 1
    return float(H0[i]) if i >= 0 else 0.0


# ---------------------------------------------------------------------------
# Net benefit
# ---------------------------------------------------------------------------

def net_benefit(y, p, pt):
    n = len(y)
    pos = p >= pt
    tp = np.sum(pos & (y == 1))
    fp = np.sum(pos & (y == 0))
    return tp / n - fp / n * pt / (1.0 - pt)


def main():
    ap = argparse.ArgumentParser(description="Decision curve analysis for Cox survival runs")
    ap.add_argument("--run", action="append", required=True,
                    help='"Label=path\\to\\run_folder" (repeat for each model)')
    ap.add_argument("--t", type=float, default=389.0, help="time horizon in days (default 365)")
    ap.add_argument("--pt-min", type=float, default=0.05)
    ap.add_argument("--pt-max", type=float, default=0.80)
    ap.add_argument("--pt-step", type=float, default=0.01)
    ap.add_argument("--out", type=str, default="DCA", help="output folder")
    ap.add_argument("--label-all", type=str, default=None,
                    help='legend label of the "treat all" line (default: "All patients: death within T days")')
    ap.add_argument("--label-none", type=str, default=None,
                    help='legend label of the "treat none" line (default: "No patient: death within T days")')
    args = ap.parse_args()

    T = args.t
    LA = args.label_all or f"All patients: death within {T:.0f} days"
    LN = args.label_none or f"No patient: death within {T:.0f} days"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pts = np.round(np.arange(args.pt_min, args.pt_max + 1e-9, args.pt_step), 4)

    curves, probs, y_ref = {}, [], None
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f'--run must be "Label=path", got: {item}')
        label, folder = item.split("=", 1)
        label, folder = label.strip(), Path(folder.strip().strip('"'))
        df = pd.read_csv(folder / "predictions.csv")
        va = df[df["split"] == "val"]
        te = df[df["split"] == "test"].copy()

        # 1) Cox on validation: beta + baseline hazard
        vt, ve, vr = (va["time_days"].to_numpy(float), va["event"].to_numpy(int),
                      va["log_hazard"].to_numpy(float))
        beta, se = fit_beta(vt, ve, vr)
        ut, H0 = breslow_H0(vt, ve, vr, beta)
        H0T = H0_at(ut, H0, T)

        # 2) predicted probability of death by T for test patients
        r = te["log_hazard"].to_numpy(float)
        te["p_death"] = 1.0 - np.exp(-H0T * np.exp(beta * r))

        # outcome by T; drop patients censored before T (status unknown at T)
        t, e = te["time_days"].to_numpy(float), te["event"].to_numpy(int)
        known = ~((t <= T) & (e == 0))
        if (~known).sum():
            print(f"  [WARN] {label}: {(~known).sum()} test patients censored before {T:.0f} d excluded")
        y = ((t <= T) & (e == 1)).astype(int)[known]
        p = te["p_death"].to_numpy()[known]

        curves[label] = [net_benefit(y, p, pt) for pt in pts]
        probs.append(te.assign(model=label)[["model", "ID", "time_days", "event", "log_hazard", "p_death"]])
        y_ref = y if y_ref is None else y_ref
        print(f"{label}: beta = {beta:.3f} (SE {se:.3f}) | H0({T:.0f}) = {H0T:.3f} | "
              f"predicted p range {p.min():.3f}-{p.max():.3f} | n = {len(y)}, deaths by {T:.0f} d = {y.sum()}")

    # 3) reference curves
    prev = y_ref.mean()
    curves[LA] = [prev - (1 - prev) * pt / (1 - pt) for pt in pts]
    curves[LN] = [0.0] * len(pts)
    R = pd.DataFrame(curves, index=pts)
    R.index.name = "threshold_probability"
    tag = f"{T:.0f}d"
    R.round(5).to_csv(out / f"DCA_{tag}_net_benefit.csv")
    pd.concat(probs).to_csv(out / f"DCA_{tag}_predicted_prob.csv", index=False)

    # summary: where each model beats both reference strategies
    ref = np.maximum(R[LA].to_numpy(), 0.0)
    print("\nThresholds where the model beats both reference lines:")
    for label in R.columns[:-2]:
        win = pts[R[label].to_numpy() > ref + 1e-9]
        print(f"  {label:<40s} " + (f"{win.min():.2f}-{win.max():.2f}" if len(win) else "none"))

    # 4) plot
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 15})
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for i, label in enumerate(R.columns[:-2]):
        ax.plot(pts, R[label], color=COLORS[i % len(COLORS)], lw=3.2, label=label)
    ax.plot(pts, R[LA], color="#555555", ls="--", lw=2.2, label=LA)
    ax.plot(pts, R[LN], color="#000000", ls=":", lw=2.2, label=LN)
    ax.set_xlim(pts.min(), pts.max())
    ax.set_ylim(-0.05, max(0.45, float(np.nanmax(R.values)) + 0.03))
    ax.set_xlabel(f"Threshold probability (death within {T:.0f} days)")
    ax.set_ylabel("Net benefit")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=False, fontsize=12.5, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / f"DCA_{tag}.png", dpi=300)
    plt.savefig(out / f"DCA_{tag}.pdf")
    print(f"\nSaved: {out / f'DCA_{tag}.png'} | .pdf | _net_benefit.csv | _predicted_prob.csv")


if __name__ == "__main__":
    main()
