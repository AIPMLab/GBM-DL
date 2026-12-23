#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
4 x 4 p-value images of the risk scores, one subfigure per encoder, read from the ORIGINAL
single-backbone run folders (each folder has the predictions.csv written by the training script).

For each encoder, every sequence gives one risk-score vector r (log_hazard) of the test patients.
Each pair of vectors is compared with a paired test on the same patients
(Wilcoxon signed-rank by default, or a paired t-test), and the 4 x 4 matrix of p-values is shown
as -log10(p): darker = more significant difference.

--seq gives one folder pattern per sequence; {enc} is replaced by each encoder key:
    --seq "T1=Runs\Shazmina\T1_single\v1_T1_{enc}"
--enc gives the encoders as key=label pairs (default: the 6 encoders of the paper):
    resnet18=3D-ResNet-18 resnet50=3D-ResNet-50 resnet101=3D-ResNet-101
    swin3d_t=Swin-3D-T swin3d_s=Swin-3D-S swin3d_b=Swin-3D-B

Values compared (--value):
    log_hazard : the raw risk score r of predictions.csv (default)
    p_death    : probability of death by --t days; a Cox model with r as the only covariate is fitted on
                 the validation rows (beta by Newton-Raphson, Breslow baseline), as in dca_survival.py,
                 which puts the risks of different networks on one common scale
    --zscore   : standardise each risk vector (mean 0, SD 1) before testing

Usage (one line, Windows):
  python risk_pvalue_matrix.py --out risk_pvalues --seq "T1=Runs\Shazmina\T1_single\v1_T1_{enc}" --seq "T1GD=Runs\Shazmina\T1GD_single\v1T1GD_{enc}" --seq "T2=Runs\Shazmina\T2_single\v1T2_{enc}" --seq "FLAIR=Runs\Shazmina\FLAIR_single\v1FLAIR_{enc}"
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.stats import wilcoxon, ttest_rel

STAR_COLOR = "#00C853"          # green significance star (p < 0.05)

DEFAULT_ENC = ["resnet18=3D-ResNet-18", "resnet50=3D-ResNet-50", "resnet101=3D-ResNet-101",
               "swin3d_t=Swin-3D-T", "swin3d_s=Swin-3D-S", "swin3d_b=Swin-3D-B"]


# ---- calibration on the validation rows (same as dca_survival.py) ----
def fit_beta(t, e, r, iters=50):
    order = np.argsort(-t)
    t, e, r = t[order], e[order], r[order]
    last = np.searchsorted(-t, -t, side="right") - 1
    beta = 0.0
    for _ in range(iters):
        w = np.exp(beta * r)
        S0, S1, S2 = np.cumsum(w)[last], np.cumsum(w * r)[last], np.cumsum(w * r * r)[last]
        m = S1 / S0
        g, h = np.sum(e * (r - m)), np.sum(e * (S2 / S0 - m * m))
        if h <= 1e-12:
            break
        step = g / h
        beta += step
        if abs(step) < 1e-9:
            break
    return beta


def H0_at(t, e, r, beta, T):
    w = np.exp(beta * r)
    ut = np.unique(t[(e == 1) & (t <= T)])
    return float(sum(((t == u) & (e == 1)).sum() / w[t >= u].sum() for u in ut))


def load_vector(folder, value, T):
    df = pd.read_csv(Path(folder) / "predictions.csv")
    te = df[df["split"] == "test"].sort_values("ID")
    r = te["log_hazard"].to_numpy(float)
    if value == "p_death":
        va = df[df["split"] == "val"]
        vt, ve, vr = va["time_days"].to_numpy(float), va["event"].to_numpy(int), va["log_hazard"].to_numpy(float)
        b = fit_beta(vt, ve, vr)
        r = 1.0 - np.exp(-H0_at(vt, ve, vr, b, T) * np.exp(b * r))
    return te["ID"].to_numpy(), r


def main():
    ap = argparse.ArgumentParser(description="4x4 p-value images of risk scores per encoder")
    ap.add_argument("--seq", action="append", required=True,
                    help='"Sequence=folder pattern with {enc}", e.g. "T1=Runs\\T1_single\\v1_T1_{enc}"')
    ap.add_argument("--enc", nargs="+", default=DEFAULT_ENC, help="encoder key=label pairs")
    ap.add_argument("--value", default="log_hazard", choices=["log_hazard", "p_death"])
    ap.add_argument("--t", type=float, default=389, help="horizon in days for --value p_death")
    ap.add_argument("--test", default="wilcoxon", choices=["wilcoxon", "ttest"])
    ap.add_argument("--zscore", action="store_true")
    ap.add_argument("--vmax", type=float, default=None, help="top of the colour scale in -log10(p)")
    ap.add_argument("--out", default="risk_pvalues")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--font", type=float, default=10)
    a = ap.parse_args()

    SEQ, PAT = [], {}
    for s in a.seq:
        n, p = s.split("=", 1)
        SEQ.append(n.strip()); PAT[n.strip()] = p.strip().strip('"')
    ENC = [tuple(x.split("=", 1)) for x in a.enc]
    k = len(SEQ)

    rows, mats = [], {}
    for key, label in ENC:
        vec = {}
        for s in SEQ:
            folder = PAT[s].replace("{enc}", key)
            vec[s] = load_vector(folder, a.value, a.t)
        ids = vec[SEQ[0]][0]
        for s in SEQ:
            if len(vec[s][0]) != len(ids) or not (vec[s][0] == ids).all():
                raise SystemExit(f"{label}: {s} does not have the same test patients as {SEQ[0]}")
        r = {s: vec[s][1] for s in SEQ}
        if a.zscore:
            r = {s: (v - v.mean()) / v.std() for s, v in r.items()}
        P = np.ones((k, k))
        for i, j in itertools.combinations(range(k), 2):
            x, y = r[SEQ[i]], r[SEQ[j]]
            p = wilcoxon(x, y).pvalue if a.test == "wilcoxon" else ttest_rel(x, y).pvalue
            P[i, j] = P[j, i] = p
            rows.append(dict(encoder=label, seq_a=SEQ[i], seq_b=SEQ[j], n=len(x),
                             median_a=np.median(x), median_b=np.median(y), median_diff=np.median(x - y),
                             p=p, neglog10p=-np.log10(max(p, 1e-300))))
        mats[label] = P
        print(f"{label}: n = {len(ids)} test patients")

    R = pd.DataFrame(rows)
    R.to_csv(a.out + ".csv", index=False)
    print(R[["encoder", "seq_a", "seq_b", "p", "neglog10p"]].round(4).to_string(index=False))

    # ---- figure: one 4 x 4 image of -log10(p) per encoder ----
    F = a.font
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": F, "pdf.fonttype": 42})
    cmap = LinearSegmentedColormap.from_list("sig", ["#F7FBFF", "#9ECAE1", "#3182BD", "#08306B"])
    allv = -np.log10(np.clip(np.concatenate([m.ravel() for m in mats.values()]), 1e-300, 1))
    vmax = a.vmax or max(3.0, float(np.ceil(allv.max())))
    norm = Normalize(0, vmax)
    labels = [lab for _, lab in ENC]
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(a.width, a.width * 0.88 / ncols * nrows + 0.35), squeeze=False)
    for n, lab in enumerate(labels):
        ax = axes[n // ncols][n % ncols]
        P = mats[lab]
        L = -np.log10(np.clip(P, 1e-300, 1))
        Lshow = L.copy()
        Lshow[np.triu_indices(k, 1)] = np.nan                     # upper triangle = repeat of the lower one
        ax.imshow(np.ma.masked_invalid(Lshow), cmap=cmap, norm=norm)
        for i in range(k):
            for j in range(k):
                if j > i:
                    continue                                       # upper triangle left empty
                if i == j:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=F - 1, color="#777777")
                    continue
                p = P[i, j]
                txt = "<.001" if p < 0.001 else f"{p:.3f}"
                sig = p < 0.05
                ax.text(j - (0.07 if sig else 0), i, txt, ha="center", va="center", fontsize=F - 2,
                        color="white" if L[i, j] > 0.55 * vmax else "black",
                        fontweight="bold" if sig else "normal")
                if sig:                                            # significance star in green
                    ax.text(j + 0.30, i - 0.04, "*", ha="left", va="center", fontsize=F + 1,
                            color=STAR_COLOR, fontweight="bold")
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels(SEQ, fontsize=F - 1.5); ax.set_yticklabels(SEQ, fontsize=F - 1.5)
        ax.set_xlim(-.5, k - .5); ax.set_ylim(k - .5, -.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(lab, fontsize=F, fontweight="bold", pad=3)
    for n in range(len(labels), nrows * ncols):
        axes[n // ncols][n % ncols].axis("off")
    fig.tight_layout(rect=(0, 0, 0.88, 1), h_pad=0.4, w_pad=0.3)
    cax = fig.add_axes([0.895, 0.15, 0.016, 0.70])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.ax.axhline(-np.log10(0.05), color="#D55E00", lw=1.4)          # p = 0.05
    cb.set_label(r"$-\log_{10}(p)$", fontsize=F - 1)
    cb.ax.tick_params(labelsize=F - 2)
    fig.savefig(a.out + ".png", dpi=600)
    fig.savefig(a.out + ".pdf")
    print("saved", a.out + ".png | .pdf | .csv")


if __name__ == "__main__":
    main()
