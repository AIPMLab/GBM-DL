#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Combine several DCA results (one per sequence) into one 2 x 2 figure, one panel per sequence.

Reads the DCA_<T>d_net_benefit.csv files written by dca_survival.py.
Each panel is titled with its sequence name and has its own legend (upper right), like dca_survival.py.

Paper mode (recommended for the manuscript): --width 7.0 --font 10 draws the figure at its printed
size, so 10 means 10 pt on the page; one shared legend sits above the panels.

Usage (one line):
  python combine_dca.py --out DCA\DCA_all_sequences ^
      --seq "T1=DCA\DCA_T1\DCA_389d_net_benefit.csv" --seq "T1GD=DCA\DCA_T1GD\DCA_389d_net_benefit.csv" ^
      --seq "T2=DCA\DCA_T2\DCA_389d_net_benefit.csv" --seq "FLAIR=DCA\DCA_FLAIR\DCA_389d_net_benefit.csv"
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# same colours, in the same column order, as dca_survival.py
COLORS = ["#D55E00", "#CC79A7", "#0072B2", "#009E73", "#E69F00",
          "#56B4E9", "#8C564B", "#7F7F7F"]


def main():
    ap = argparse.ArgumentParser(description="Combine DCA curves of several sequences into one figure")
    ap.add_argument("--seq", action="append", required=True, help='"Name=path\\to\\DCA_<T>d_net_benefit.csv"')
    ap.add_argument("--out", default="DCA_all_sequences", help="output file name without extension")
    ap.add_argument("--ncols", type=int, default=2)
    ap.add_argument("--letters", action="store_true", help="prefix panel titles with (a), (b), ...")
    ap.add_argument("--ymin", type=float, default=-0.05)
    ap.add_argument("--font", type=float, default=22, help="base font size (default 22)")
    ap.add_argument("--legend-font", type=float, default=17)
    ap.add_argument("--horizon", default=None, help='days for the x label, e.g. 389 (default: read from the column names)')
    ap.add_argument("--width", type=float, default=None,
                    help="PAPER MODE: real printed width of the figure in inches (e.g. 7.0 for a full text "
                         "width). Fonts are then real point sizes on the page; one shared legend goes above "
                         "the panels so it never covers a curve. Use with --font 10 for 10 pt text.")
    ap.add_argument("--panel-ratio", type=float, default=0.78, help="paper mode: panel height / width")
    args = ap.parse_args()

    seqs = []
    for s in args.seq:
        name, path = s.split("=", 1)
        seqs.append((name.strip(), pd.read_csv(path.strip().strip('"'), index_col=0)))

    # model columns in a fixed order; reference columns found by name
    first = seqs[0][1]
    ref_all = [c for c in first.columns if c.lower().startswith(("all patients", "treat all"))][0]
    ref_none = [c for c in first.columns if c.lower().startswith(("no patient", "treat none"))][0]
    order = [c for c in first.columns if c not in (ref_all, ref_none)]
    colors = {m: COLORS[i % len(COLORS)] for i, m in enumerate(order)}

    ymax = max(float(np.nanmax(df[order + [ref_all]].values)) for _, df in seqs)
    n = len(seqs)
    ncols = min(args.ncols, n)
    nrows = math.ceil(n / ncols)

    import re
    hz = args.horizon or (re.search(r"within (\d+) days", ref_all) or [None, None])[1]
    xlab = f"Threshold probability (death within {hz} days)" if hz else "Threshold probability"
    if args.width:
        return paper_figure(args, seqs, order, colors, ref_all, ref_none, ymax, nrows, ncols, hz)
    F = args.font
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": F, "axes.labelsize": F, "xtick.labelsize": F - 1,
                         "ytick.labelsize": F - 1})
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5 * ncols, 8.0 * nrows), squeeze=False)
    for k, (name, df) in enumerate(seqs):
        ax = axes[k // ncols][k % ncols]
        pts = df.index.values
        for m in order:
            ax.plot(pts, df[m], color=colors[m], lw=3.6, label=m)
        ax.plot(pts, df[ref_all], color="#555555", ls="--", lw=2.6, label=ref_all)
        ax.plot(pts, df[ref_none], color="#000000", ls=":", lw=2.6, label=ref_none)
        ax.legend(frameon=False, fontsize=args.legend_font, loc="upper right")
        ax.set_xlim(pts.min(), pts.max())
        ax.set_ylim(args.ymin, ymax * 1.32)   # head-room so the legend sits above the curves
        title = f"({chr(97 + k)}) {name}" if args.letters else name
        ax.set_title(title, fontsize=F + 6, fontweight="bold")
        ax.set_xlabel(xlab)
        ax.set_ylabel("Net benefit")
        ax.tick_params(labelleft=True)
        ax.grid(alpha=0.25, ls="--")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    fig.tight_layout(h_pad=2.5, w_pad=3.0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {out.with_suffix('.png')} | {out.with_suffix('.pdf')}")


def paper_figure(args, seqs, order, colors, ref_all, ref_none, ymax, nrows, ncols, hz):
    """Figure drawn at its printed size: font sizes are true points on the page."""
    from matplotlib.lines import Line2D
    F = args.font
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": F, "axes.labelsize": F, "xtick.labelsize": F - 1,
                         "ytick.labelsize": F - 1, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                         "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42})
    W = args.width
    pw = W / ncols
    legend_h = 0.30                                  # inches reserved on top for the shared legend
    H = nrows * pw * args.panel_ratio + legend_h
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, H), squeeze=False, sharex=False, sharey=True)
    lw, lw_ref = 1.5, 1.1
    for k, (name, df) in enumerate(seqs):
        r, c = divmod(k, ncols)
        ax = axes[r][c]
        pts = df.index.values
        for m in order:
            ax.plot(pts, df[m], color=colors[m], lw=lw)
        ax.plot(pts, df[ref_all], color="#555555", ls="--", lw=lw_ref)
        ax.plot(pts, df[ref_none], color="#000000", ls=":", lw=lw_ref)
        ax.set_xlim(pts.min(), pts.max())
        ax.set_ylim(args.ymin, ymax + 0.03)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_xticklabels(["0.1", "", "0.3", "", "0.5", "", "0.7", ""])   # every other label: no crowding
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.tick_params(labelleft=True)                                       # values on every panel
        title = f"({chr(97 + k)}) {name}" if args.letters else name
        ax.set_title(title, fontsize=F, fontweight="bold", pad=3)
        if r == nrows - 1:
            ax.set_xlabel("Threshold probability")
        if c == 0:
            ax.set_ylabel("Net benefit")
        ax.grid(alpha=0.25, ls="--", lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for k in range(len(seqs), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    days = f" within {hz} days" if hz else ""
    handles = [Line2D([], [], color=colors[m], lw=lw + 0.3, label=m) for m in order]
    handles += [Line2D([], [], color="#555555", ls="--", lw=lw_ref + 0.2, label=f"All patients (death{days})"),
                Line2D([], [], color="#000000", ls=":", lw=lw_ref + 0.2, label="No patient")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=F - 1,
               handlelength=1.8, columnspacing=1.1, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_h / H), h_pad=0.8, w_pad=0.6)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Saved (paper mode, {W:.2f} x {H:.2f} in, {F:g} pt): {out.with_suffix('.png')} | {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
