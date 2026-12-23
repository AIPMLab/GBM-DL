#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UPENN-GBM dataset audit: clinical table + MRI volumes + tumor masks.

Reads the same folders as UPENN-baseline-refined-WU-v2/v3.py and writes, into --out (default dataset_audit/):

  clinical_columns.csv   one row per clinical column: type, missing, unique values, mean/SD/min/quartiles/max
                         or the most frequent values
  image_stats.csv        one row per case x sequence (T1, FLAIR, T1GD, T2): shape, voxel size, orientation,
                         data type, NaN/Inf, brain fraction, intensity percentiles inside the brain,
                         brain bounding box, same grid as T1 or not
  case_summary.csv       one row per case: clinical values used by the model, files present, grids equal,
                         tumor volumes per label (cc), tumor centroid, share of the tumor inside the v2
                         center crop (96 mm cube at the brain centre) and inside a tumor-centred 96 mm cube,
                         and whether the case is used by the training script
  dataset_report.md      the numbers above summarised, with every check that failed

Only numpy + nibabel are needed (no MONAI, no GPU). Runs in parallel over cases.

Usage (from the project folder):
    python dataset_audit.py
    python dataset_audit.py --workers 8 --out dataset_audit
    python dataset_audit.py --limit 20            # quick test on 20 cases
    python dataset_audit.py --seg-suffix automated_approx_segm
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR / "data" / "Upenn-GBM-image"
CLIN_CSV = DATA_ROOT / "UPENN-GBM_clinical_info_v2.1_cleaned.csv"
MODALITIES = ("T1", "FLAIR", "T1GD", "T2")
SEG_SUFFIX = "segm"
ROI_MM = 96.0                       # v2/v3 crop edge in mm (96 voxels at 1 mm)

COL_ID = "ID"
COL_TIME = "Survival_from_surgery_days_UPDATED"
COL_STATUS = "Survival_Status"
COL_CENSOR = "Survival_Censor"
COL_IDH = "IDH1"
COL_AGE = "Age_at_scan_years"

# UPenn-GBM / BraTS-style labels (checked against what the masks really contain)
LABEL_NAMES = {1: "necrosis", 2: "edema", 4: "enhancing"}


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_float(x):
    try:
        v = float(str(x).strip())
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 1. Clinical table
# ---------------------------------------------------------------------------

def column_summary(rows, col):
    vals = [(r.get(col) or "").strip() for r in rows]
    n = len(vals)
    missing = sum(v == "" or v.lower() in ("na", "n/a", "nan", "none", "unknown", "not available") for v in vals)
    present = [v for v in vals if v != "" and v.lower() not in ("na", "n/a", "nan", "none", "unknown", "not available")]
    nums = [to_float(v) for v in present]
    num_ok = [v for v in nums if v is not None]
    out = dict(column=col, n_rows=n, n_missing=missing, pct_missing=round(100.0 * missing / max(n, 1), 1),
               n_unique=len(set(present)))
    if present and len(num_ok) >= 0.9 * len(present):
        a = np.array(num_ok, dtype=float)
        out.update(type="numeric", mean=round(a.mean(), 3), sd=round(a.std(ddof=1), 3) if len(a) > 1 else "",
                   min=round(a.min(), 3), q1=round(np.percentile(a, 25), 3), median=round(np.median(a), 3),
                   q3=round(np.percentile(a, 75), 3), max=round(a.max(), 3), top_values="")
    else:
        top = Counter(present).most_common(8)
        out.update(type="categorical", mean="", sd="", min="", q1="", median="", q3="", max="",
                   top_values="; ".join(f"{k} ({v})" for k, v in top))
    return out


def event_of(r):
    status = (r.get(COL_STATUS) or "").strip().lower()
    cens = (r.get(COL_CENSOR) or "").strip().lower()
    if "deceas" in status or "dead" in status:
        return 1
    if "alive" in status or "living" in status or "censor" in status or "censor" in cens:
        return 0
    return None


def harrell_c(time_, event, risk):
    t, e, r = (np.asarray(v, dtype=float) for v in (time_, event, risk))
    comp = (e[:, None] == 1) & (t[:, None] < t[None, :])
    if comp.sum() == 0:
        return float("nan")
    conc = (r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :])
    return float((conc * comp).sum() / comp.sum())


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------------
# 2. One case: all sequences + mask
# ---------------------------------------------------------------------------

def bbox(mask):
    idx = np.argwhere(mask)
    if idx.size == 0:
        return None, None
    return idx.min(0), idx.max(0) + 1


def cube_fraction(tumor, center_vox, half_vox):
    """Share of tumor voxels inside the axis-aligned cube centre +- half (voxels, per axis)."""
    n = tumor.sum()
    if n == 0:
        return float("nan")
    lo = np.maximum(np.floor(center_vox - half_vox).astype(int), 0)
    hi = np.minimum(np.ceil(center_vox + half_vox).astype(int), np.array(tumor.shape))
    inside = tumor[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].sum()
    return float(inside / n)


def audit_case(cid, img_dir, seg_suffix):
    import nibabel as nib
    img_dir = Path(img_dir)
    rows, case = [], dict(ID=cid)
    ref_shape, ref_affine = None, None
    brain_union = None
    spacing_ref = None
    problems = []
    for m in MODALITIES:
        p = img_dir / f"{cid}_{m}.nii.gz"
        r = dict(ID=cid, sequence=m, file_exists=p.exists())
        if not p.exists():
            problems.append(f"missing {m}")
            rows.append(r)
            continue
        try:
            im = nib.load(str(p))
            a = np.asanyarray(im.dataobj).astype(np.float32)
            if a.ndim == 4 and a.shape[-1] == 1:
                a = a[..., 0]
            zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
            ax = "".join(nib.aff2axcodes(im.affine))
            n_nan = int(np.isnan(a).sum()); n_inf = int(np.isinf(a).sum())
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            brain = a != 0
            v = a[brain]
            lo, hi = bbox(brain)
            ext_mm = ((hi - lo) * np.array(zooms)).round(1).tolist() if lo is not None else None
            same_grid = ""
            if ref_shape is None:
                ref_shape, ref_affine, spacing_ref = a.shape, im.affine, zooms
            else:
                same_grid = bool(a.shape == ref_shape and np.allclose(im.affine, ref_affine, atol=1e-3))
                if not same_grid:
                    problems.append(f"{m} grid differs from {MODALITIES[0]}")
            brain_union = brain if brain_union is None or brain_union.shape != brain.shape else (brain_union | brain)
            r.update(shape="x".join(map(str, a.shape)), spacing_mm="x".join(f"{z:.3g}" for z in zooms),
                     orientation=ax, dtype=str(im.get_data_dtype()), n_nan=n_nan, n_inf=n_inf,
                     brain_fraction=round(float(brain.mean()), 4),
                     brain_extent_mm="x".join(map(str, ext_mm)) if ext_mm else "",
                     n_negative=int((v < 0).sum()),
                     min=round(float(v.min()), 3) if v.size else "", max=round(float(v.max()), 3) if v.size else "",
                     mean=round(float(v.mean()), 3) if v.size else "", sd=round(float(v.std()), 3) if v.size else "",
                     p1=round(float(np.percentile(v, 1)), 3) if v.size else "",
                     p50=round(float(np.percentile(v, 50)), 3) if v.size else "",
                     p99=round(float(np.percentile(v, 99)), 3) if v.size else "",
                     same_grid_as_T1=same_grid)
            if v.size == 0:
                problems.append(f"{m} all zero")
            if n_nan or n_inf:
                problems.append(f"{m} NaN/Inf")
        except Exception as ex:
            r.update(error=f"{type(ex).__name__}: {ex}")
            problems.append(f"{m} unreadable")
        rows.append(r)

    # ---- tumor mask ----
    sp = img_dir / f"{cid}_{seg_suffix}.nii.gz" if seg_suffix else None
    case["mask_exists"] = bool(sp and sp.exists())
    if case["mask_exists"]:
        try:
            sm = nib.load(str(sp))
            s = np.rint(np.asanyarray(sm.dataobj)).astype(np.int16)
            if s.ndim == 4 and s.shape[-1] == 1:
                s = s[..., 0]
            vz = float(np.prod(sm.header.get_zooms()[:3])) / 1000.0     # voxel volume in cc
            labels = sorted(int(l) for l in np.unique(s) if l != 0)
            case["mask_labels"] = " ".join(map(str, labels))
            case["mask_same_grid"] = bool(ref_shape is not None and s.shape == ref_shape
                                          and np.allclose(sm.affine, ref_affine, atol=1e-3))
            if not case["mask_same_grid"]:
                problems.append("mask grid differs")
            for l, name in LABEL_NAMES.items():
                case[f"vol_{name}_cc"] = round(float((s == l).sum()) * vz, 2)
            other = [l for l in labels if l not in LABEL_NAMES]
            case["other_labels"] = " ".join(map(str, other))
            tumor = s > 0
            case["vol_tumor_core_cc"] = round(float(((s == 1) | (s == 4)).sum()) * vz, 2)
            case["vol_whole_tumor_cc"] = round(float(tumor.sum()) * vz, 2)
            if tumor.sum() == 0:
                problems.append("empty mask")
            elif case["mask_same_grid"] and brain_union is not None:
                zooms = np.array(sm.header.get_zooms()[:3], dtype=float)
                half = (ROI_MM / 2.0) / zooms
                c_t = np.argwhere(tumor).mean(0)
                lo, hi = bbox(brain_union)
                c_b = (lo + hi) / 2.0
                case["tumor_centroid_vox"] = "x".join(f"{v:.0f}" for v in c_t)
                case["tumor_to_brain_centre_mm"] = round(float(np.linalg.norm((c_t - c_b) * zooms)), 1)
                tlo, thi = bbox(tumor)
                case["tumor_extent_mm"] = "x".join(f"{v:.0f}" for v in (thi - tlo) * zooms)
                # v2/v3 --no-seg val/test crop: 96 mm cube at the centre of the brain bounding box
                case["tumor_in_center_crop"] = round(cube_fraction(tumor, c_b, half), 3)
                # the masked alternative: 96 mm cube at the tumor centroid
                case["tumor_in_tumor_crop"] = round(cube_fraction(tumor, c_t, half), 3)
        except Exception as ex:
            problems.append(f"mask unreadable ({type(ex).__name__})")
    case["spacing_mm"] = "x".join(f"{z:.3g}" for z in spacing_ref) if spacing_ref else ""
    case["shape"] = "x".join(map(str, ref_shape)) if ref_shape else ""
    case["problems"] = "; ".join(problems)
    return rows, case


# ---------------------------------------------------------------------------
# 3. Report
# ---------------------------------------------------------------------------

def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt_dist(a, unit=""):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return "n/a"
    return (f"median {np.median(a):.1f}{unit} (IQR {np.percentile(a, 25):.1f}-{np.percentile(a, 75):.1f}), "
            f"range {a.min():.1f}-{a.max():.1f}, n={a.size}")


def build_report(out, clin_rows, col_stats, img_rows, cases, args):
    L = []
    add = L.append
    flags = []
    add("# UPENN-GBM dataset audit\n")
    add(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{DATA_ROOT}`.\n")

    # ---- cohort ----
    ids = [(r.get(COL_ID) or "").strip() for r in clin_rows]
    pre = [i for i in ids if i.endswith("_11")]
    rec = [i for i in ids if i and not i.endswith("_11")]
    pats = {i.rsplit("_", 1)[0] for i in ids if i}
    dup = [k for k, v in Counter(ids).items() if v > 1 and k]
    used = [c for c in cases if c.get("used_by_training")]
    add("## Cohort\n")
    add(f"| Item | Value |\n|---|---|\n| Clinical rows | {len(clin_rows)} |\n| Patients | {len(pats)} |\n"
        f"| Pre-operative scans (_11) | {len(pre)} |\n| Other scans (_21, recurrence) | {len(rec)} |\n"
        f"| Duplicate IDs | {len(dup)} |\n| Cases audited (with image folder) | {len(cases)} |\n"
        f"| Cases the training script would use | {len(used)} |\n")
    if dup:
        flags.append(f"{len(dup)} duplicate IDs in the clinical table, e.g. {dup[:3]}")

    # ---- survival / clinical, on the cases used ----
    t = np.array([c["time_days"] for c in used if c.get("time_days") is not None], dtype=float)
    e = np.array([c["event"] for c in used if c.get("time_days") is not None], dtype=float)
    age = np.array([c["age"] if c.get("age") is not None else np.nan for c in used if c.get("time_days") is not None])
    add("## Survival and age (cases used)\n")
    if t.size:
        add(f"- OS days: {fmt_dist(t, ' d')}")
        add(f"- Events: {int(e.sum())}/{e.size} ({100 * e.mean():.1f}%) deceased, {int((1 - e).sum())} censored")
        add(f"- OS < 30 days: {int((t < 30).sum())} | OS > 5 years: {int((t > 1826).sum())}")
        add(f"- Age: {fmt_dist(age, ' y')}")
        ok = np.isfinite(age)
        c_age = harrell_c(t[ok], e[ok], age[ok])
        add(f"- Age-only C-index (all cases used): **{c_age:.3f}**; Spearman(age, OS) = {spearman(age, t):.3f}")
        if e.mean() > 0.98:
            flags.append("almost no censored patients: check whether the 'cleaned' table dropped living patients "
                         "(that would bias the cohort toward short survivors)")
        if (t < 30).sum():
            flags.append(f"{int((t < 30).sum())} cases with OS < 30 days (peri-operative deaths?); consider a sensitivity analysis without them")
    add("")

    # ---- clinical columns ----
    add("## Clinical columns (all rows)\n")
    add("| Column | Type | Missing % | Unique | Summary |\n|---|---|---|---|---|")
    for s in col_stats:
        summ = (f"median {s['median']} (IQR {s['q1']}-{s['q3']}), range {s['min']}-{s['max']}"
                if s["type"] == "numeric" else str(s["top_values"])[:120])
        add(f"| {s['column']} | {s['type']} | {s['pct_missing']} | {s['n_unique']} | {summ} |")
    add("")
    useful = [s for s in col_stats if any(k in s["column"].lower() for k in ("mgmt", "kps", "gtr", "resect", "eor"))]
    if useful:
        add("Prognostic columns found (candidates for clinical fusion): "
            + ", ".join(f"{s['column']} ({s['pct_missing']}% missing)" for s in useful) + "\n")
    else:
        flags.append("no MGMT / KPS / extent-of-resection column found: clinical fusion would rely on age only")

    # ---- images ----
    add("## Images\n")
    ok_rows = [r for r in img_rows if r.get("file_exists") and "error" not in r and r.get("shape")]
    add("| Sequence | Files | Shapes | Voxel size (mm) | Orientation | Data types | Brain fraction | p99 intensity |")
    add("|---|---|---|---|---|---|---|---|")
    for m in MODALITIES:
        rr = [r for r in ok_rows if r["sequence"] == m]
        miss = sum(1 for r in img_rows if r["sequence"] == m and not r.get("file_exists"))
        top = lambda k: ", ".join(f"{a} ({b})" for a, b in Counter(r[k] for r in rr).most_common(3))
        add(f"| {m} | {len(rr)} ok, {miss} missing | {top('shape')} | {top('spacing_mm')} | {top('orientation')} | "
            f"{top('dtype')} | {fmt_dist([r['brain_fraction'] for r in rr])} | "
            f"{fmt_dist([r['p99'] for r in rr if r['p99'] != ''])} |")
        if len(Counter(r["spacing_mm"] for r in rr)) > 1:
            flags.append(f"{m}: more than one voxel size -> resampling needed (v2 does 1 mm)")
        if len(Counter(r["orientation"] for r in rr)) > 1:
            flags.append(f"{m}: more than one orientation -> reorientation needed (v2 does RAS)")
        p99 = np.array([r["p99"] for r in rr if r["p99"] != ""], dtype=float)
        if p99.size and np.percentile(p99, 95) / max(np.percentile(p99, 5), 1e-6) > 3:
            flags.append(f"{m}: intensity scale differs >3x between scans (p99 5th-95th pct) -> per-scan normalisation is essential")
        neg = sum(1 for r in rr if r.get("n_negative", 0))
        if neg:
            flags.append(f"{m}: {neg} scans have negative intensities inside the brain")
    bad_grid = [c["ID"] for c in cases if "grid differs" in c.get("problems", "")]
    if bad_grid:
        flags.append(f"{len(bad_grid)} cases where sequences / mask are on different grids, e.g. {bad_grid[:3]}")
    nan_cases = [c["ID"] for c in cases if "NaN/Inf" in c.get("problems", "")]
    if nan_cases:
        flags.append(f"{len(nan_cases)} cases contain NaN/Inf voxels, e.g. {nan_cases[:3]}")
    add("")

    # ---- masks / crop coverage ----
    add("## Tumor masks and the 96 mm crop\n")
    mk = [c for c in used if c.get("mask_exists")]
    add(f"- Masks found: {len(mk)}/{len(used)} cases used")
    if mk:
        add(f"- Labels seen: {dict(Counter(l for c in mk for l in str(c.get('mask_labels', '')).split()))}")
        for name in ("whole_tumor", "tumor_core", "necrosis", "edema", "enhancing"):
            add(f"- {name} volume: {fmt_dist([c.get(f'vol_{name}_cc') for c in mk], ' cc')}")
        cc = [c["tumor_in_center_crop"] for c in mk if isinstance(c.get("tumor_in_center_crop"), float)]
        tc = [c["tumor_in_tumor_crop"] for c in mk if isinstance(c.get("tumor_in_tumor_crop"), float)]
        if cc:
            cc = np.array(cc)
            add(f"- **Share of the tumor inside the v2/v3 center crop** (96 mm cube at the brain centre, val/test): "
                f"{fmt_dist(cc * 100, '%')}")
            add(f"  - cases with < 50% of the tumor inside: **{int((cc < 0.5).sum())}/{cc.size} ({100 * (cc < 0.5).mean():.0f}%)**; "
                f"with < 10%: {int((cc < 0.1).sum())}")
            if (cc < 0.5).mean() > 0.2:
                flags.append(f"the center crop keeps less than half of the tumor in {100 * (cc < 0.5).mean():.0f}% of cases "
                             "-> the network often does not see the tumor; use a tumor-centred crop or a larger/downsampled ROI")
        if tc:
            tc = np.array(tc)
            add(f"- Share of the tumor inside a tumor-centred 96 mm cube: {fmt_dist(tc * 100, '%')}; "
                f"tumors larger than the cube (< 95% inside): {int((tc < 0.95).sum())}")
        # prognostic signal of simple tumor features
        sub = [c for c in mk if c.get("time_days") is not None]
        if len(sub) > 10:
            tt = np.array([c["time_days"] for c in sub], float); ee = np.array([c["event"] for c in sub], float)
            add("\nSimple prognostic signal (Harrell C, higher value = higher risk; 0.5 = none):\n")
            add("| Feature | C-index | Spearman with OS |\n|---|---|---|")
            for k in ("vol_whole_tumor_cc", "vol_tumor_core_cc", "vol_necrosis_cc", "vol_edema_cc", "vol_enhancing_cc",
                      "tumor_to_brain_centre_mm"):
                x = np.array([c.get(k) if c.get(k) is not None else np.nan for c in sub], float)
                ok = np.isfinite(x)
                if ok.sum() > 10:
                    add(f"| {k} | {harrell_c(tt[ok], ee[ok], x[ok]):.3f} | {spearman(x, tt):.3f} |")
            add("")
    else:
        add("- no masks found -> crop coverage and tumor volumes not computed (pass --seg-suffix)")

    # ---- problems ----
    add("")
    add("## Per-case problems\n")
    probs = [c for c in cases if c.get("problems")]
    add(f"{len(probs)} cases with at least one problem (see `case_summary.csv`, column `problems`).\n")
    for c in probs[:30]:
        add(f"- {c['ID']}: {c['problems']}")
    add("\n## Checks that failed\n")
    add("\n".join(f"- {f}" for f in flags) if flags else "- none")
    (out / "dataset_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return flags


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------

def main():
    global DATA_ROOT, CLIN_CSV
    ap = argparse.ArgumentParser(description="UPENN-GBM dataset audit (clinical + images + masks)")
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    ap.add_argument("--clinical", default=None, help="clinical CSV (default <data-root>/UPENN-GBM_clinical_info_v2.1_cleaned.csv)")
    ap.add_argument("--seg-suffix", default=SEG_SUFFIX, help="mask file {ID}_<suffix>.nii.gz; '' = no masks")
    ap.add_argument("--out", default="dataset_audit")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=None, help="audit only the first N cases (quick test)")
    args = ap.parse_args()
    try:
        import nibabel  # noqa: F401
    except ImportError:
        log("[FATAL] pip install nibabel"); sys.exit(1)

    DATA_ROOT = Path(args.data_root)
    CLIN_CSV = Path(args.clinical) if args.clinical else DATA_ROOT / "UPENN-GBM_clinical_info_v2.1_cleaned.csv"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if not CLIN_CSV.exists():
        log(f"[FATAL] clinical table not found: {CLIN_CSV}"); sys.exit(1)

    with open(CLIN_CSV, "r", encoding="utf-8-sig", newline="") as f:
        clin_rows = list(csv.DictReader(f))
    cols = list(clin_rows[0].keys())
    log(f"clinical table: {len(clin_rows)} rows, {len(cols)} columns")
    col_stats = [column_summary(clin_rows, c) for c in cols]
    write_csv(out / "clinical_columns.csv", col_stats)

    # cases = clinical rows that have an image folder (+ folders with no clinical row, reported)
    by_id = {(r.get(COL_ID) or "").strip(): r for r in clin_rows if (r.get(COL_ID) or "").strip()}
    folders = sorted(p.name for p in DATA_ROOT.iterdir() if p.is_dir())
    no_clin = [f for f in folders if f not in by_id]
    todo = [cid for cid in sorted(by_id) if (DATA_ROOT / cid).is_dir()]
    if args.limit:
        todo = todo[:args.limit]
    log(f"image folders: {len(folders)} ({len(no_clin)} without a clinical row); auditing {len(todo)} cases "
        f"with {args.workers} workers")

    img_rows, cases = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(audit_case, cid, str(DATA_ROOT / cid), args.seg_suffix): cid for cid in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            cid = futs[fu]
            try:
                rows, case = fu.result()
            except Exception as e:
                rows, case = [], dict(ID=cid, problems=f"audit failed: {e}")
            img_rows += rows
            r = by_id[cid]
            tt, ev, ag = to_float(r.get(COL_TIME)), event_of(r), to_float(r.get(COL_AGE))
            idh = (r.get(COL_IDH) or "").strip()
            case.update(time_days=tt, event=ev, age=ag, IDH1=idh, scan="pre-op" if cid.endswith("_11") else "other")
            all_seq = all(x.get("file_exists") for x in rows) and len(rows) == len(MODALITIES)
            idh_ok = idh.lower() in ("wildtype", "wt", "wild-type", "na", "n/a", "")
            case["used_by_training"] = bool(cid.endswith("_11") and tt is not None and tt >= 1 and ev is not None
                                            and idh_ok and all_seq)
            cases.append(case)
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                log(f"  {k}/{len(todo)} cases ({el:.0f}s, ~{el / k * (len(todo) - k):.0f}s left)")

    img_rows.sort(key=lambda r: (r["ID"], MODALITIES.index(r["sequence"])))
    cases.sort(key=lambda c: c["ID"])
    lead = ["ID", "scan", "used_by_training", "time_days", "event", "age", "IDH1", "problems"]
    cases = [{**{k: c.get(k) for k in lead}, **{k: v for k, v in c.items() if k not in lead}} for c in cases]
    write_csv(out / "image_stats.csv", img_rows)
    write_csv(out / "case_summary.csv", cases)
    flags = build_report(out, clin_rows, col_stats, img_rows, cases, args)
    if no_clin:
        (out / "folders_without_clinical_row.json").write_text(json.dumps(no_clin, indent=1))
    log(f"done: {out / 'dataset_report.md'}, clinical_columns.csv, image_stats.csv, case_summary.csv")
    for f_ in flags:
        log(f"  [CHECK] {f_}")


if __name__ == "__main__":
    main()
