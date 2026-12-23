#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UPENN-GBM survival baseline (CoxPH) - clinical variables only: Age_at_scan_years + Gender
============================================================================
Reference: Khanna R. et al. "Foundation Model-Enhanced Multimodal Survival Prediction
      in Glioblastoma Across Multi-Institutional Cohorts", npj Precis. Oncol. 2026.
      Official code: FM_GBMSurv-master/

Clinical-only ablation of UPENN-baseline-refined-WU-combine-FLAIR.py: **no image is read and no
backbone is built**. The model is a single linear Cox layer on the clinical vector:

      clinical vector (2 dim: Age_at_scan_years + Gender)
      -> Linear(2 -> 1) = log relative hazard
      -> CoxPH negative partial log-likelihood

  [REMOVED]   MONAI preprocessing, 96^3 ROI, preprocessing cache, 3D backbones (swin3d_t + resnet)
  [REMOVED]   image DataLoader, AMP, backbone lr group, FREEZE_BACKBONE, --backbone / --fusion / --pretrain
  [UNCHANGED] patient selection and splits (section 3 build_records / make_splits: IDH filtering, OS, stratified split)
  [UNCHANGED] CoxPH loss, C-Index / td-AUC (IPCW), log-rank, survival-class stratification, KM plots, output files
  [UNCHANGED] training loop skeleton (warmup + cosine, early stopping on the val C-Index, best checkpoint)

Clinical encoding (section 3.1):
    * Age_at_scan_years : continuous, z-scored with the mean/std of the **train split only** (no leakage)
    * Gender            : binary, F=0 / M=1
    * a missing value is filled with the train statistic and **no case is dropped**
    * REQUIRE_IMAGES=True (default) keeps only the cases that also have imaging data, so the cohort and the
      train/val/test split are identical to the imaging scripts (same SEED, same stratified split) and the
      numbers are directly comparable. Set it to False to use every clinical row with a valid OS instead.

Usage:
    python UPENN-baseline-refined-WU-combine-age-gender.py                    # full training + evaluation
    python UPENN-baseline-refined-WU-combine-age-gender.py --dry-run          # build index / splits / clinical matrix only
    python UPENN-baseline-refined-WU-combine-age-gender.py --epochs 3 --limit 32   # smoke test
    python UPENN-baseline-refined-WU-combine-age-gender.py --n-classes 2           # 2 classes: Long / Short
    python UPENN-baseline-refined-WU-combine-age-gender.py --n-classes 2 --class-source os   # long/short by observed OS
"""

import os
import sys
import csv
import json
import math
import time
import random
import argparse
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. Configuration (every tunable lives here; no magic numbers elsewhere)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

# ---- 1.1 Paths ----
DATA_ROOT = SCRIPT_DIR / "data" / "Upenn-GBM-image"
CLIN_CSV = DATA_ROOT / "UPENN-GBM_clinical_info_v2.1_cleaned.csv"
# Output directory is separate from the other scripts, so their results are never overwritten
OUT_DIR = SCRIPT_DIR / "runs" / "upenn_baseline_refined_wu_combine_age_gender"

# ---- 1.2 Clinical table columns ----
COL_ID = "ID"
COL_TIME = "Survival_from_surgery_days_UPDATED"   # OS time (days)
COL_STATUS = "Survival_Status"                    # Deceased / Living
COL_CENSOR = "Survival_Censor"                    # optional, explicit censoring flag
COL_IDH = "IDH1"                                  # the paper excludes IDH-mutant cases
COL_AGE = "Age_at_scan_years"
COL_GENDER = "Gender"

# ---- 1.2.1 Clinical variables fed to the model ----
#   Age_at_scan_years -> continuo us, z-scored with the train-split mean/std
#   Gender            -> binary (F=0, M=1)
CLIN_VARS = ("Gender",)     # this script: age + gender
N_CLIN = len(CLIN_VARS)

EXCLUDE_IDH_MUTANT = True   # same as the paper: keep IDH-wildtype only (2021 WHO GBM definition)
MIN_SURVIVAL_DAYS = 1.0     # drop dirty records with OS <= 0

# ---- 1.3 Cohort definition ----
REQUIRE_IMAGES = True       # True : a case is kept only when its image folder and FLAIR file also exist
                            #        (nothing is ever read), so the cohort and the split are exactly those of
                            #        the imaging scripts and the C-Index / td-AUC are directly comparable
                            # False: use every clinical row with a valid OS (larger cohort, different split)
MODALITIES = ("FLAIR",)     # used by the existence check above only; no image is loaded anywhere

# ---- 1.4 Model ----
# A single linear Cox layer: log hazard = w . clinical + b (no hidden layer, no dropout, no backbone).

# ---- 1.5 Training ----
SEED = 2024                 # fixed random seed: controls the split and the initialization
SPLIT_RATIO = (0.70, 0.1, 0.2)   # train / val / test
SPLIT_SOURCE = "seed"       # "seed": generated from SEED; "csv": read SPLIT_CSV
SPLIT_CSV = None            # two columns: ID,split (train/val/test)

EPOCHS = 50
BATCH_SIZE = 8
NUM_WORKERS = 0             # tabular data: multi-process loading brings nothing
LR = 1e-3                   # the head is randomly initialized, same lr as the Cox head of the imaging scripts
WEIGHT_DECAY = 1e-4         # paper: applied to the head only
WARMUP_EPOCHS = 5           # paper: 5 warmup epochs, then cosine annealing
GRAD_CLIP = 1.0
PATIENCE = 50               # early-stopping patience on the validation C-Index

# ---- 1.6 Evaluation ----
AUC_TIMES = tuple(range(180, 601, 60))   # paper: 180~600 days, every 60 days

# ---- 1.7 Survival classes / risk stratification ----
# NOTE: this section only affects the **post-hoc stratification and class evaluation**; it never changes the Cox training objective.
# The model still outputs a continuous log hazard; C-Index / td-AUC are unaffected.
N_CLASSES = 2               # 3: Long / Intermediate / Short   (33/66 percentiles of the paper, the paper's default)
                            # 2: Long / Short                  (median split)
CLASS_SOURCE = "risk"       # "risk": split by quantiles of the predicted risk -- gives KM curves (as in Fig.2c of the paper)
                            # "os":   split by observed OS days      -- gives long/short classes, evaluated by AUC
SURVIVAL_CUTOFF_MODE = "median"     # "median": cut points are decided by **the OS distribution of this cohort** (recommended)
                                    # 2 classes -> OS median; 3 classes -> 33.3/66.7 percentiles
                                    # "fixed" : use the fixed day thresholds in SURVIVAL_CUTOFFS below
SURVIVAL_CUTOFFS = (365.0, 730.0)   # only used when SURVIVAL_CUTOFF_MODE="fixed", unit = days
                                    # 2 classes: only the first threshold; 3 classes: both thresholds
                                    # NOTE: these two numbers are calendar values ("1 year / 2 years"), not derived from the data

# ---- 1.8 Output ----
MAKE_PLOTS = True           # True: make plots (needs matplotlib); KM curves in risk mode, risk-distribution box plots in os mode

LOG_EVERY = 5               # print every N epochs


# ---------------------------------------------------------------------------
# 2. General utilities
# ---------------------------------------------------------------------------

def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int):
    """Fix the randomness of python / numpy / torch / cudnn."""
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(worker_id: int):
    """Random seed of each DataLoader worker."""
    import torch
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def ensure_deps():
    missing = []
    for mod in ("torch",):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        log(f"[FATAL] 缺少依赖: {', '.join(missing)}")
        log("        请先安装: pip install torch")
        sys.exit(1)


# ---------------------------------------------------------------------------
# 3. Patient index and splits
# ---------------------------------------------------------------------------

def _to_float(x):
    try:
        v = float(str(x).strip())
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _parse_clin_value(name, raw):
    """
    Parse one clinical cell into a float, or None when it is missing / not available.
        Age_at_scan_years -> float (years)
        Gender            -> 0.0 (F) / 1.0 (M)
    """
    s = (raw or "").strip()
    if name == COL_GENDER:
        low = s.lower()
        if low in ("f", "female"):
            return 0.0
        if low in ("m", "male"):
            return 1.0
        return None
    return _to_float(s)


def build_records(limit=None):
    """
    Read the clinical table and return the list of records.
    Each record: dict(cid, time, event, clin_raw)
    With REQUIRE_IMAGES=True a case is kept only when its image folder and FLAIR file exist
    (only the existence is checked, nothing is read), so the cohort equals that of the imaging scripts.
    """
    if not CLIN_CSV.exists():
        log(f"[FATAL] 找不到临床表: {CLIN_CSV}")
        sys.exit(1)

    with open(CLIN_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    log(f"临床表 {CLIN_CSV.name}: {len(rows)} 行, {len(rows[0].keys())} 列")

    records, n_no_dir, n_no_time, n_idh, n_short = [], 0, 0, 0, 0
    for r in rows:
        cid = (r.get(COL_ID) or "").strip()
        if not cid:
            continue
        if REQUIRE_IMAGES and not (DATA_ROOT / cid).is_dir():
            n_no_dir += 1
            continue

        t = _to_float(r.get(COL_TIME))
        if t is None or t < MIN_SURVIVAL_DAYS:
            n_no_time += 1
            continue

        idh = (r.get(COL_IDH) or "").strip().lower()
        if EXCLUDE_IDH_MUTANT and idh and idh not in ("wildtype", "wt", "wild-type", "na", "n/a", ""):
            n_idh += 1
            continue

        # event status: Deceased -> 1, everything else (Alive/Living/Lost) -> 0
        status = (r.get(COL_STATUS) or "").strip().lower()
        cens = (r.get(COL_CENSOR) or "").strip().lower()
        if "deceas" in status or "dead" in status:
            event = 1
        elif "alive" in status or "living" in status or "censor" in status:
            event = 0
        elif "censor" in cens:          # fallback: explicit censoring column
            event = 0
        else:
            n_short += 1
            continue

        # existence check only (same rule as the imaging scripts); no file is opened
        if REQUIRE_IMAGES:
            paths = [DATA_ROOT / cid / f"{cid}_{m}.nii.gz" for m in MODALITIES]
            if sum(p.exists() for p in paths) < len(MODALITIES):
                n_short += 1
                continue

        records.append(dict(cid=cid, time=float(t), event=int(event),
                            clin_raw={v: _parse_clin_value(v, r.get(v)) for v in CLIN_VARS}))

    records.sort(key=lambda d: d["cid"])
    log(f"  跳过: 无影像目录 {n_no_dir} | 无有效 OS {n_no_time} | "
        f"IDH 突变 {n_idh} | 模态不全/状态缺失 {n_short}")
    log(f"  入组病例: {len(records)}"
        + ("" if REQUIRE_IMAGES else "  (REQUIRE_IMAGES=False: 未按影像数据筛队列)"))

    if limit:
        rng = np.random.default_rng(SEED)
        sel = np.sort(rng.choice(len(records), size=min(limit, len(records)), replace=False))
        records = [records[i] for i in sel]
        log(f"  [--limit] 仅使用前 {len(records)} 例 (调试用)")

    t = np.array([d["time"] for d in records])
    e = np.array([d["event"] for d in records])
    log(f"  OS 天数: median={np.median(t):.0f}, IQR=[{np.percentile(t, 25):.0f}, "
        f"{np.percentile(t, 75):.0f}], range=[{t.min():.0f}, {t.max():.0f}]")
    log(f"  事件率: {e.mean() * 100:.1f}% ({int(e.sum())}/{len(e)} 例死亡)")
    return records


def _stratified_split(strata, ratio, rng):
    """Stratified split by strata into train/val/test index arrays."""
    n = len(strata)
    idx_tr, idx_va, idx_te = [], [], []
    for s in np.unique(strata):
        pool = np.where(strata == s)[0]
        rng.shuffle(pool)
        m = len(pool)
        n_va = int(round(m * ratio[1]))
        n_te = int(round(m * ratio[2]))
        # tiny-stratum fallback: make sure at least one sample goes to train
        n_va = min(n_va, max(0, m - 1))
        n_te = min(n_te, max(0, m - n_va - 1))
        idx_va.append(pool[:n_va])
        idx_te.append(pool[n_va:n_va + n_te])
        idx_tr.append(pool[n_va + n_te:])
    cat = lambda xs: np.concatenate(xs) if len(xs) else np.array([], dtype=int)
    return np.sort(cat(idx_tr)), np.sort(cat(idx_va)), np.sort(cat(idx_te))


def make_splits(records, limit_note=""):
    """
    Generate the three index sets.
    SPLIT_SOURCE="seed": stratified by OS quartile x event status, shuffled with SEED, then split by SPLIT_RATIO.
    Only indices are divided in memory: no file is read or moved.
    """
    n = len(records)
    t = np.array([d["time"] for d in records])
    e = np.array([d["event"] for d in records])

    if SPLIT_SOURCE == "csv" and SPLIT_CSV:
        log(f"从 {SPLIT_CSV} 读取切分 (软编码设定)")
        mp = {}
        with open(SPLIT_CSV, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                mp[(r.get("ID") or "").strip()] = (r.get("split") or "").strip().lower()
        tr = np.array([i for i, d in enumerate(records) if mp.get(d["cid"]) == "train"])
        va = np.array([i for i, d in enumerate(records) if mp.get(d["cid"]) == "val"])
        te = np.array([i for i, d in enumerate(records) if mp.get(d["cid"]) == "test"])
        return tr, va, te

    # stratification labels: event status + OS quartile
    q = np.percentile(t, [25, 50, 75])
    quart = np.digitize(t, q)                    # 0..3
    strata = e * 4 + quart

    rng = np.random.default_rng(SEED)
    tr, va, te = _stratified_split(strata, SPLIT_RATIO, rng)

    # fallback for tiny samples: guarantee non-empty val/test
    if len(va) == 0 or len(te) == 0:
        perm = rng.permutation(n)
        k = max(1, int(round(n * SPLIT_RATIO[2])))
        te = np.sort(perm[:k])
        va = np.sort(perm[k:2 * k])
        tr = np.sort(perm[2 * k:])

    return tr, va, te


def describe_split(name, records, idx):
    if len(idx) == 0:
        log(f"    {name:<5}: n=0")
        return
    t = np.array([records[i]["time"] for i in idx])
    e = np.array([records[i]["event"] for i in idx])
    log(f"    {name:<5}: n={len(idx):>4d} | events={int(e.sum()):>4d} ({e.mean()*100:5.1f}%) "
        f"| OS median={np.median(t):6.0f} d")


# ---------------------------------------------------------------------------
# 3.1 Clinical variables (encoded once, statistics from the train split only)
# ---------------------------------------------------------------------------

def build_clinical_matrix(records, tr_idx):
    """
    Encode CLIN_VARS into an (n_records, N_CLIN) float32 matrix.

        Age_at_scan_years : z-score, mean/std estimated on the **train split only** (no leakage);
                            a missing value is filled with the train mean
        Gender            : binary F=0 / M=1, a missing value is filled with the train majority class

    No case is dropped, so the cohort and the split are exactly those of the imaging-only script.
    Returns (matrix, stats) where stats is written into config.json for reproducibility.
    """
    tr = np.asarray(tr_idx, dtype=int)
    cols, stats = [], {}
    for name in CLIN_VARS:
        v = np.array([np.nan if rec["clin_raw"].get(name) is None else rec["clin_raw"][name]
                      for rec in records], dtype=np.float64)
        trv = v[tr]
        trv = trv[np.isfinite(trv)]
        n_miss = int((~np.isfinite(v)).sum())

        if name == COL_GENDER:
            fill = float(np.round(trv.mean())) if trv.size else 0.0
            out = np.where(np.isfinite(v), v, fill)
            stats[name] = dict(encoding="binary (F=0, M=1)", fill=fill)
        else:
            mu = float(trv.mean()) if trv.size else 0.0
            sd = float(trv.std()) if trv.size else 1.0
            sd = sd if sd > 1e-8 else 1.0
            out = (np.where(np.isfinite(v), v, mu) - mu) / sd
            stats[name] = dict(encoding="zscore (train mean/std)", mean=mu, std=sd, fill=mu)

        stats[name]["n_missing"] = n_miss
        log(f"[临床] {name}: {stats[name]['encoding']}"
            + ("" if name == COL_GENDER else f", train mean={mu:.2f}, std={sd:.2f}")
            + f" | 缺失 {n_miss} 例 (按训练集统计量填充, 不剔除病例)")
        cols.append(out)

    return np.stack(cols, axis=1).astype(np.float32), stats


# ---------------------------------------------------------------------------
# 4. Dataset / DataLoader (clinical vector only, no image)
# ---------------------------------------------------------------------------

class ClinicalDataset:
    """Returns the encoded clinical vector of one case. No image is read."""

    def __init__(self, records, idx, clin):
        self.records = records
        self.idx = np.asarray(idx, dtype=int)
        self.clin = clin                       # (n_records, N_CLIN) float32 from build_clinical_matrix

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch
        i = int(self.idx[k])
        rec = self.records[i]
        return dict(clin=torch.from_numpy(np.asarray(self.clin[i], dtype=np.float32)),
                    time=torch.tensor(rec["time"], dtype=torch.float32),
                    event=torch.tensor(float(rec["event"]), dtype=torch.float32),
                    index=torch.tensor(i, dtype=torch.long))


def make_loader(ds, batch_size, train: bool, num_workers: int, seed: int):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, pin_memory=False, drop_last=False,
                      generator=g, worker_init_fn=seed_worker,
                      persistent_workers=(num_workers > 0))


# ---------------------------------------------------------------------------
# 5. Model: a single linear Cox layer on the clinical vector
# ---------------------------------------------------------------------------

class ClinicalHazardNet(object):
    """
    Factory: log relative hazard = w . clinical + b.
    No backbone, no hidden layer, no dropout -- with one or two variables this is the classical
    clinical Cox model, and it keeps the optimization / loss identical to the imaging scripts.
    """

    @staticmethod
    def build(n_clin=N_CLIN):
        import torch
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_clin = n_clin
                self.head = nn.Linear(n_clin, 1)      # log relative hazard

            def extract_features(self, clin):
                return clin

            def forward(self, clin):
                return self.head(clin).squeeze(1)

        return Net()


# ---------------------------------------------------------------------------
# 6. CoxPH loss (negative partial log-likelihood, Breslow handling of tied times)
# ---------------------------------------------------------------------------

def cox_ph_loss(log_hazard, time, event, eps=1e-7):
    """
    L = -1/N_events * Σ_i δ_i * [ r_i - log Σ_{j: t_j >= t_i} exp(r_j) ]

    Implementation: sort by time ascending, then a suffix logsumexp; numerically stable and fully vectorized (no loops).
    Tied times follow the Breslow convention: the risk set contains every sample with t_j >= t_i.
    """
    import torch
    order = torch.argsort(time, stable=True)                # ascending
    r = log_hazard[order]
    e = event[order].clamp(0.0, 1.0)

    # suffix logsumexp: log sum_{j >= i} exp(r_j)  (= risk set t_j >= t_i)
    lr = torch.flip(torch.logcumsumexp(torch.flip(r, dims=[0]), dim=0), dims=[0])
    lr = torch.clamp(lr, min=-1e30)

    ll = (r - lr) * e
    n_events = e.sum()
    if n_events < 1:                      # extreme fallback: no event in this batch
        return log_hazard.sum() * 0.0
    return -(ll.sum() / (n_events + eps))


# ---------------------------------------------------------------------------
# 7. Metrics: Harrell's C-Index / td-AUC (IPCW) / log-rank
# This section depends on numpy only, so it can be reused and unit-tested on its own.
# ---------------------------------------------------------------------------

def c_index(time, event, risk):
    """
    Harrell's Concordance Index.
    Comparable pairs (i,j): delta_i=1 and t_i < t_j;  equal predicted risks count 0.5.
    Same definition as sksurv.metrics.concordance_index_censored.
    """
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    if len(time) < 2:
        return float("nan")

    ti, tj = time[:, None], time[None, :]
    comparable = (event[:, None] == 1) & (ti < tj)
    denom = comparable.sum()
    if denom == 0:
        return float("nan")
    conc = (risk[:, None] > risk[None, :]).astype(np.float64) \
        + 0.5 * (risk[:, None] == risk[None, :]).astype(np.float64)
    return float((conc * comparable).sum() / denom)


def _km_censoring(time, event):
    """Kaplan-Meier estimate of the censoring survival function G(t)=P(C>t); identically 1 without censoring."""
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    uniq = np.unique(time)
    n_risk = np.array([(time >= u).sum() for u in uniq], dtype=np.float64)
    d_cens = np.array([((time == u) & (event == 0)).sum() for u in uniq], dtype=np.float64)
    surv = np.cumprod(1.0 - d_cens / np.maximum(n_risk, 1e-12))
    return uniq, surv


def _g_at(uniq, surv, tq):
    """Value of the step function G(t): the last jump point <= t (right-continuous)."""
    tq = np.asarray(tq, dtype=np.float64).ravel()
    idx = np.searchsorted(uniq, tq, side="right") - 1
    out = np.ones_like(tq)
    ok = idx >= 0
    out[ok] = surv[idx[ok]]
    return np.clip(out, 1e-6, 1.0)


def td_auc(time, event, risk, t):
    """
    Cumulative/dynamic AUC (cumulative_dynamic_auc, Uno-style IPCW weighting):

        AUC(t) = Σ_{i: δ_i=1, t_i<=t} Σ_{j: t_j>t} w_i · 1(r_i > r_j)
                 / (Σ_{i: δ_i=1, t_i<=t} w_i · #{j: t_j>t}),   w_i = 1/G(t_i)

    Without censoring it reduces to the ordinary ROC-AUC(t) with label = (t_i <= t).
    """
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()

    case = (event == 1) & (time <= t)
    ctrl = time > t
    if case.sum() < 1 or ctrl.sum() < 1:
        return float("nan")

    uniq, surv = _km_censoring(time, event)
    w = 1.0 / _g_at(uniq, surv, time[case])

    rc, rk = risk[case], risk[ctrl]
    cmp = (rc[:, None] > rk[None, :]).astype(np.float64) \
        + 0.5 * (rc[:, None] == rk[None, :]).astype(np.float64)
    num = float((w[:, None] * cmp).sum())
    den = float(w.sum() * ctrl.sum())
    return num / den if den > 0 else float("nan")


def _nanmean(vals):
    """Mean ignoring NaN; returns NaN when all values are NaN (np.nanmean is avoided to prevent a RuntimeWarning)."""
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=np.float64)
    return float(v.mean()) if v.size else float("nan")


def _json_safe(obj):
    """Convert numpy scalars / NaN / Inf into values that JSON can represent (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def evaluate_block(time, event, risk, auc_times=AUC_TIMES):
    """Compute the C-Index and the td-AUC at every time point in one go."""
    return dict(
        c_index=c_index(time, event, risk),
        td_auc={int(t): td_auc(time, event, risk, t) for t in auc_times},
    )


def logrank_test(time, event, group):
    """
    Multi-group log-rank test (k groups), returns (chi2, p).
    This script fixes 3 groups -> df=2, and the survival function of chi2(df=2) has a closed form: p = exp(-x/2).
    """
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    group = np.asarray(group).ravel()
    labels = np.unique(group)
    k = len(labels)
    if k < 2:
        return float("nan"), float("nan")

    O_E = np.zeros(k)
    V = np.zeros((k, k))
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        n = at_risk.sum()
        d = ((time == t) & (event == 1)).sum()
        if n < 2 or d == 0:
            continue
        n_g = np.array([(at_risk & (group == g)).sum() for g in labels], dtype=np.float64)
        d_g = np.array([((time == t) & (event == 1) & (group == g)).sum() for g in labels],
                       dtype=np.float64)
        O_E += d_g - d * n_g / n
        frac = n_g / n
        V += d * (n - d) / (n - 1) * (np.diag(frac) - np.outer(frac, frac))

    Vr = V[:-1, :-1]
    try:
        chi2 = float(O_E[:-1] @ np.linalg.pinv(Vr) @ O_E[:-1])
    except Exception:
        return float("nan"), float("nan")
    if not np.isfinite(chi2):
        return float("nan"), float("nan")
    chi2 = max(chi2, 0.0)
    df = k - 1
    if df == 2:                                   # 3 groups
        p = math.exp(-chi2 / 2.0)
    elif df == 1:                                 # 2 groups
        p = math.erfc(math.sqrt(chi2 / 2.0))
    else:
        try:
            from scipy.stats import chi2 as _chi2
            p = float(_chi2.sf(chi2, df))
        except Exception:
            p = float("nan")
    return chi2, p


def km_curve(time, event):
    """Return the step points (t, S(t)), for plotting and median survival."""
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    uniq = np.unique(time)
    n = len(time)
    S, out_t, out_s = 1.0, [0.0], [1.0]
    for u in uniq:
        n_risk = (time >= u).sum()
        d = ((time == u) & (event == 1)).sum()
        if n_risk > 0 and d > 0:
            S *= (1.0 - d / n_risk)
        out_t.append(u)
        out_s.append(S)
    return np.array(out_t), np.array(out_s)


def km_time_at(t, s, level):
    """
    Time at which the KM survival curve first drops to level, i.e. the level-quantile survival time (censoring-aware).
    e.g. level=0.5 -> median survival; 0.75 / 0.25 -> 25% / 75% quantiles of survival time.
    Returns NaN when the curve never reaches that level (not reached).
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    below = np.where(s <= level)[0]
    return float(t[below[0]]) if len(below) else float("nan")


def median_survival(t, s):
    """Median survival (KM estimate)."""
    return km_time_at(t, s, 0.5)


# ---- 7.1 Survival-class assignment (2 classes Long/Short, or 3 classes) ----

CLASS_COLORS = ["#2E7D32", "#F9A825", "#C62828"]      # good -> poor


def class_names(n_classes):
    """Class names; a larger index means a worse prognosis."""
    n = int(n_classes)
    if n == 2:
        return ["Long", "Short"]
    if n == 3:
        return ["Long", "Intermediate", "Short"]
    raise ValueError(f"N_CLASSES 只支持 2 或 3, 收到 {n_classes}")


def derive_survival_cutoffs(time, n_classes):
    """
    Derive cut points from the OS distribution of the cohort itself (os mode), so val / test share the same boundary.
        2 classes: cut point = OS median
        3 classes: 33.3 / 66.7 percentiles
    Depends only on the observed survival times, not on the predicted risk.
    """
    t = np.asarray(time, dtype=np.float64).ravel()
    t = t[np.isfinite(t)]
    if t.size < 2:
        return tuple(SURVIVAL_CUTOFFS)
    if int(n_classes) == 2:
        return (float(np.median(t)),)
    q = np.percentile(t, [100.0 / 3.0, 200.0 / 3.0])
    return (float(q[0]), float(q[1]))


def assign_classes(risk, time, event=None, n_classes=None,
                   source=None, cutoffs=None):
    """
    Assign each sample to one of n_classes survival classes. Returns (labels, names):
        labels: int array, 0 = best prognosis (Long) ... k-1 = worst (Short);
                -1 = cannot be classified (os mode only: censored before crossing the threshold)
        names : list of class names

    n_classes / source / cutoffs default to the current values in the config (section 1.7) when None.

    source="risk":
        Split by quantiles of the **predicted risk**. Median for 2 classes, 33.3/66.7 percentiles for 3 classes.
        Low risk -> Long. This is how the paper stratifies its KM curves, to show the risk-stratification ability of the model.
    source="os":
        Split by **observed OS days**, defining the long/short survival classes.
        Used to evaluate the risk score as a class discriminator (AUC).
        A censored sample whose follow-up never crossed the threshold cannot be classified -> -1.
    """
    n_classes = N_CLASSES if n_classes is None else int(n_classes)
    source = CLASS_SOURCE if source is None else source
    cutoffs = SURVIVAL_CUTOFFS if cutoffs is None else cutoffs

    risk = np.asarray(risk, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    names = class_names(n_classes)
    n = len(risk)
    labels = np.zeros(n, dtype=int)

    if source == "risk":
        if len(names) == 2:
            thr = float(np.median(risk))
            labels = (risk > thr).astype(int)                 # 1 = Short
        else:
            q1, q2 = np.percentile(risk, [100.0 / 3.0, 200.0 / 3.0])
            labels = np.where(risk <= q1, 0, np.where(risk <= q2, 1, 2))
        return labels, names

    if source == "os":
        if len(names) == 2:
            c = float(cutoffs[0])
            labels = np.where(time > c, 0, 1)                 # short survival = 1
            if event is not None:
                ev = np.asarray(event).astype(int).ravel()
                labels = np.where((ev == 0) & (time <= c), -1, labels)
        else:
            c0, c1 = float(cutoffs[0]), float(cutoffs[1])
            labels = np.where(time > c1, 0, np.where(time > c0, 1, 2))
            if event is not None:
                ev = np.asarray(event).astype(int).ravel()
                labels = np.where((ev == 0) & (time <= c1), -1, labels)
        return labels, names

    raise ValueError(f"CLASS_SOURCE 只支持 'risk' 或 'os', 收到 {source}")


def ordinal_auc(labels, risk):
    """
    Ordinal class-discrimination AUC: over all pairs where "class i is better than class j (i<j)",
    the fraction with risk_i < risk_j. A single number: 0.5 = random, 1.0 = a perfect ordering of Long before Short.

    Better suited than one-vs-rest for ordered labels such as Long/Intermediate/Short:
    it avoids counter-intuitive numbers like "Long-class AUC = 0.0".
    NOTE: if the classes themselves are cut from predicted-risk quantiles (CLASS_SOURCE="risk"), this value is identically 1 and meaningless.
    """
    labels = np.asarray(labels).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    valid = labels >= 0
    lab, r = labels[valid], risk[valid]
    if len(np.unique(lab)) < 2:
        return float("nan")
    better = lab[:, None] < lab[None, :]          # row i is better (smaller class index)
    conc = (r[:, None] < r[None, :]).astype(np.float64) \
        + 0.5 * (r[:, None] == r[None, :]).astype(np.float64)
    den = better.sum()
    return float((conc * better).sum() / den) if den else float("nan")


def summarize_classes(time, event, risk, labels, names, source=None):
    """
    Per class: n / events / median OS (IQR) / mean risk, plus the overall log-rank test.
    source="os" additionally reports the ordinal class-discrimination AUC.
    """
    source = CLASS_SOURCE if source is None else source
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    valid = labels >= 0

    rows = []
    for k, name in enumerate(names):
        m = labels == k
        if m.sum() == 0:
            continue
        kt, ks = km_curve(time[m], event[m])
        # quantiles are always taken from the KM curve, avoiding the contradiction of "a KM median outside the raw IQR"
        rows.append(dict(name=name, n=int(m.sum()), events=int(event[m].sum()),
                         pct=100.0 * m.sum() / max(len(time), 1),
                         median_os=km_time_at(kt, ks, 0.50),
                         q1=km_time_at(kt, ks, 0.75),      # 25% quantile of survival time
                         q3=km_time_at(kt, ks, 0.25),      # 75% quantile of survival time
                         mean_risk=float(risk[m].mean())))

    chi2, p = (float("nan"), float("nan"))
    # when grouping by observed OS, the between-group difference holds by definition, so the log-rank test carries no information -> skip it
    if source == "risk" and valid.sum() > 1 and len(np.unique(labels[valid])) > 1:
        chi2, p = logrank_test(time[valid], event[valid], labels[valid])

    # when grouping by predicted risk, the classes are just risk-quantile bins, so an AUC would be a tautology
    auc = ordinal_auc(labels, risk) if source == "os" else float("nan")

    return dict(rows=rows, chi2=chi2, p=p, ordinal_auc=auc,
                n_unclassified=int((~valid).sum()), n_valid=int(valid.sum()))


def print_class_report(rep, split, cfg_desc, source=None):
    source = CLASS_SOURCE if source is None else source
    log("")
    log("-" * 84)
    log(f"生存类别分层 ({split}, {cfg_desc})")
    log("-" * 84)
    log(f"{'class':<14}{'n':>5}{'events':>8}{'%':>7}"
        f"{'KM median (IQR, d)':>26}{'mean risk':>12}")
    for r in rep["rows"]:
        med = ("not reached" if math.isnan(r["median_os"])
               else f"{r['median_os']:.0f} ({r['q1']:.0f}-{r['q3']:.0f})")
        log(f"{r['name']:<14}{r['n']:>5}{r['events']:>8}{r['pct']:>6.1f}%"
            f"{med:>26}{r['mean_risk']:>12.3f}")
    if not math.isnan(rep["p"]):
        if source == "os":
            # the classes are defined by survival time itself, so the between-group log-rank is significant by construction and carries no information
            log("(类别由真实 OS 定义, 组间 log-rank 属同义反复, 此处不报; 看下面的判别 AUC)")
        else:
            log(f"log-rank chi2={rep['chi2']:.3f}, p={rep['p']:.4g}")
    if not math.isnan(rep["ordinal_auc"]):
        log(f"有序类别判别 AUC (Long -> Short) = {rep['ordinal_auc']:.4f}  "
            f"(0.5=随机, 1.0=完美)")
    if rep["n_unclassified"]:
        log(f"注: {rep['n_unclassified']} 例删失样本随访未跨过时间阈值, 未参与类别统计")
    log(f"类别数 = {len(rep['rows'])} ({' / '.join(r['name'] for r in rep['rows'])})")


# ---------------------------------------------------------------------------
# 8. Training / validation / testing
# ---------------------------------------------------------------------------

def _move(batch, device):
    return (batch["clin"].to(device, non_blocking=True),
            batch["time"].to(device, non_blocking=True),
            batch["event"].to(device, non_blocking=True))


def run_epoch(model, loader, optimizer, scheduler, device, train: bool, grad_clip: float):
    import torch
    model.train(train)

    tot_loss, n = 0.0, 0
    times, events, risks = [], [], []

    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            x, t, e = _move(batch, device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            log_h = model(x)
            loss = cox_ph_loss(log_h.float(), t, e)

            if train:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = x.shape[0]
            tot_loss += float(loss.detach()) * bs
            n += bs
            times.append(t.detach().float().cpu().numpy())
            events.append(e.detach().float().cpu().numpy())
            risks.append(log_h.detach().float().cpu().numpy())

    if train and scheduler is not None:
        scheduler.step()

    t_np = np.concatenate(times)
    e_np = np.concatenate(events)
    r_np = np.concatenate(risks)
    return tot_loss / max(n, 1), t_np, e_np, r_np


def train_one_model(records, tr_idx, va_idx, te_idx, args, device, out_dir: Path, clin):
    import torch

    model = ClinicalHazardNet.build(n_clin=N_CLIN).to(device)
    log(f"[模型] Linear({N_CLIN} -> 1) Cox 头, 输入 = {' + '.join(CLIN_VARS)} (无影像特征)")
    log(f"参数量: {sum(p.numel() for p in model.parameters())} (权重 {N_CLIN} + 偏置 1)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)

    # ---- warmup + cosine ----
    def lr_lambda(epoch):
        if WARMUP_EPOCHS > 0 and epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        p = (epoch - WARMUP_EPOCHS) / max(1, args.epochs - WARMUP_EPOCHS)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(p, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ds_tr = ClinicalDataset(records, tr_idx, clin)
    ds_va = ClinicalDataset(records, va_idx, clin)
    ds_te = ClinicalDataset(records, te_idx, clin)

    ld_tr = make_loader(ds_tr, args.batch_size, True, args.num_workers, SEED)
    ld_va = make_loader(ds_va, args.batch_size, False, args.num_workers, SEED + 1)
    ld_te = make_loader(ds_te, args.batch_size, False, args.num_workers, SEED + 2)
    log(f"DataLoader: train {len(ds_tr)} | val {len(ds_va)} | test {len(ds_te)}")

    ckpt = out_dir / "best_model.pt"
    best_c, best_ep, bad = -np.inf, -1, 0
    history = []

    log("-" * 78)
    log(f"{'epoch':>5} {'lr':>9} {'train_loss':>11} {'val_loss':>9} {'val_C':>7} {'val_tdAUC':>10}")
    log("-" * 78)

    for ep in range(1, args.epochs + 1):
        tr_loss, _, _, _ = run_epoch(model, ld_tr, optimizer, scheduler, device, True, GRAD_CLIP)
        va_loss, vt, ve, vr = run_epoch(model, ld_va, None, None, device, False, 0.0)
        va_met = evaluate_block(vt, ve, vr)
        val_c = va_met["c_index"]
        val_td = _nanmean(list(va_met["td_auc"].values()))
        lr_now = optimizer.param_groups[0]["lr"]

        history.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss,
                            val_c=val_c, val_td_auc=float(val_td), lr=lr_now))

        flag = ""
        if not math.isnan(val_c) and val_c > best_c:
            best_c, best_ep, bad = val_c, ep, 0
            torch.save(dict(model=model.state_dict(), epoch=ep, val_c=val_c,
                            args=vars(args)), ckpt)
            flag = "  *"
        else:
            bad += 1

        if ep % LOG_EVERY == 0 or ep == 1 or flag:
            log(f"{ep:>5d} {lr_now:>9.2e} {tr_loss:>11.4f} {va_loss:>9.4f} "
                f"{val_c:>7.4f} {val_td:>10.4f}{flag}")

        if bad >= PATIENCE:
            log(f"早停: 验证集 C-Index 连续 {PATIENCE} 轮未提升 (best epoch={best_ep})")
            break

    # ---------- load the best weights, then evaluate formally on val / test ----------
    if not ckpt.exists():
        log("[WARN] 未保存任何 checkpoint (验证集 C-Index 全为 NaN), 使用当前权重")
        state = model.state_dict()
    else:
        try:
            state = torch.load(ckpt, map_location=device, weights_only=False)["model"]
        except TypeError:                                   # torch < 1.13
            state = torch.load(ckpt, map_location=device)["model"]
    model.load_state_dict(state)
    model.eval()

    results, preds = {}, {}
    for name, ld, ds in (("val", ld_va, ds_va), ("test", ld_te, ds_te)):
        _, t_, e_, r_ = run_epoch(model, ld, None, None, device, False, 0.0)
        met = evaluate_block(t_, e_, r_)
        met["n"] = int(len(t_))
        met["n_events"] = int(e_.sum())
        met["loss"] = float(cox_ph_loss(
            torch.from_numpy(r_).to(device), torch.from_numpy(t_).to(device),
            torch.from_numpy(e_).to(device)).item())
        results[name] = met
        idx = ds.idx
        preds[name] = dict(cid=[records[i]["cid"] for i in idx], time=t_,
                           event=e_, risk=r_, index=idx)

    # the fitted coefficients: how much each clinical variable moves the log hazard
    w = model.head.weight.detach().float().cpu().numpy().ravel()
    b = float(model.head.bias.detach().float().cpu().item())
    log(f"[系数] log hazard = " + " + ".join(f"{w[i]:+.4f}*{CLIN_VARS[i]}" for i in range(N_CLIN))
        + f" {b:+.4f}  (输入已按训练集统计量标准化)")

    return model, results, preds, history


# ---------------------------------------------------------------------------
# 9. Reports (tables / JSON / KM curves)
# ---------------------------------------------------------------------------

def print_report(results):
    times = list(AUC_TIMES)
    log("")
    log("=" * 96)
    log("评估结果 (CoxPH, 仅临床变量: " + " + ".join(CLIN_VARS) + ", 无影像特征)")
    log("=" * 96)
    head = f"{'split':<6}{'n':>5}{'events':>8}{'loss':>9}{'C-Index':>10}"
    head += "".join(f"{'@' + str(t):>8}" for t in times) + f"{'mean_tdAUC':>12}"
    log(head)
    log("-" * 96)
    for split in ("val", "test"):
        if split not in results:
            continue
        m = results[split]
        row = (f"{split:<6}{m['n']:>5}{m['n_events']:>8}{m['loss']:>9.4f}"
               f"{m['c_index']:>10.4f}")
        vals = [m["td_auc"][t] for t in times]
        row += "".join(f"{v:>8.3f}" if not math.isnan(v) else f"{'—':>8}" for v in vals)
        row += f"{_nanmean(vals):>12.4f}"
        log(row)
    log("=" * 96)
    log("注: td-AUC 为 cumulative/dynamic AUC (IPCW), 时间单位为术后天数。")


def save_outputs(out_dir: Path, records, tr, va, te, results, preds, history, args,
                 classes=None, clin_stats=None):
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) split
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(dict(seed=SEED, ratio=list(SPLIT_RATIO),
                                 train=[records[i]["cid"] for i in tr],
                                 val=[records[i]["cid"] for i in va],
                                 test=[records[i]["cid"] for i in te])), f, indent=2)

    # 2) config & metrics
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(dict(seed=SEED, split_ratio=SPLIT_RATIO, epochs_run=len(history),
                    n_classes=N_CLASSES, class_source=CLASS_SOURCE,
                    survival_cutoffs=list(SURVIVAL_CUTOFFS),
                    survival_cutoff_mode=SURVIVAL_CUTOFF_MODE,
                    require_images=REQUIRE_IMAGES,
                    clinical_vars=list(CLIN_VARS), clinical_stats=clin_stats))
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(cfg), f, indent=2, ensure_ascii=False)

    metrics = {s: dict(n=m["n"], n_events=m["n_events"], loss=m["loss"],
                       c_index=m["c_index"],
                       td_auc={str(k): v for k, v in m["td_auc"].items()})
               for s, m in results.items()}
    metrics["history"] = history

    # 3) class stratification (if computed)
    if classes:
        metrics["classes"] = {}
        with open(out_dir / "class_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "class", "n", "events", "pct", "median_os_days",
                        "os_q1", "os_q3", "mean_log_hazard"])
            for split, (labels, names, rep) in classes.items():
                metrics["classes"][split] = dict(
                    rows=rep["rows"], logrank_chi2=rep["chi2"], logrank_p=rep["p"],
                    ordinal_auc=rep["ordinal_auc"],
                    n_unclassified=rep["n_unclassified"])
                for r in rep["rows"]:
                    w.writerow([split, r["name"], r["n"], r["events"], f"{r['pct']:.2f}",
                                f"{r['median_os']:.1f}" if not math.isnan(r["median_os"]) else "",
                                f"{r['q1']:.1f}", f"{r['q3']:.1f}",
                                f"{r['mean_risk']:.6f}"])

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(metrics), f, indent=2, ensure_ascii=False)

    # 4) per-case predictions
    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "ID", "time_days", "event", "log_hazard", "risk_rank_pct", "class"])
        for split, p in preds.items():
            r = p["risk"]
            order = np.argsort(np.argsort(r)) / max(len(r) - 1, 1)
            labels = classes[split][0] if classes and split in classes else None
            names = classes[split][1] if classes and split in classes else None
            for i in range(len(r)):
                cls = (names[labels[i]] if (labels is not None and labels[i] >= 0) else "")
                w.writerow([split, p["cid"][i], f"{p['time'][i]:.1f}", int(p["event"][i]),
                            f"{r[i]:.6f}", f"{order[i]:.4f}", cls])


def _new_fig():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        log("[绘图] 未安装 matplotlib, 跳过作图")
        return None


def plot_km_classes(time, event, labels, names, out_path: Path, title_suffix=""):
    """Plot KM curves per class (works for 2 or 3 classes); returns the median survival of each class."""
    plt = _new_fig()
    if plt is None:
        return {}

    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()

    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=150)
    meds = {}
    for k, name in enumerate(names):
        m = labels == k
        if m.sum() == 0:
            continue
        kt, ks = km_curve(time[m], event[m])
        ax.step(kt, ks, where="post", color=CLASS_COLORS[k % len(CLASS_COLORS)], lw=1.8,
                label=f"{name} (n={int(m.sum())})")
        meds[name] = median_survival(kt, ks)

    valid = labels >= 0
    chi2, p = (float("nan"), float("nan"))
    if valid.sum() > 1 and len(np.unique(labels[valid])) > 1:
        chi2, p = logrank_test(time[valid], event[valid], labels[valid])

    ax.set_xlabel("Time since surgery (days)")
    ax.set_ylabel("Overall survival probability")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, float(np.nanmax(time)) * 1.02)
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    p_str = "n/a" if math.isnan(p) else f"{p:.3g}"
    ax.set_title(f"{len(names)}-class risk stratification{title_suffix} "
                 f"(log-rank p={p_str})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return meds


def plot_risk_box(time, risk, labels, names, out_path: Path, title_suffix=""):
    """os mode: plot the distribution of predicted risk within each survival class, to see whether the risk separates long/short."""
    plt = _new_fig()
    if plt is None:
        return

    time = np.asarray(time, dtype=np.float64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    data, ticks = [], []
    for k, name in enumerate(names):
        m = labels == k
        if m.sum() == 0:
            continue
        data.append(risk[m])
        ticks.append(f"{name}\nn={int(m.sum())}")
    if not data:
        return

    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=150)
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#212121", lw=1.2))
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(CLASS_COLORS[i % len(CLASS_COLORS)])
        box.set_alpha(0.55)
        box.set_edgecolor("#424242")
    ax.set_xticks(range(1, len(ticks) + 1))
    ax.set_xticklabels(ticks, fontsize=8)
    ax.set_ylabel("Predicted log hazard (higher = shorter survival)")
    ax.grid(alpha=0.25, ls="--", lw=0.6, axis="y")
    ax.set_title(f"Predicted risk by {len(names)}-class survival group{title_suffix}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)



# ---------------------------------------------------------------------------
# 10. Main entry
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="UPENN-GBM CoxPH survival baseline (仅临床变量)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    p.add_argument("--limit", type=int, default=None, help="仅用 N 例 (冒烟测试)")
    p.add_argument("--n-classes", type=int, default=N_CLASSES, choices=[2, 3],
                   help="生存类别数: 2 = Long/Short, 3 = Long/Intermediate/Short")
    p.add_argument("--class-source", type=str, default=CLASS_SOURCE, choices=["risk", "os"],
                   help="risk = 按预测风险分位分组 (KM); os = 按真实 OS 天数分组 (AUC)")
    p.add_argument("--survival-cutoffs", type=str, default=None,
                   help="仅 --class-source os 生效, 逗号分隔的天数阈值, 如 182,730"
                        " (默认取配置区 SURVIVAL_CUTOFFS)")
    p.add_argument("--dry-run", action="store_true", help="只建索引/临床矩阵/切分")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_deps()
    import torch

    # command line can override the class settings in the config; later default arguments follow
    global N_CLASSES, CLASS_SOURCE, SURVIVAL_CUTOFFS, SURVIVAL_CUTOFF_MODE
    N_CLASSES, CLASS_SOURCE = args.n_classes, args.class_source
    class_names(N_CLASSES)                     # validate the value early
    if args.survival_cutoffs:
        cuts = tuple(float(x) for x in str(args.survival_cutoffs).split(",") if x.strip())
        if len(cuts) < N_CLASSES - 1:
            log(f"[FATAL] --survival-cutoffs 需要至少 {N_CLASSES - 1} 个阈值, 收到 {len(cuts)} 个")
            sys.exit(1)
        SURVIVAL_CUTOFFS = cuts
        SURVIVAL_CUTOFF_MODE = "fixed"     # explicit day thresholds were given, so they are no longer derived from the data

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("=" * 78)
    log("UPENN-GBM survival baseline (CoxPH, 仅临床变量: " + " + ".join(CLIN_VARS) + ", 无影像特征)")
    log("=" * 78)
    log(f"torch {torch.__version__} | device {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f"临床表    : {CLIN_CSV}")
    log(f"输出目录  : {out_dir}")
    log(f"队列口径  : {'与影像脚本一致 (要求影像目录与 ' + MODALITIES[0] + ' 文件存在, 不读取)' if REQUIRE_IMAGES else '全部有效 OS 病例'}")
    log(f"生存类别  : {N_CLASSES} 类 ({' / '.join(class_names(N_CLASSES))}), "
        f"划分依据 = {'预测风险' if CLASS_SOURCE == 'risk' else '真实 OS 天数'}")

    set_seed(SEED)
    log(f"随机种子  : {SEED} (python / numpy / torch / cudnn 全部固定)")

    # ---- 1) index ----
    log("-" * 78)
    log("[1/4] 构建病患索引")
    records = build_records(limit=args.limit)
    if len(records) < 10:
        log("[FATAL] 有效病例过少, 终止")
        sys.exit(1)

    # ---- 2) split ----
    log("-" * 78)
    log("[2/4] 生成 train/val/test 切分 (索引级, 不移动数据)")
    tr, va, te = make_splits(records)
    describe_split("train", records, tr)
    describe_split("val", records, va)
    describe_split("test", records, te)
    log(f"    合计: {len(tr)}/{len(va)}/{len(te)} = "
        f"{len(tr)/len(records)*100:.1f}%/{len(va)/len(records)*100:.1f}%/"
        f"{len(te)/len(records)*100:.1f}%")

    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(dict(seed=SEED, ratio=list(SPLIT_RATIO),
                                 train=[records[i]["cid"] for i in tr],
                                 val=[records[i]["cid"] for i in va],
                                 test=[records[i]["cid"] for i in te])), f, indent=2)
    log(f"    切分清单已保存: {out_dir / 'splits.json'}")

    # in os mode the cut points come from the OS distribution of this cohort (2 classes = median); val/test share the same boundary
    if CLASS_SOURCE == "os" and SURVIVAL_CUTOFF_MODE == "median":
        SURVIVAL_CUTOFFS = derive_survival_cutoffs([r["time"] for r in records], N_CLASSES)
        cut_txt = "/".join(f"{c:.0f}" for c in SURVIVAL_CUTOFFS[:N_CLASSES - 1])
        which = "中位数" if N_CLASSES == 2 else "33.3/66.7 分位"
        log(f"[类别] os 模式切点取自本队列 OS 分布: {cut_txt} 天 (n={len(records)} 的{which})")

    # ---- 3) clinical matrix ----
    log("-" * 78)
    log(f"[3/4] 编码临床变量 {' + '.join(CLIN_VARS)} (统计量只取训练集)")
    clin, clin_stats = build_clinical_matrix(records, tr)

    if args.dry_run:
        log("-" * 78)
        log("--dry-run: 跳过训练。检查 splits.json 与临床矩阵后移除该参数即可开跑。")
        return

    # ---- 4) training ----
    log("-" * 78)
    log(f"[4/4] 训练 (Linear({N_CLIN} -> 1) Cox 头, epochs={args.epochs}, batch={args.batch_size}, lr={args.lr})")
    model, results, preds, history = train_one_model(records, tr, va, te, args, device, out_dir, clin)

    # ---- report ----
    log("-" * 78)
    log("评估与输出")
    print_report(results)

    # survival-class stratification (N_CLASSES decides 2 classes Long/Short or 3 classes)
    classes = {}
    if CLASS_SOURCE == "risk":
        q_desc = "（中位切分）" if N_CLASSES == 2 else "（33/66 分位）"
        cfg_desc = f"{N_CLASSES} 类, 按预测风险{q_desc}"
    else:
        cut = "/".join(f"{c:.0f}" for c in SURVIVAL_CUTOFFS[:N_CLASSES - 1])
        cfg_desc = f"{N_CLASSES} 类, 按真实 OS 阈值 {cut} 天"
    for split in ("val", "test"):
        if split not in preds:
            continue
        p = preds[split]
        labels, names = assign_classes(p["risk"], p["time"], p["event"],
                                       n_classes=N_CLASSES, source=CLASS_SOURCE)
        rep = summarize_classes(p["time"], p["event"], p["risk"], labels, names,
                                source=CLASS_SOURCE)
        classes[split] = (labels, names, rep)
        if split == "test":
            print_class_report(rep, "test", cfg_desc, source=CLASS_SOURCE)

    save_outputs(out_dir, records, tr, va, te, results, preds, history, args, classes,
                 clin_stats=clin_stats)

    if MAKE_PLOTS and "test" in classes:
        labels, names, _ = classes["test"]
        p = preds["test"]
        if CLASS_SOURCE == "risk":
            # stratified by predicted risk -> KM curves (corresponds to Fig.2c of the paper)
            out_png = out_dir / f"km_test_{N_CLASSES}class.png"
            plot_km_classes(p["time"], p["event"], labels, names, out_png,
                            title_suffix=" (test)")
            log(f"KM 曲线: {out_png}")
        else:
            # grouped by observed OS -> risk-score distribution (a KM curve would be a tautology here, so it is not drawn)
            out_png = out_dir / f"risk_box_test_{N_CLASSES}class.png"
            plot_risk_box(p["time"], p["risk"], labels, names, out_png,
                          title_suffix=" (test)")
            log(f"风险分布图: {out_png}")

    log("")
    log(f"完成。结果目录: {out_dir}")
    produced = ["metrics.json", "predictions.csv", "splits.json", "config.json",
                "class_summary.csv"]
    for extra in (f"km_test_{N_CLASSES}class.png",
                  f"risk_box_test_{N_CLASSES}class.png",
                  "best_model.pt"):
        if (out_dir / extra).exists():
            produced.append(extra)
    log("  " + " / ".join(produced))


if __name__ == "__main__":
    main()
