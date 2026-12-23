#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UPENN-GBM 3D MRI survival baseline (CoxPH) - refined, single model (one backbone), single modality: FLAIR only
============================================================================
Reference: Khanna R. et al. "Foundation Model-Enhanced Multimodal Survival Prediction
      in Glioblastoma Across Multi-Institutional Cohorts", npj Precis. Oncol. 2026.
      Official code: FM_GBMSurv-master/ (transforms/transforms.py + configs/*/base_config.yaml)

This script is copied from UPENN-baseline.py; only the **image data pipeline** is rewritten (sections 1.3, 4 and 5).
Everything else is left untouched line by line:

  [CHANGED] Image processing follows the official transforms.py exactly: same MONAI transforms, same parameters, same order
         3D MRI, modality FLAIR only (the other three modalities are never read)
         -> LoadImaged -> per-channel z-score (non-zero voxels only, on the original voxel grid)
         -> Orientationd(RAS) -> Spacingd(1 mm isotropic) -> CropForegroundd (background removal)
         -> 96^3 ROI   train: seg_weighted / random (a new random crop for every sample)
                      val/test: tumor_centered / center_crop
         -> augmentation: RandShiftIntensity(+-0.1, p=0.3) + RandScaleIntensity(x 0.9~1.1, p=0.3)
         Difference from the baseline: the baseline does "pad to a cube -> resize to 112^3 -> z-score including
         background -> crop 96^3 -> random flips on 3 axes", which stretches the anatomy and puts background into mean/std. No resize and no flip here.
  [UNCHANGED] patient selection and splits (section 3 build_records / make_splits: IDH filtering, OS, stratified split)
  [UNCHANGED] 3D backbone and Cox head (section 6: swin3d_t etc., FUSION), training hyper-parameters, loss, metrics, outputs

Single model (one backbone, BACKBONE) on a single modality (FLAIR only), no clinical variable,
no feature concatenation with a second backbone (for that, see UPENN-baseline-refined-WU-combine-FLAIR.py):
    3D MRI, modality FLAIR only -> ROI [1, 96, 96, 96]
      -> 3D CNN backbone, 12 options in total (see section 6):
           r3d_18 / mc3_18 / r2plus1d_18        (torchvision, Kinetics-400)
           resnet10 / 18 / 34 / 50 / 101 / 152  (built-in, inflated from 2D ImageNet)
           swin3d_t / swin3d_s / swin3d_b       (torchvision, Kinetics-400)
      -> multimodal fusion (FUSION): early = the first Conv3d takes 4 channels and sums them linearly;
         stem_concat = each modality passes the same stem, outputs are concatenated on channels, then fused by a 1x1 conv
      -> GlobalAvgPool -> FC(192) -> log relative hazard
      -> CoxPH negative partial log-likelihood

Metrics (same as the paper):
    * Harrell's C-Index              -- overall discrimination over the whole follow-up
    * td-AUC (cumulative/dynamic AUC, IPCW) -- 180~600 days, one time point every 60 days

Data split (same as the baseline, NOT changed to the official one):
    * train/val/test = 7:1:2, **indices generated from a fixed seed inside the code** (soft-coded),
      no image file is copied or moved; the split is saved to splits.json for reproducibility.
    * stratified by event status x OS quartile, so the three subsets share the same survival shape.

Dependencies: torch / torchvision / nibabel / monai (official requirements: monai==1.5.2).

Survival classes (configurable in section 1.7, also overridable with --n-classes / --class-source):
    * N_CLASSES=3: Long / Intermediate / Short   (33/66 percentiles of the paper)
    * N_CLASSES=2: Long / Short                  (median split)
    * CLASS_SOURCE="risk": groups by predicted-risk quantiles -> KM curves + median survival per group
    * CLASS_SOURCE="os"  : groups by observed OS days -> class-discrimination AUC (long vs. short)
    This setting only affects the post-hoc stratification; it never changes the Cox training objective, and C-Index / td-AUC do not depend on the number of classes.

Usage:
    python UPENN-baseline-refined-WU-FLAIR.py                    # full training + evaluation
    python UPENN-baseline-refined-WU-FLAIR.py --dry-run          # build index / cache / splits only
    python UPENN-baseline-refined-WU-FLAIR.py --epochs 3 --limit 32   # smoke test
    python UPENN-baseline-refined-WU-FLAIR.py --n-classes 2           # 2 classes: Long / Short
    python UPENN-baseline-refined-WU-FLAIR.py --n-classes 2 --class-source os   # long/short by observed OS
============================================================================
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

# MONAI: the transform classes used by the official preprocessing (same names and parameters as FM_GBMSurv-master/transforms/transforms.py).
# If MONAI is missing, do not fail here; ensure_deps reports all missing dependencies together.
try:
    from monai.data import set_track_meta
    from monai.transforms import (Compose, Randomizable, MapTransform, LoadImaged,
                                  EnsureChannelFirstd, NormalizeIntensityd,
                                  ScaleIntensityRangePercentilesd, Orientationd, Spacingd,
                                  CropForegroundd, RandSpatialCropd, RandWeightedCropd,
                                  CenterSpatialCropd, SpatialPadd, RandShiftIntensityd,
                                  RandScaleIntensityd)
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False

# ---------------------------------------------------------------------------
# 1. Configuration (every tunable lives here; no magic numbers elsewhere)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

# ---- 1.1 Paths ----
DATA_ROOT = SCRIPT_DIR / "data" / "Upenn-GBM-image"
CLIN_CSV = DATA_ROOT / "UPENN-GBM_clinical_info_v2.1_cleaned.csv"
# Output directory is separate from the baseline, so runs/upenn_baseline is never overwritten
OUT_DIR = SCRIPT_DIR / "runs" / "upenn_baseline_refined_wu_FLAIR"
# own cache: it is built from this modality alone, so the cache of the other scripts is never reused
CACHE_DIR = OUT_DIR / "cache"   # .npz cache of the deterministic official stage (safe to delete, rebuilt automatically)

# ---- 1.2 Clinical table columns ----
COL_ID = "ID"
COL_TIME = "Survival_from_surgery_days_UPDATED"   # OS time (days)
COL_STATUS = "Survival_Status"                    # Deceased / Living
COL_CENSOR = "Survival_Censor"                    # optional, explicit censoring flag
COL_IDH = "IDH1"                                  # the paper excludes IDH-mutant cases

EXCLUDE_IDH_MUTANT = True   # same as the paper: keep IDH-wildtype only (2021 WHO GBM definition)
MIN_SURVIVAL_DAYS = 1.0     # drop dirty records with OS <= 0

# ---- 1.3 Image preprocessing (taken item by item from the official FM_GBMSurv-master; the official config for BrainSegFounder/Swin) ----
# single-modality ablation: only FLAIR is read; preprocessing (z-score, foreground crop) uses this volume alone
MODALITIES = ("FLAIR",)
IN_CHANNELS = len(MODALITIES)
ORIENTATION = "RAS"          # Orientationd; the default of the official config when it is not specified
PIXDIM = (1.0, 1.0, 1.0)     # Spacingd: resample to 1 mm isotropic (bilinear), keeps the true physical size
NORM_METHOD = "z_score"      # official get_normalization_transform:
                             #   "z_score"    : NormalizeIntensityd(nonzero=True, channel_wise=True)
                             # mean/std estimated per modality from non-zero (brain) voxels only -- used by the Swin family
                             # "percentile" : scale the 5~95th percentiles to [0, 1] -- used by BrainMVP (UniFormer)
PATCH_SHAPE = (96, 96, 96)   # official train_patch_shape = val_patch_shape = [96, 96, 96]
ROI_SIZE = PATCH_SHAPE[0]    # network input edge length (section 6: Swin3D requires it to be divisible by 32)
TRAIN_ROI_TYPE = "random"    # official train_roi_type: "seg_weighted" (needs tumor segmentation) / "random"
VAL_ROI_TYPE = "center_crop" # official val_roi_type  : "tumor_centered" (needs tumor segmentation) / "center_crop"
                             # The local UPENN-GBM folders contain only the 4 modalities and no segmentation -> default to the two seg-free branches
                             # (these are the two used by the official Triad config).
SEG_SUFFIX = None            # Suffix of the segmentation file, e.g. "struct_seg" -> {ID}_struct_seg.nii.gz.
                             # Once segmentations are available, set it here and switch TRAIN/VAL_ROI_TYPE to seg_weighted / tumor_centered.
                             # If any case lacks a segmentation, seg is not used at all (same as the official dict_to_list); no case is dropped.
SHIFT_INTENSITY = 0.3        # probability of RandShiftIntensityd(offsets=0.1), official training.shift_intensity
SCALE_INTENSITY = 0.3        # probability of RandScaleIntensityd(factors=0.1), official training.scale_intensity
CACHE_DTYPE = "float32"      # cache precision, cast to float32 before the network; "float32" is exactly what the official code uses, at twice the disk space
                             # measured disk usage: about 34 MB/case (float16, after foreground cropping) -> about 18 GB for 528 cases

# ---- 1.4 Model ----
BACKBONE = "resnet34"         # backbone options (three families, see section 6):
                            # torchvision video ResNet : r3d_18 / mc3_18 / r2plus1d_18   (Kinetics-400)
                            # built-in 3D ResNet family: resnet10 / 18 / 34 / 50 / 101 / 152
                            # (no Kinetics weights -> inflated from 2D ImageNet weights)
                            #   torchvision Swin3D      : swin3d_t / swin3d_s / swin3d_b  (Kinetics-400)
PRETRAINED = True           # whether to load pretrained weights (falls back to random init if the download fails)
PRETRAIN_SOURCE = "auto"    # source of the pretrained weights: "auto" / "kinetics" / "imagenet2d" / "none"
                            # auto = pick by backbone: use Kinetics when available,
                            # resnet* has no Kinetics -> inflate 2D ImageNet weights along the temporal axis
FUSION = "early"            # multimodal fusion mode ("early" / "stem_concat"):
                            # "early"       the first Conv3d takes 4 channels directly -- the 4 modalities are
                            # linearly weighted and summed in the very first convolution and cannot be separated afterwards (same as the paper, default)
                            # "stem_concat" each modality passes the same stem (conv + BN + ReLU),
                            # outputs are concatenated on channels, fused by a 1x1x1 conv, then BN + ReLU
                            # each modality is convolved and non-linearly activated before concatenation, so information is not mixed too early;
                            # it even has slightly fewer parameters (r3d_18: 25.9K vs 37.6K)
STEM_STRIDE_Z = 2           # stride of the first conv along depth; 2 saves a lot of GPU memory (common for medical 3D)
FEATURE_DIM = 192           # same reduction as the paper: 768 -> 192
DROPOUT = 0.2               # paper figure: Dropout(0.2)
FREEZE_BACKBONE = False     # True = freeze the backbone and train only the Cox head (feature extraction + linear Cox)

# ---- 1.5 Training ----
SEED = 2024                 # fixed random seed: controls the split and the initialization
SPLIT_RATIO = (0.70, 0.1, 0.2)   # train / val / test
SPLIT_SOURCE = "seed"       # "seed": generated from SEED; "csv": read SPLIT_CSV
SPLIT_CSV = None            # two columns: ID,split (train/val/test)

EPOCHS = 50
BATCH_SIZE = 8
NUM_WORKERS = 8
LR_BACKBONE = 5e-5          # paper: backbone peak learning rate 5e-5
LR_HEAD = 1e-3              # the randomly initialized head needs a larger lr
WEIGHT_DECAY = 1e-4         # paper: applied to the head only
WARMUP_EPOCHS = 5           # paper: 5 warmup epochs, then cosine annealing
GRAD_CLIP = 1.0
AMP = False                  # automatic mixed precision (bf16 preferred)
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
SAVE_FEATURES = False       # True: also export the backbone GAP features (512-d) -> features_{split}.npy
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
    """Random seed of each DataLoader worker (makes multi-process augmentation reproducible)."""
    import torch
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def ensure_deps():
    missing = []
    for mod in ("torch", "torchvision", "nibabel"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if not HAS_MONAI:
        missing.append("monai")
    if missing:
        log(f"[FATAL] 缺少依赖: {', '.join(missing)}")
        log("        请先安装: pip install torch torchvision nibabel monai "
            "(官方 requirements: monai==1.5.2)")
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


def build_records(limit=None):
    """
    Read the clinical table, intersect it with the image folders and return the list of records.
    Each record: dict(cid, img_dir, time, event, n_modalities)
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
        img_dir = DATA_ROOT / cid
        if not img_dir.is_dir():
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

        # check that all 4 modality files exist
        paths = [img_dir / f"{cid}_{m}.nii.gz" for m in MODALITIES]
        n_ok = sum(p.exists() for p in paths)
        if n_ok < IN_CHANNELS:
            n_short += 1
            continue

        records.append(dict(cid=cid, img_dir=str(img_dir), time=float(t), event=int(event),
                            n_modalities=n_ok))

    records.sort(key=lambda d: d["cid"])
    log(f"  跳过: 无影像目录 {n_no_dir} | 无有效 OS {n_no_time} | "
        f"IDH 突变 {n_idh} | 模态不全/状态缺失 {n_short}")
    log(f"  入组病例: {len(records)}")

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
    Only indices are divided in memory: no image is read or written, and no file is moved.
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
# 4. Image preprocessing (follows the official FM_GBMSurv-master/transforms/transforms.py)
# ---------------------------------------------------------------------------
# The official code writes the per-sample pipeline as one MONAI Compose. MONAI's CacheDataset caches everything
# before the first random transform; the same boundary is used here to split it into two stages:
# Stage A (deterministic, computed once per case when the cache is built):
# LoadImaged -> EnsureChannelFirstd -> normalization -> Orientationd -> Spacingd -> CropForegroundd
# Stage B (computed on every sample): ROI crop -> SpatialPadd -> intensity augmentation
# Both stages use the same transform classes, parameters and order as the official code; only the stage-A result is
# stored as npz (the official default is train_cache_rate=0, re-decompressing the NIfTI every epoch).
#
# About the CropForegroundd margin: the official branches are not identical --
# random / seg_weighted / tumor_centered use margin=0, center_crop uses margin=1.
# The cache always stores the margin=1 crop (i.e. the output of the official center_crop); the other branches re-crop
# with margin=0 at the start of stage B -- the margin=1 box contains the margin=0 box, so re-computing the
# foreground bounding box on the cropped array gives exactly the official margin=0 box; the result is voxel-identical.


def get_normalization_transform(norm_method=None):
    """Taken verbatim from the official get_normalization_transform: z_score for Swin/BrainSegFounder, percentile for BrainMVP."""
    norm_method = NORM_METHOD if norm_method is None else norm_method
    if norm_method == "percentile":
        return ScaleIntensityRangePercentilesd(keys=["image"], lower=5, upper=95,
                                              b_min=0.0, b_max=1.0, channel_wise=True)
    if norm_method == "z_score":
        return NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)
    raise ValueError(f"Unsupported normalization method {norm_method}")


def build_cache_transform(with_seg: bool):
    """Stage A: the deterministic first half shared by all official branches (CropForegroundd fixed to margin=1, see above)."""
    keys = ["image", "seg"] if with_seg else ["image"]
    return Compose([
        LoadImaged(keys=keys, allow_missing_keys=True),
        EnsureChannelFirstd(keys=keys, allow_missing_keys=True),
        get_normalization_transform(),
        Orientationd(keys=keys, axcodes=ORIENTATION, labels=None, allow_missing_keys=True),
        Spacingd(keys=keys, pixdim=PIXDIM,
                 mode=["bilinear", "nearest"] if with_seg else "bilinear",
                 allow_missing_keys=True),
        CropForegroundd(keys=keys, source_key="image", margin=1, allow_missing_keys=True),
    ])


# The two classes below are taken verbatim from the official transforms.py (SmartWeightedCrop / TumorCenterCrop).
if HAS_MONAI:
    class SmartWeightedCrop(Randomizable, MapTransform):
        """Random crop weighted by the segmentation when a seg exists, otherwise plain random crop."""
        def __init__(self, keys, spatial_size, seg_key="seg"):
            super().__init__(keys)
            self.spatial_size = spatial_size
            self.seg_key = seg_key
            self.weighted_crop = RandWeightedCropd(keys=keys, w_key=seg_key,
                                                  spatial_size=spatial_size, num_samples=1)
            self.random_crop = RandSpatialCropd(keys=keys, roi_size=spatial_size,
                                                random_size=False, allow_missing_keys=True)

        def set_random_state(self, seed=None, state=None):
            super().set_random_state(seed, state)
            self.weighted_crop.set_random_state(seed, state)
            self.random_crop.set_random_state(seed, state)
            return self

        def randomize(self, data=None):
            pass  # the inner crops randomize themselves in __call__

        def __call__(self, data):
            d = dict(data)
            has_seg = self.seg_key in d and d[self.seg_key] is not None
            if has_seg:
                result = self.weighted_crop(d)
                d = result[0] if isinstance(result, list) else result
            else:
                d = self.random_crop(d)
            return d

    class TumorCenterCrop(MapTransform):
        """Deterministic crop centered on the tumor centroid; centered on the image when no seg is available."""
        def __init__(self, keys, spatial_size, seg_key="seg", image_key="image"):
            super().__init__(keys)
            self.spatial_size = np.array(spatial_size)
            self.seg_key = seg_key
            self.image_key = image_key

        def __call__(self, data):
            d = dict(data)

            has_seg = self.seg_key in d and d[self.seg_key] is not None

            if has_seg:
                # Get tumor center of mass
                seg = d[self.seg_key]

                tumor_mask = seg > 0  # assuming 0 is background

                if tumor_mask.sum() > 0:
                    if tumor_mask.ndim == 4:
                        tumor_mask = tumor_mask[0]

                    indices = np.argwhere(tumor_mask)
                    center = indices.mean(axis=0).astype(int)
                else:
                    center = np.array(d[self.image_key].shape[1:]) // 2
            else:
                # no seg available, use image center
                center = np.array(d[self.image_key].shape[1:]) // 2

            # Apply crop centered on this point
            for key in self.keys:
                if key in d:
                    d[key] = self._apply_center_crop(d[key], center)

            return d

        def _apply_center_crop(self, img, center):
            img_shape = np.array(img.shape[1:])
            start = center - self.spatial_size // 2
            end = start + self.spatial_size
            start = np.maximum(0, start)
            end = np.minimum(img_shape, end)
            for i in range(len(start)):
                if end[i] - start[i] < self.spatial_size[i]:
                    if start[i] == 0:
                        end[i] = min(self.spatial_size[i], img_shape[i])
                    elif end[i] == img_shape[i]:
                        start[i] = max(0, img_shape[i] - self.spatial_size[i])
            slices = [slice(None)]
            slices.extend([slice(int(s), int(e)) for s, e in zip(start, end)])
            return img[tuple(slices)]


def _drop_seg(d):
    """seg is only used to locate the crop and is not needed afterwards (official DeleteItemsd(keys=['seg']); here seg may be absent)."""
    d.pop("seg", None)
    return d


def build_sample_transform(roi_type: str, with_seg: bool):
    """Stage B: the "crop" step of each official ROI branch and everything after it, with identical parameters and order."""
    P = PATCH_SHAPE
    aug = [
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=SHIFT_INTENSITY),
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=SCALE_INTENSITY),
    ]
    if roi_type == "random":
        # official: CropForegroundd(margin=0) -> RandSpatialCropd -> SpatialPadd.
        # SpatialPadd is moved before the crop here: identical when every axis >= 96; with an axis < 96 the official order raises.
        return Compose([
            CropForegroundd(keys=["image"], source_key="image"),
            SpatialPadd(keys=["image"], spatial_size=P, mode="constant"),
            RandSpatialCropd(keys=["image"], roi_size=P, random_size=False),
            *aug,
        ])
    if roi_type == "seg_weighted":
        # official: CropForegroundd(margin=0) -> SmartWeightedCrop -> drop seg -> SpatialPadd.
        # The leading SpatialPadd equals the internal pad of RandWeightedCropd; without seg it keeps the random crop in bounds.
        return Compose([
            CropForegroundd(keys=["image", "seg"], source_key="image", allow_missing_keys=True),
            SpatialPadd(keys=["image"], spatial_size=P, mode="constant"),
            SmartWeightedCrop(keys=["image"], seg_key="seg", spatial_size=P),
            _drop_seg,
            SpatialPadd(keys=["image"], spatial_size=P, mode="constant"),
            *aug,
        ])
    if roi_type == "center_crop":
        # official: CropForegroundd(margin=1) -> CenterSpatialCropd -> SpatialPadd
        # (the cache is already the margin=1 crop, so the foreground is not cropped again)
        return Compose([
            CenterSpatialCropd(keys=["image"], roi_size=P),
            SpatialPadd(keys=["image"], spatial_size=P, mode="constant"),
        ])
    if roi_type == "tumor_centered":
        return Compose([
            CropForegroundd(keys=["image", "seg"], source_key="image", allow_missing_keys=True),
            TumorCenterCrop(keys=["image"], seg_key="seg", spatial_size=P),
            _drop_seg,
            SpatialPadd(keys=["image"], spatial_size=P, mode="constant"),
        ])
    raise ValueError(f"Unsupported roi_type: {roi_type}. "
                     f"Supported types: random, seg_weighted, center_crop, tumor_centered")


def _reseed(tfm, base_seed: int):
    """
    Seed the MONAI random transforms of stage B one by one. Each holds its own numpy Generator,
    so the global np.random set by seed_worker does not reach them, and nothing is reproducible without explicit seeding.
    (Compose.set_random_state is not used: it would give every child transform the same RNG state, making them correlated.)
    """
    for i, t in enumerate(tfm.transforms):
        if isinstance(t, Randomizable):
            t.set_random_state(seed=base_seed + i)


def preprocess_case(img_dir: Path, cid: str, with_seg: bool, tfm):
    """Run the official stage A and return (image array, binary seg array or None)."""
    item = {"image": [str(img_dir / f"{cid}_{m}.nii.gz") for m in MODALITIES]}
    if with_seg:
        item["seg"] = str(img_dir / f"{cid}_{SEG_SUFFIX}.nii.gz")
    d = tfm(item)
    img = np.ascontiguousarray(d["image"].as_tensor().numpy())
    seg = None
    if with_seg:
        seg = (d["seg"].as_tensor().numpy() > 0).astype(np.uint8)   # official Lambdad: (x > 0).astype(float32)
    return img, seg


def build_cache(records, cache_dir: Path, rebuild=False, with_seg=False):
    """Cache the official stage-A result as npz, so NIfTI decompression, reorientation and resampling do not run every epoch."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if rebuild or not (cache_dir / f"{r['cid']}.npz").exists()]
    if not todo:
        log(f"缓存已就绪: {len(records)} 例 ({cache_dir})")
        return
    log(f"构建预处理缓存 (官方 A 段): {len(todo)}/{len(records)} 例 -> {cache_dir}")
    dt = np.float16 if CACHE_DTYPE == "float16" else np.float32
    set_track_meta(True)        # official driver.py: set_track_meta(True); Orientationd / Spacingd need the affine
    tfm = build_cache_transform(with_seg)
    t0 = time.time()
    try:
        for k, rec in enumerate(todo, 1):
            dst = cache_dir / f"{rec['cid']}.npz"
            try:
                img, seg = preprocess_case(Path(rec["img_dir"]), rec["cid"], with_seg, tfm)
                np.savez(dst, img=img.astype(dt), seg=seg if seg is not None else np.empty(0, np.uint8),
                         ok=np.uint8(1))
            except Exception as ex:
                log(f"  [WARN] {rec['cid']} 预处理失败 -> 该病例按全零体积处理: {ex}")
                np.savez(dst, img=np.zeros((IN_CHANNELS,) + tuple(PATCH_SHAPE), dtype=dt),
                         seg=np.empty(0, np.uint8), ok=np.uint8(0))
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                log(f"  {k}/{len(todo)}  ({el:.0f}s, {el / k:.2f}s/例)")
    finally:
        set_track_meta(False)   # stage-B inputs are plain tensors without meta (official ToTensord(track_meta=False) at the end)


def resolve_seg(records):
    """
    Return True when SEG_SUFFIX is set and **every** case has a segmentation file.
    If any case lacks one, seg is not used at all (as the official dict_to_list does); no case is dropped.
    """
    if not SEG_SUFFIX:
        return False
    missing = [r["cid"] for r in records
               if not (Path(r["img_dir"]) / f"{r['cid']}_{SEG_SUFFIX}.nii.gz").exists()]
    if missing:
        log(f"[seg] SEG_SUFFIX={SEG_SUFFIX!r} 但 {len(missing)}/{len(records)} 例缺分割 -> 整体不用 seg")
        return False
    return True


# ---------------------------------------------------------------------------
# 5. Dataset / DataLoader
# ---------------------------------------------------------------------------

class SurvivalDataset:
    """Read the stage-A cache; run the official stage B on every sample (training: random ROI crop + intensity augmentation; validation/test: deterministic crop)."""

    def __init__(self, records, idx, cache_dir: Path, train: bool, roi_type: str, with_seg: bool):
        self.records = records
        self.idx = np.asarray(idx, dtype=int)
        self.cache_dir = Path(cache_dir)
        self.train = train
        self.with_seg = with_seg
        self.tfms = build_sample_transform(roi_type, with_seg)
        self._n = 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch
        from torch.utils.data import get_worker_info
        i = int(self.idx[k])
        rec = self.records[i]
        with np.load(self.cache_dir / f"{rec['cid']}.npz") as z:
            vol, ok = z["img"], int(z["ok"])
            seg = z["seg"] if self.with_seg else None

        if not ok:      # case whose preprocessing failed: same as the baseline, treated as an all-zero volume
            v = torch.zeros((IN_CHANNELS,) + tuple(PATCH_SHAPE), dtype=torch.float32)
        else:
            d = {"image": torch.from_numpy(vol).float()}          # cache -> float32 (the official code is float32 throughout)
            if self.with_seg:
                d["seg"] = torch.from_numpy(seg).float()
            if self.train:
                # one deterministic seed per worker per sample; worker_id=0 in the main process (num_workers=0)
                info = get_worker_info()
                self._n += 1
                _reseed(self.tfms, SEED + (info.id if info else 0) * 10 ** 6 + self._n)
            v = self.tfms(d)["image"].float().contiguous()

        return dict(vol=v, time=torch.tensor(rec["time"], dtype=torch.float32),
                    event=torch.tensor(float(rec["event"]), dtype=torch.float32),
                    index=torch.tensor(i, dtype=torch.long))


def make_loader(ds, batch_size, train: bool, num_workers: int, seed: int):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, pin_memory=True, drop_last=False,
                      generator=g, worker_init_fn=seed_worker,
                      persistent_workers=(num_workers > 0))


# ---------------------------------------------------------------------------
# 6. 3D backbone + CoxPH prediction head
# ---------------------------------------------------------------------------
# Backbones come in three families, selected by BACKBONE:
#
# (a) torchvision video ResNet, Kinetics-400 pretrained
#         mc3_18     11.6M   r3d_18     33.3M   r2plus1d_18  31.4M
# (b) built-in 3D ResNet family, inflated from 2D ImageNet weights
#         resnet10   14.5M   resnet18   33.3M   resnet34     63.6M
#         resnet50   46.6M   resnet101  85.6M   resnet152   117.8M
# (c) torchvision Swin3D, Kinetics-400 pretrained (same family as the SwinViT of the paper)
#         swin3d_t   28.0M   swin3d_s   49.7M   swin3d_b     87.8M
#
# NOTE: in (b) the parameter count does not grow with the depth number: in 3D the BasicBlock conv is 3x3x3 (27 weights),
# while Bottleneck mostly uses 1x1 convs (1 weight per kernel), so resnet34 has more parameters than resnet50.
# To go "bigger", choose by parameter count / depth; do not assume 50 is heavier than 34.
# If GPU memory is short, lower --batch-size first, then increase STEM_STRIDE_Z (stronger depth downsampling).
#
# Why (b) is built in-house:
# torchvision's 3D ResNets **only provide r3d_18**, not 34/50/101 -- that is their current state,
# not a missing option here. torchvision's 2D ResNet architecture is moved to 3D as is
# (BasicBlock / Bottleneck correspond exactly, same depth and naming), then each same-named kernel is replicated
# along the temporal axis and divided by the temporal kernel length (I3D inflation, keeps the response scale), initialized with ImageNet weights.
# Benefit: no extra dependency (neither monai nor pytorchvideo is needed), and it runs offline.

_RESNET3D_DEPTHS = (10, 18, 34, 50, 101, 152)
_INFLATABLE_2D = (18, 34, 50, 101, 152)   # depths that have matching 2D ImageNet weights in torchvision
                                          # resnet10 is a MedicalNet-style architecture with no 2D counterpart
_TV_VIDEO_NAMES = ("r3d_18", "mc3_18", "r2plus1d_18")
_FUSION_MODES = ("early", "stem_concat")
_SWIN3D_WEIGHTS = {"swin3d_t": "Swin3D_T_Weights",
                   "swin3d_s": "Swin3D_S_Weights",
                   "swin3d_b": "Swin3D_B_Weights"}


def _build_resnet3d(depth, in_channels=3, stem_stride_z=1, zero_init_residual=True):
    """
    Build a 3D ResNet. Interface aligned with torchvision's VideoResNet:
        .stem    = Sequential(Conv3d, BatchNorm3d, ReLU)   <- downstream code changes stem[0] to 4 channels
        .layer1 .. .layer4
        .avgpool / .fc
    """
    import torch
    import torch.nn as nn

    class BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv3d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(planes)
            self.conv2 = nn.Conv3d(planes, planes, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv3d(inplanes, planes, 1, bias=False)
            self.bn1 = nn.BatchNorm3d(planes)
            self.conv2 = nn.Conv3d(planes, planes, 3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(planes)
            self.conv3 = nn.Conv3d(planes, planes * 4, 1, bias=False)
            self.bn3 = nn.BatchNorm3d(planes * 4)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)

    cfg = {10: (BasicBlock, [1, 1, 1, 1]),
           18: (BasicBlock, [2, 2, 2, 2]),
           34: (BasicBlock, [3, 4, 6, 3]),
           50: (Bottleneck, [3, 4, 6, 3]),
           101: (Bottleneck, [3, 4, 23, 3]),
           152: (Bottleneck, [3, 8, 36, 3])}
    depth = int(depth)
    if depth not in cfg:
        raise ValueError(f"不支持的 ResNet3D 深度 {depth}, 可选 {sorted(cfg)}")
    block, layers = cfg[depth]

    class ResNet3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = 64
            self.stem = nn.Sequential(
                nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7),
                          stride=(stem_stride_z, 2, 2), padding=(1, 3, 3), bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
            )
            # no downsampling along time (stride=(1,2,2)), same as the torchvision video ResNet
            self.maxpool = nn.MaxPool3d(kernel_size=3, stride=(1, 2, 2), padding=1)
            self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool3d(1)
            self.fc = nn.Linear(512 * block.expansion, 1000)

            for m in self.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, nn.BatchNorm3d):
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0.0)
            if zero_init_residual:
                for m in self.modules():
                    if isinstance(m, Bottleneck):
                        nn.init.constant_(m.bn3.weight, 0.0)
                    elif isinstance(m, BasicBlock):
                        nn.init.constant_(m.bn2.weight, 0.0)

        def _make_layer(self, blk, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * blk.expansion:
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * blk.expansion, 1,
                              stride=stride, bias=False),
                    nn.BatchNorm3d(planes * blk.expansion),
                )
            layers = [blk(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * blk.expansion
            layers += [blk(self.inplanes, planes) for _ in range(1, blocks)]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.stem(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            return self.fc(torch.flatten(x, 1))

    return ResNet3D()


def _inflate_from_2d(net3d, depth):
    """
    Inflate torchvision's 2D ResNet (ImageNet-1k) weights into 3D.

    Rule (I3D / Carreira & Zisserman 2017):
      * kernel (Cout,Cin,kh,kw) -> (Cout,Cin,kt,kh,kw): replicate kt times along the temporal axis, then divide by kt,
        so the response magnitude matches the 2D case for a constant temporal input;
      * BN affine weight/bias are copied directly, running_mean/var are reset to (0,1):
        ImageNet channel statistics differ too much from z-scored MRI, so copying them would hurt.
    Returns the number of successfully inflated conv layers.
    """
    import torch
    import torchvision.models as tvm

    net2d = getattr(tvm, f"resnet{depth}")(weights="IMAGENET1K_V1")

    sd3 = net3d.state_dict()
    sd2 = net2d.state_dict()
    # 2D conv1 / bn1 live inside the stem in 3D, so they are renamed
    for k in list(sd2.keys()):
        if k.startswith("conv1."):
            sd2["stem.0." + k[len("conv1."):]] = sd2.pop(k)
        elif k.startswith("bn1."):
            sd2["stem.1." + k[len("bn1."):]] = sd2.pop(k)

    out = dict(sd3)
    n_conv = n_affine = 0
    for k, v in sd3.items():
        if k.startswith("fc.") or k not in sd2:
            continue
        src = sd2[k]
        if v.dim() == 5 and src.dim() == 4:                 # Conv3d <- Conv2d
            kt = v.shape[2]
            w = src.unsqueeze(2).repeat(1, 1, kt, 1, 1) / float(kt)
            if tuple(w.shape) == tuple(v.shape):
                out[k] = w
                n_conv += 1
        elif k.endswith("num_batches_tracked"):
            continue                                        # keep at 0
        elif k.endswith(("running_mean", "running_var")):
            continue                                        # BN statistics are not reused
        elif v.shape == src.shape:                          # BN affine
            out[k] = src
            n_affine += 1
    net3d.load_state_dict(out, strict=True)
    return n_conv


def _to_four_channel_stem(model, in_channels, stem_stride_z):
    """Change the first conv from 3 to 4 channels (early fusion); the 3-channel weights are replicated by their channel mean."""
    import torch
    import torch.nn as nn

    old = model.stem[0]
    new = nn.Conv3d(in_channels, old.out_channels,
                    kernel_size=old.kernel_size,
                    stride=(stem_stride_z,) + tuple(old.stride[1:]),
                    padding=old.padding, bias=False)
    with torch.no_grad():
        if old.weight.shape[1] == 3:
            w = old.weight.mean(dim=1, keepdim=True)
            w = w.repeat(1, in_channels, 1, 1, 1) * (3.0 / in_channels)
            new.weight.copy_(w)
        else:
            new.weight.copy_(old.weight)
    model.stem[0] = new
    return model


def _to_modality_stem(model, in_channels, stem_stride_z):
    """
    Replace the ResNet-family stem with "per-modality -> channel concatenation -> fusion conv".

    Original stem (early fusion): Conv3d(in_channels -> C)
        the 4 modalities are **linearly weighted and summed in the very first convolution**, and no later layer can tell them apart;
        contrast information (e.g. T1GD enhancement relative to T1) can only be recovered by later non-linearities from the mixed signal.
    New stem (stem_concat):
        a shared first Conv3d(1 -> C) is applied to each modality separately
          -> the rest of the original stem (BN / ReLU, plus the temporal conv of r2plus1d) is also applied per modality
          -> concatenated on the channel axis into in_channels*C
          -> fused by Conv3d(in_channels*C -> C, 1x1x1)
          -> BN(C) + ReLU
    Each modality is independently convolved and non-linearly activated before concatenation, and fusion happens only afterwards --
    this is the essential difference from early fusion. BN statistics are shared by the 4 modalities (preprocessing already z-scores
    each modality, so their scales are aligned, and sharing also acts as regularization).
    Parameter count (r3d_18): early 64x4x(3*7*7)=37.6K; this design 9.4K + 16.4K = 25.9K, actually fewer.
    """
    import torch
    import torch.nn as nn

    stem = model.stem
    first = stem[0]                        # Conv3d(3, C, k, s, p) -- the layer that consumes the input channels
    C = first.out_channels

    # --- shared single-channel first conv, weights = mean over the original 3 input channels ---
    proj = nn.Conv3d(1, C, kernel_size=first.kernel_size,
                     stride=(stem_stride_z,) + tuple(first.stride[1:]),
                     padding=first.padding, bias=False)
    with torch.no_grad():
        proj.weight.copy_(first.weight.mean(dim=1, keepdim=True))

    # --- the rest of the stem is reused as is (BN/ReLU, plus the temporal conv of r2plus1d), shared across modalities ---
    rest = nn.Sequential(*list(stem)[1:])

    # the **output** channel count of the fusion = the output channels of the stem, which is not necessarily out_channels of the first conv:
    # the stem of r2plus1d_18 is a 45-channel spatial conv -> 64-channel temporal conv, so the latter must be used.
    c_out = C
    for mod in reversed(list(rest.modules())):
        if isinstance(mod, nn.Conv3d):
            c_out = mod.out_channels
            break

    # --- fusion conv: initialized to "average over modalities", same initial magnitude as early fusion ---
    fuse = nn.Conv3d(c_out * in_channels, c_out, kernel_size=1, bias=False)
    with torch.no_grad():
        eye = torch.eye(c_out, dtype=fuse.weight.dtype)
        for m in range(in_channels):
            fuse.weight[:, m * c_out:(m + 1) * c_out, 0, 0, 0] = eye / in_channels
    fuse_bn = nn.BatchNorm3d(c_out)

    class ModalityStem(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = proj
            self.rest = rest
            self.fuse = fuse
            self.fuse_bn = fuse_bn
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            b, m = x.shape[0], x.shape[1]
            y = self.proj(x.reshape(b * m, 1, *x.shape[2:]))   # (b*m, C, ...) each modality independently
            y = self.rest(y)
            y = y.reshape(b, m * y.shape[1], *y.shape[2:])     # (b, m*C, ...) concatenated on the channel axis
            y = self.fuse(y)
            return self.act(self.fuse_bn(y))

    model.stem = ModalityStem()
    # NOTE: model.maxpool is **not** touched here.
    # VideoResNet (r3d_18/mc3_18/r2plus1d_18) has no maxpool at all; downsampling comes entirely from the stem and layer strides;
    # the maxpool of the built-in ResNet3D is called after the stem inside backbone.forward, so it simply stays where it is.
    return model


def _to_four_channel_patch_embed(model, in_channels):
    """Early fusion for Swin3D: patch_embed.proj takes in_channels channels directly."""
    import torch
    import torch.nn as nn

    old = model.patch_embed.proj
    new = nn.Conv3d(in_channels, old.out_channels,
                    kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=old.bias is not None)
    with torch.no_grad():
        w = old.weight.mean(dim=1, keepdim=True)
        w = w.repeat(1, in_channels, 1, 1, 1) * (3.0 / in_channels)
        new.weight.copy_(w)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    model.patch_embed.proj = new
    return model


def _to_modality_patch_embed(model, in_channels):
    """
    stem_concat for Swin3D: the patch_embed projection becomes single-channel and shared,
    each modality is projected separately -> concatenated into in_channels*embed_dim -> compressed back to embed_dim by a 1x1x1 conv
    -> the original LayerNorm -> Swin stages.
    The grid after patch_embed is unchanged (stride untouched), so the positional encoding still works.
    """
    import torch
    import torch.nn as nn

    pe = model.patch_embed
    old = pe.proj
    embed = old.out_channels

    proj = nn.Conv3d(1, embed, kernel_size=old.kernel_size, stride=old.stride,
                     padding=old.padding, bias=old.bias is not None)
    with torch.no_grad():
        proj.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        if old.bias is not None:
            proj.bias.copy_(old.bias)

    fuse = nn.Conv3d(embed * in_channels, embed, kernel_size=1, bias=False)
    with torch.no_grad():
        w = torch.zeros(embed, embed * in_channels, 1, 1, 1, dtype=fuse.weight.dtype)
        for m in range(in_channels):
            w[:, m * embed:(m + 1) * embed, 0, 0, 0] = torch.eye(embed, dtype=w.dtype) / in_channels
        fuse.weight.copy_(w)

    norm = pe.norm

    class ModalityPatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = proj
            self.fuse = fuse
            self.norm = norm

        def forward(self, x):
            b, m = x.shape[0], x.shape[1]
            y = self.proj(x.reshape(b * m, 1, *x.shape[2:]))
            y = y.reshape(b, m * y.shape[1], *y.shape[2:])
            y = self.fuse(y)
            y = y.permute(0, 2, 3, 4, 1)                   # B C D H W -> B D H W C
            return self.norm(y)

    model.patch_embed = ModalityPatchEmbed()
    return model


def _apply_stem_fusion(model, fusion, in_channels, stem_stride_z):
    """ResNet family: adapt the stem to the fusion mode."""
    if fusion == "stem_concat":
        return _to_modality_stem(model, in_channels, stem_stride_z)
    return _to_four_channel_stem(model, in_channels, stem_stride_z)


def _apply_swin_fusion(model, fusion, in_channels):
    """Swin3D: adapt patch_embed to the fusion mode."""
    if fusion == "stem_concat":
        return _to_modality_patch_embed(model, in_channels)
    return _to_four_channel_patch_embed(model, in_channels)


def _make_hazard_net(backbone_module, feat_dim, feature_dim, dropout):
    """
    Wrap a prediction head: backbone output (B, feat_dim) -> Dropout -> FC(feature_dim) -> ReLU
                  -> Dropout -> FC(1) = log relative hazard
    The backbone's classifier (fc / head) is already replaced by Identity, so backbone(x) returns the pooled features directly.
    """
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone_module
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feat_dim, feature_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(feature_dim, 1),        # log relative hazard
            )

        def extract_features(self, x):
            return torch.flatten(self.backbone(x), 1)

        def forward(self, x):
            return self.head(self.extract_features(x)).squeeze(1)

    return Net()


class CoxHazardNet(object):
    """Factory: returns a torch.nn.Module. Wrapped in a plain class so the pretrained-weight fallback is handled in one place."""

    @staticmethod
    def build(backbone=BACKBONE, in_channels=IN_CHANNELS, pretrained=PRETRAINED,
              feature_dim=FEATURE_DIM, dropout=DROPOUT, stem_stride_z=STEM_STRIDE_Z,
              pretrain_source=PRETRAIN_SOURCE, fusion=FUSION):
        import torch
        import torch.nn as nn
        from torchvision.models import video as tv_video

        name = str(backbone).lower().strip()
        src = "none" if not pretrained else str(pretrain_source).lower().strip()
        fus = str(fusion).lower().strip()
        if fus not in _FUSION_MODES:
            raise ValueError(f"未知融合方式 FUSION='{fusion}', 可选 {list(_FUSION_MODES)}")

        # ---------------- (b) built-in 3D ResNet family ----------------
        if name.startswith("resnet") and name[len("resnet"):].isdigit():
            depth = int(name[len("resnet"):])
            model = _build_resnet3d(depth, in_channels=3,    # build with 3 channels first, switch to 4 channels later
                                    stem_stride_z=stem_stride_z)
            if src in ("auto", "imagenet2d") and depth not in _INFLATABLE_2D:
                log(f"[骨干] {name}: torchvision 无 2D resnet{depth} 可对应, 随机初始化")
            elif src in ("auto", "imagenet2d"):
                try:
                    n_cv = _inflate_from_2d(model, depth)
                    log(f"[骨干] {name}: 无 Kinetics-400 权重 -> 用 2D ImageNet "
                        f"(resnet{depth}) 膨胀初始化 {n_cv} 个卷积层")
                except Exception as ex:
                    log(f"[骨干] {name}: 2D ImageNet 膨胀失败 "
                        f"({type(ex).__name__}: {ex}), 回退随机初始化")
            elif src == "kinetics":
                log(f"[骨干] {name}: 该结构无 Kinetics-400 权重, 随机初始化")
            else:
                log(f"[骨干] {name}: 随机初始化")
            model = _apply_stem_fusion(model, fus, in_channels, stem_stride_z)
            feat_dim = model.fc.in_features
            model.fc = nn.Identity()
            log(f"[骨干] {name}: 融合={fus}, stem 深度步长={stem_stride_z}, 特征维={feat_dim}")
            return _make_hazard_net(model, feat_dim, feature_dim, dropout)

        # ---------------- (c) torchvision Swin3D ----------------
        if name in _SWIN3D_WEIGHTS:
            # Swin3D: patch_embed (4x4x4 downsampling) + 3 downsampling stages, so the input edge must be divisible by 32
            if ROI_SIZE % 32 != 0:
                raise ValueError(
                    f"Swin3D 要求 ROI 边长能被 32 整除, 当前 ROI_SIZE={ROI_SIZE}; "
                    f"请改成 64/96/128 之一, 或换用 resnet* 骨干")
            ctor = getattr(tv_video, name)
            model = None
            if src in ("auto", "kinetics"):
                try:
                    w_enum = getattr(tv_video, _SWIN3D_WEIGHTS[name])
                    model = ctor(weights=w_enum.KINETICS400_V1)
                    log(f"[骨干] {name}: 已载入 Kinetics-400 预训练权重")
                except Exception as ex:
                    model = None
                    log(f"[骨干] {name}: 预训练权重不可用 "
                        f"({type(ex).__name__}: {ex}), 回退随机初始化")
            if model is None:
                model = ctor(weights=None)
                if src in ("auto", "kinetics"):
                    pass                      # the fallback reason was already logged above
                else:
                    log(f"[骨干] {name}: 随机初始化")

            # the first layer of Swin is patch_embed.proj, not a stem
            model = _apply_swin_fusion(model, fus, in_channels)
            feat_dim = model.head.in_features
            model.head = nn.Identity()
            log(f"[骨干] {name}: 融合={fus}, patch_embed 步长={tuple(model.patch_embed.proj.stride)} "
                f"(STEM_STRIDE_Z 对该结构无效), 特征维={feat_dim}")
            return _make_hazard_net(model, feat_dim, feature_dim, dropout)

        # ---------------- (a) torchvision video ResNet ----------------
        if name not in _TV_VIDEO_NAMES:
            raise ValueError(
                f"未知骨干 '{backbone}'。可选: {list(_TV_VIDEO_NAMES)} / "
                f"{['resnet%d' % d for d in _RESNET3D_DEPTHS]} / {list(_SWIN3D_WEIGHTS)}")

        ctor = getattr(tv_video, name)
        model = None
        if src in ("auto", "kinetics"):
            try:
                # the weight enum names are upper case: r3d_18 -> R3D_18_Weights
                w_enum = getattr(tv_video, f"{name.upper()}_Weights")
                model = ctor(weights=w_enum.KINETICS400_V1)
                log(f"[骨干] {name}: 已载入 Kinetics-400 预训练权重")
            except Exception as ex:
                model = None
                log(f"[骨干] {name}: 预训练权重不可用 "
                    f"({type(ex).__name__}: {ex}), 回退随机初始化")
        if model is None:
            model = ctor(weights=None)
            if src == "imagenet2d":
                log(f"[骨干] {name}: 该结构不支持 2D ImageNet 膨胀, 随机初始化")

        model = _apply_stem_fusion(model, fus, in_channels, stem_stride_z)
        feat_dim = model.fc.in_features      # all three are 512
        model.fc = nn.Identity()
        log(f"[骨干] {name}: 融合={fus}, 特征维={feat_dim}")
        return _make_hazard_net(model, feat_dim, feature_dim, dropout)


# ---------------------------------------------------------------------------
# 7. CoxPH loss (negative partial log-likelihood, Breslow handling of tied times)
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
# 8. Metrics: Harrell's C-Index / td-AUC (IPCW) / log-rank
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


# ---- 8.1 Survival-class assignment (2 classes Long/Short, or 3 classes) ----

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
# 9. Training / validation / testing
# ---------------------------------------------------------------------------

def _move(batch, device):
    return (batch["vol"].to(device, non_blocking=True),
            batch["time"].to(device, non_blocking=True),
            batch["event"].to(device, non_blocking=True))


def run_epoch(model, loader, optimizer, scheduler, scaler, device, train: bool,
              use_amp: bool, amp_dtype, grad_clip: float, freeze_backbone: bool):
    import torch
    model.train(train)
    if train and freeze_backbone:
        model.backbone.eval()       # keep BN in inference mode when the backbone is frozen

    tot_loss, n = 0.0, 0
    times, events, risks = [], [], []

    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            x, t, e = _move(batch, device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=use_amp):
                log_h = model(x)
                loss = cox_ph_loss(log_h.float(), t, e)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], grad_clip)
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


def train_one_model(records, tr_idx, va_idx, te_idx, cache_dir: Path, args,
                    device, out_dir: Path, with_seg=False):
    import torch

    amp_dtype = torch.float16
    use_amp = bool(args.amp) and device.type == "cuda"
    if use_amp:
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            log("AMP: bfloat16 (无需 GradScaler)")
        else:
            log("AMP: float16 + GradScaler")
    else:
        log("AMP: 关闭 (全 float32)")

    pretrain_source = str(getattr(args, "pretrain", PRETRAIN_SOURCE)).lower()
    fusion_mode = str(getattr(args, "fusion", FUSION)).lower()
    model = CoxHazardNet.build(
        backbone=args.backbone, in_channels=IN_CHANNELS,
        pretrained=PRETRAINED and pretrain_source != "none",
        feature_dim=FEATURE_DIM, dropout=DROPOUT, stem_stride_z=STEM_STRIDE_Z,
        pretrain_source=pretrain_source, fusion=fusion_mode,
    ).to(device)

    n_all = sum(p.numel() for p in model.parameters())
    n_bb = sum(p.numel() for p in model.backbone.parameters())
    log(f"参数量: 总 {n_all/1e6:.2f}M (骨干 {n_bb/1e6:.2f}M, 头 {(n_all-n_bb)/1e6:.3f}M)")

    if FREEZE_BACKBONE:
        for p in model.backbone.parameters():
            p.requires_grad = False
        log("FREEZE_BACKBONE=True -> 仅训练 Cox 头 (冻结特征提取器)")

    # ---- parameter groups: backbone / head get different lr and weight decay ----
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    groups = []
    if bb_params:
        groups.append(dict(params=bb_params, lr=args.lr_backbone, weight_decay=0.0))
    if hd_params:
        groups.append(dict(params=hd_params, lr=args.lr_head, weight_decay=WEIGHT_DECAY))
    optimizer = torch.optim.AdamW(groups)

    # ---- warmup + cosine ----
    def lr_lambda(epoch):
        if WARMUP_EPOCHS > 0 and epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        p = (epoch - WARMUP_EPOCHS) / max(1, args.epochs - WARMUP_EPOCHS)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(p, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = None
    if use_amp and amp_dtype == torch.float16:
        try:
            scaler = torch.amp.GradScaler("cuda")          # torch >= 2.4
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler()           # compatibility with older torch

    ds_tr = SurvivalDataset(records, tr_idx, cache_dir, train=True, roi_type=TRAIN_ROI_TYPE,
                             with_seg=with_seg)
    ds_va = SurvivalDataset(records, va_idx, cache_dir, train=False, roi_type=VAL_ROI_TYPE,
                            with_seg=with_seg)
    ds_te = SurvivalDataset(records, te_idx, cache_dir, train=False, roi_type=VAL_ROI_TYPE,
                            with_seg=with_seg)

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
        tr_loss, _, _, _ = run_epoch(model, ld_tr, optimizer, scheduler, scaler, device,
                                     True, use_amp, amp_dtype, GRAD_CLIP, FREEZE_BACKBONE)
        va_loss, vt, ve, vr = run_epoch(model, ld_va, None, None, None, device,
                                        False, use_amp, amp_dtype, 0.0, FREEZE_BACKBONE)
        va_met = evaluate_block(vt, ve, vr)
        val_c = va_met["c_index"]
        val_td = _nanmean(list(va_met["td_auc"].values()))
        lr_bb = optimizer.param_groups[0]["lr"]   # backbone group; equals the head group when the backbone is frozen

        history.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss,
                            val_c=val_c, val_td_auc=float(val_td), lr_backbone=lr_bb))

        flag = ""
        if not math.isnan(val_c) and val_c > best_c:
            best_c, best_ep, bad = val_c, ep, 0
            torch.save(dict(model=model.state_dict(), epoch=ep, val_c=val_c,
                            backbone=args.backbone, args=vars(args)), ckpt)
            flag = "  *"
        else:
            bad += 1

        if ep % LOG_EVERY == 0 or ep == 1 or flag:
            log(f"{ep:>5d} {lr_bb:>9.2e} {tr_loss:>11.4f} {va_loss:>9.4f} "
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
    feats = {}
    for name, ld, ds in (("val", ld_va, ds_va), ("test", ld_te, ds_te)):
        _, t_, e_, r_ = run_epoch(model, ld, None, None, None, device,
                                  False, use_amp, amp_dtype, 0.0, FREEZE_BACKBONE)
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

        # optional: export the 512-d backbone features (row order matches predictions.csv) for a Cox meta-learner / feature analysis
        if SAVE_FEATURES:
            vecs = []
            with torch.inference_mode():
                for batch in ld:
                    x = batch["vol"].to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        f = model.extract_features(x)
                    vecs.append(f.float().cpu().numpy())
            feats[name] = np.concatenate(vecs)

    return model, results, preds, history, feats


# ---------------------------------------------------------------------------
# 10. Reports (tables / JSON / KM curves)
# ---------------------------------------------------------------------------

def print_report(results):
    times = list(AUC_TIMES)
    log("")
    log("=" * 96)
    log("评估结果 (CoxPH, 仅 3D MRI, 无 clinical variable)")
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


def save_outputs(out_dir: Path, records, tr, va, te, results, preds, history, args, feats=None,
                 classes=None):
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) split
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(dict(seed=SEED, ratio=list(SPLIT_RATIO),
                                 train=[records[i]["cid"] for i in tr],
                                 val=[records[i]["cid"] for i in va],
                                 test=[records[i]["cid"] for i in te])), f, indent=2)

    # 2) config & metrics
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(dict(seed=SEED, modalities=list(MODALITIES), roi_size=ROI_SIZE,
                    pixdim=PIXDIM, orientation=ORIENTATION, norm_method=NORM_METHOD,
                    train_roi_type=TRAIN_ROI_TYPE, val_roi_type=VAL_ROI_TYPE,
                    shift_intensity=SHIFT_INTENSITY, scale_intensity=SCALE_INTENSITY,
                    cache_dtype=CACHE_DTYPE, split_ratio=SPLIT_RATIO, epochs_run=len(history),
                    n_classes=N_CLASSES, class_source=CLASS_SOURCE,
                    survival_cutoffs=list(SURVIVAL_CUTOFFS),
                    survival_cutoff_mode=SURVIVAL_CUTOFF_MODE))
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

    # 5) features (optional)
    if feats:
        for k, v in feats.items():
            np.save(out_dir / f"features_{k}.npy", v)
        log(f"特征已导出: {out_dir}/features_*.npy")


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
# 11. Main entry
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="UPENN-GBM 3D MRI CoxPH survival baseline")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--backbone", type=str, default=BACKBONE,
                   choices=["r3d_18", "mc3_18", "r2plus1d_18",
                            "resnet10", "resnet18", "resnet34", "resnet50",
                            "resnet101", "resnet152",
                            "swin3d_t", "swin3d_s", "swin3d_b"],
                   help="3D 骨干; resnet* 为内置(2D ImageNet 膨胀初始化), "
                        "r3d_18/mc3_18/r2plus1d_18/swin3d_* 为 torchvision Kinetics-400")
    p.add_argument("--fusion", type=str, default=FUSION,
                   choices=list(_FUSION_MODES),
                   help="多模态融合: early=首层4通道加权求和(原实现); "
                        "stem_concat=逐模态过共享 stem 后通道拼接, 再 1x1 卷积融合")
    p.add_argument("--pretrain", type=str, default=PRETRAIN_SOURCE,
                   choices=["auto", "kinetics", "imagenet2d", "none"],
                   help="预训练权重来源; auto = 按骨干自动选 (Kinetics 优先, "
                        "resnet* 用 2D ImageNet 膨胀); none = 随机初始化")
    p.add_argument("--lr-backbone", type=float, default=LR_BACKBONE)
    p.add_argument("--lr-head", type=float, default=LR_HEAD)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    p.add_argument("--no-cache", action="store_true", help="重建预处理缓存")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--limit", type=int, default=None, help="仅用 N 例 (冒烟测试)")
    p.add_argument("--n-classes", type=int, default=N_CLASSES, choices=[2, 3],
                   help="生存类别数: 2 = Long/Short, 3 = Long/Intermediate/Short")
    p.add_argument("--class-source", type=str, default=CLASS_SOURCE, choices=["risk", "os"],
                   help="risk = 按预测风险分位分组 (KM); os = 按真实 OS 天数分组 (AUC)")
    p.add_argument("--survival-cutoffs", type=str, default=None,
                   help="仅 --class-source os 生效, 逗号分隔的天数阈值, 如 182,730"
                        " (默认取配置区 SURVIVAL_CUTOFFS)")
    p.add_argument("--dry-run", action="store_true", help="只建索引/缓存/切分")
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
    # one cache sub-directory per preprocessing config, so an old cache is never reused after changing the normalization / seg settings
    cache_dir = Path(args.cache_dir) / f"monai_{NORM_METHOD}_{CACHE_DTYPE}{'_seg' if SEG_SUFFIX else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("=" * 78)
    log("UPENN-GBM 3D MRI survival baseline (CoxPH, imaging-only) —— refined (官方影像处理)")
    log("=" * 78)
    log(f"torch {torch.__version__} | device {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f"数据根目录: {DATA_ROOT}")
    log(f"输出目录  : {out_dir}")
    log(f"缓存目录  : {cache_dir}")
    log(f"生存类别  : {N_CLASSES} 类 ({' / '.join(class_names(N_CLASSES))}), "
        f"划分依据 = {'预测风险' if CLASS_SOURCE == 'risk' else '真实 OS 天数'}")

    set_seed(SEED)
    log(f"随机种子  : {SEED} (python / numpy / torch / cudnn 全部固定)")

    # ---- 1) index ----
    log("-" * 78)
    log("[1/5] 构建病患索引")
    records = build_records(limit=args.limit)
    if len(records) < 10:
        log("[FATAL] 有效病例过少, 终止")
        sys.exit(1)

    # ---- 2) split ----
    log("-" * 78)
    log("[2/5] 生成 train/val/test 切分 (索引级, 不移动数据)")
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

    # ---- 3) cache ----
    log("-" * 78)
    log("[3/5] 影像预处理 & 缓存 (官方 transforms.py 的 A 段)")
    log(f"    单模态消融 (单模型): 只读取 {MODALITIES[0]}, 输入通道数 = {IN_CHANNELS}, 不依赖其他模态")
    log(f"    归一化={NORM_METHOD} | 方向={ORIENTATION} | 间距={list(PIXDIM)} mm | ROI={list(PATCH_SHAPE)}")
    log(f"    训练 ROI={TRAIN_ROI_TYPE} | 验证/测试 ROI={VAL_ROI_TYPE} | "
        f"强度增强: shift p={SHIFT_INTENSITY}, scale p={SCALE_INTENSITY}")
    with_seg = resolve_seg(records)
    log(f"    肿瘤分割: {'使用 ' + SEG_SUFFIX if with_seg else '不使用'}")
    build_cache(records, cache_dir, rebuild=args.no_cache, with_seg=with_seg)

    if args.dry_run:
        log("-" * 78)
        log("--dry-run: 跳过训练。检查 splits.json 与 cache 后移除该参数即可开跑。")
        return

    # ---- 4) training ----
    log("-" * 78)
    log(f"[4/5] 训练 (backbone={args.backbone}, ROI={ROI_SIZE}^3, "
        f"epochs={args.epochs}, batch={args.batch_size})")
    model, results, preds, history, feats = train_one_model(
        records, tr, va, te, cache_dir, args, device, out_dir, with_seg=with_seg)

    # ---- 5) report ----
    log("-" * 78)
    log("[5/5] 评估与输出")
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

    save_outputs(out_dir, records, tr, va, te, results, preds, history, args, feats, classes)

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
                  "features_val.npy", "best_model.pt"):
        if (out_dir / extra).exists():
            produced.append(extra)
    log("  " + " / ".join(produced))


if __name__ == "__main__":
    main()
