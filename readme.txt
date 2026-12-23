================================================================================
 SURVIVAL ANALYSIS PIPELINE FOR UPENN-GBM
================================================================================
 This file explains how the scripts in this folder are used together for the
 survival analysis of glioblastoma (GBM) patients on the UPENN-GBM cohort.
================================================================================


1. FILES IN THIS FOLDER
--------------------------------------------------------------------------------

UPENN-baseline-refined-WU-combine-age.py
    Clinical-only Cox baseline using Age only. Trains a single linear Cox layer,
    evaluates C-Index / td-AUC, writes to
    runs/upenn_baseline_refined_wu_combine_age/.

UPENN-baseline-refined-WU-combine-age-gender.py
    Clinical-only Cox baseline. Same outputs under
    runs/upenn_baseline_refined_wu_combine_age_gender/.
    NOTE: this file currently has CLIN_VARS = ("Gender",) (Gender only).
    See section 1.1 below.

dca_survival.py
    Decision curve analysis at a fixed time horizon T, using the predictions.csv
    written by any run folder (imaging or clinical).

risk_pvalue_matrix.py
    4x4 p-value matrices comparing the risk scores of different sequence
    encoders, per backbone.


1.1 Important note on the two baseline scripts
--------------------------------------------------------------------------------

Both baseline files are near-identical copies. The line that actually controls
which clinical variables are used is CLIN_VARS in section 1.2.1 of each file:

    combine-age.py         : CLIN_VARS = ("Age_at_scan_years",)  -> Age only
    combine-age-gender.py  : CLIN_VARS = ("Gender",)             -> Gender only
                              (despite the filename, Age is NOT included)

If you want Age + Gender, edit combine-age-gender.py to:

    CLIN_VARS = ("Age_at_scan_years", "Gender")

The build_clinical_matrix function already supports both encodings
(z-score for age, binary F=0 / M=1 for gender), so no other change is needed.


2. REQUIRED DATA LAYOUT
--------------------------------------------------------------------------------

    <SCRIPT_DIR>/
    ├── data/
    │   └── Upenn-GBM-image/
    │       ├── UPENN-GBM_clinical_info_v2.1_cleaned.csv
    │       └── <patient_ID>/
    │           └── <patient_ID>_FLAIR.nii.gz   (existence checked only, never read)
    └── runs/
        ├── upenn_baseline_refined_wu_combine_age/
        ├── upenn_baseline_refined_wu_combine_age_gender/
        └── <imaging run folders>/predictions.csv


2.1 Clinical CSV columns
--------------------------------------------------------------------------------

The clinical table must contain at least:

    ID
    Survival_from_surgery_days_UPDATED
    Survival_Status
    Survival_Censor
    IDH1
    Age_at_scan_years
    Gender


2.2 Cohort rule (default REQUIRE_IMAGES = True)
--------------------------------------------------------------------------------

A case is kept only if its image folder and FLAIR file exist. Nothing is read
from the image — only the existence is checked — so the cohort and the
train/val/test split are identical to the imaging scripts (same SEED = 2024,
same stratified split). This makes C-Index and td-AUC directly comparable
across clinical and imaging models.

Cohort filtering in build_records:
    - IDH-mutant cases are excluded (EXCLUDE_IDH_MUTANT = True, 2021 WHO GBM).
    - OS <= 0 days are dropped (MIN_SURVIVAL_DAYS = 1.0).
    - Status is parsed from Survival_Status / Survival_Censor; unknown -> dropped.
    - With REQUIRE_IMAGES = True, cases without image folder / FLAIR are dropped.

Set REQUIRE_IMAGES = False in the baseline script to use every clinical row
with a valid OS instead (larger cohort, different split; not comparable to the
imaging scripts).


3. RUNNING THE CLINICAL BASELINES
--------------------------------------------------------------------------------

3.1 Basic usage

    :: Age only
    python UPENN-baseline-refined-WU-combine-age.py

    :: Gender only (edit CLIN_VARS first if you want Age + Gender)
    python UPENN-baseline-refined-WU-combine-age-gender.py


3.2 Useful flags

    :: Build index / splits / clinical matrix only, no training
    python UPENN-baseline-refined-WU-combine-age.py --dry-run

    :: Smoke test
    python UPENN-baseline-refined-WU-combine-age.py --epochs 3 --limit 32

    :: 2 survival classes (Long / Short) by observed OS
    python UPENN-baseline-refined-WU-combine-age.py --n-classes 2 --class-source os

    :: Override epochs / batch size / learning rate
    python UPENN-baseline-refined-WU-combine-age.py --epochs 80 --batch-size 16 --lr 5e-4

    :: Custom OS cut points (days) for --class-source os
    python UPENN-baseline-refined-WU-combine-age.py --n-classes 3 --class-source os --survival-cutoffs 182,730

    :: Write to a different output folder
    python UPENN-baseline-refined-WU-combine-age.py --out-dir runs/my_custom_baseline


3.3 What is trained

A single linear Cox layer on the clinical vector:

    clinical vector (N_CLIN dim)
      -> Linear(N_CLIN -> 1) = log relative hazard
      -> CoxPH negative partial log-likelihood (Breslow ties)

No backbone, no hidden layer, no dropout, no image. The optimization schedule
is identical to the imaging scripts: AdamW (lr 1e-3, weight decay 1e-4),
5 warmup epochs then cosine annealing, gradient clipping 1.0, early stopping
on the validation C-Index, best checkpoint saved as best_model.pt.

Clinical encoding (statistics from the train split only, no leakage):
    - Age_at_scan_years: z-score with train mean/std; missing -> train mean.
    - Gender: binary F=0 / M=1; missing -> train majority class.
    - No case is dropped by missing clinical values.


3.4 Outputs (in OUT_DIR)

    predictions.csv
        split, ID, time_days, event, log_hazard, risk_rank_pct, class
        -> input for dca_survival.py and risk_pvalue_matrix.py

    metrics.json
        C-Index, td-AUC at 180..600 d (every 60 d), loss, training history,
        class summary (per-class n / events / KM median / IQR / mean risk,
        log-rank chi2 and p, ordinal class AUC)

    splits.json
        Train / val / test patient IDs and the seed

    config.json
        All hyperparameters + clinical encoding statistics (train mean/std,
        fill values) + clinical_vars actually used

    class_summary.csv
        Per-class n / events / pct / KM median OS / IQR / mean log-hazard

    best_model.pt
        Best checkpoint selected on validation C-Index

    km_test_<k>class.png          (CLASS_SOURCE = "risk")
    risk_box_test_<k>class.png    (CLASS_SOURCE = "os")


3.5 Evaluation definitions (section 7 of the baseline script)

    C-Index
        Harrell's concordance. Comparable pairs: event_i = 1 and t_i < t_j.
        Ties in predicted risk count 0.5. Same definition as
        sksurv.metrics.concordance_index_censored.

    td-AUC
        Cumulative/dynamic AUC with Uno-style IPCW weighting, w_i = 1/G(t_i),
        at AUC_TIMES = 180, 240, 300, 360, 420, 480, 540, 600 days.

    Log-rank
        Multi-group log-rank test; closed form for 2 groups (df=1) and 3 groups
        (df=2), scipy chi2 for other dfs.

    Survival classes
        CLASS_SOURCE = "risk": split by predicted-risk quantiles (median for 2
            classes, 33.3/66.7 percentiles for 3). Used for KM curves.
        CLASS_SOURCE = "os": split by observed OS days; cut points derived from
            the cohort OS distribution when SURVIVAL_CUTOFF_MODE = "median".
            Used for ordinal class-discrimination AUC. Censored cases whose
            follow-up never crosses the threshold are labelled -1 and excluded.


4. DECISION CURVE ANALYSIS (dca_survival.py)
--------------------------------------------------------------------------------

DCA compares the net benefit of each model's predicted probability of death by
T days against the "treat all" and "treat none" reference strategies, on the
TEST split of each run.


4.1 How it works

    1. On the VALIDATION patients of each run, fit a one-covariate Cox model

           h(t | r) = h0(t) * exp(beta * r),    r = log_hazard

       beta by Newton-Raphson, baseline cumulative hazard H0 by Breslow.

    2. For each TEST patient:

           p = 1 - exp( -H0(T) * exp(beta * r) )

    3. Net benefit at threshold pt (test set):

           NB(pt) = TP/n - FP/n * pt / (1 - pt)

       "positive" = p >= pt, "event" = died by T.
       Test patients censored before T are excluded (warning printed).

    4. Reference curves:
       - treat all : prev - (1 - prev) * pt / (1 - pt)
       - treat none: 0


4.2 Usage (Windows example)

    python dca_survival.py --t 365 --out DCA ^
        --run "FLAIR (Swin-3D-B)=runs\v1FLAIR_swin3d_b" ^
        --run "Age + Gender=runs\v1combine_age_gender" ^
        --run "Age=runs\v1combine_age" ^
        --run "Gender=runs\v1combine_gender"


4.3 Options

    --run "Label=path"     Required, repeat once per model. The label appears in
                           the legend, the net-benefit CSV columns, and the
                           predicted-prob CSV.
    --t                    Time horizon in days. Code default 389; example uses 365.
    --pt-min               Lower threshold (default 0.05).
    --pt-max               Upper threshold (default 0.80).
    --pt-step              Threshold step (default 0.01).
    --out                  Output folder (default "DCA").
    --label-all            Legend label for the "treat all" line.
                           Default: "All patients: death within T days".
    --label-none           Legend label for the "treat none" line.
                           Default: "No patient: death within T days".


4.4 Outputs (in --out)

    DCA_<T>d.png / .pdf
        Decision curves: one curve per model, plus the two reference lines.
        x = threshold probability, y = net benefit.

    DCA_<T>d_net_benefit.csv
        Net benefit at every threshold for every model and both references.
        Index = threshold_probability.

    DCA_<T>d_predicted_prob.csv
        Predicted probability per test patient and model:
        model, ID, time_days, event, log_hazard, p_death

The script also prints:
    - For each model: beta (SE), H0(T), predicted p range, n, deaths by T.
    - A summary of the threshold range where each model beats both reference lines.


4.5 Notes

    - Each run folder must contain predictions.csv with columns
      split, ID, time_days, event, log_hazard, and both "val" and "test" rows.
    - Patients with time <= T and event = 0 are excluded from net benefit; the
      number excluded is printed as a warning.
    - No lifelines dependency: Cox fitting and Breslow baseline are implemented
      inside dca_survival.py.


5. RISK-SCORE P-VALUE MATRICES (risk_pvalue_matrix.py)
--------------------------------------------------------------------------------

For each encoder (backbone), this script loads the test-set risk vector
r = log_hazard from each sequence's run folder, checks that all sequences
share the same test patients in the same order, and compares every pair of
sequences with a paired test (Wilcoxon signed-rank by default, or paired
t-test). The 4x4 matrix of p-values is shown as -log10(p): darker = more
significant. A green * marks p < 0.05.


5.1 Usage (one line, Windows)

    python risk_pvalue_matrix.py --out risk_pvalues ^
        --seq "T1=Runs\Shazmina\T1_single\v1_T1_{enc}" ^
        --seq "T1GD=Runs\Shazmina\T1GD_single\v1T1GD_{enc}" ^
        --seq "T2=Runs\Shazmina\T2_single\v1T2_{enc}" ^
        --seq "FLAIR=Runs\Shazmina\FLAIR_single\v1FLAIR_{enc}"

{enc} is replaced by each encoder key. Default encoders (6):

    resnet18  -> 3D-ResNet-18
    resnet50  -> 3D-ResNet-50
    resnet101 -> 3D-ResNet-101
    swin3d_t  -> Swin-3D-T
    swin3d_s  -> Swin-3D-S
    swin3d_b  -> Swin-3D-B

Override with --enc key=label ..., e.g.:

    --enc "resnet18=3D-ResNet-18" "swin3d_b=Swin-3D-B"


5.2 Options

    --seq "Name=folder pattern with {enc}"
                           Required, repeat once per sequence.
    --enc key=label ...    Encoder key -> display label pairs.
                           Default: the 6 encoders listed above.
    --value log_hazard     Default. Compare raw risk scores r.
    --value p_death        Calibrate each run on its validation rows (same
                           Cox/Breslow procedure as dca_survival.py) and compare
                           probabilities of death by --t days. Use this when you
                           want different networks on a common scale.
    --t                    Horizon in days for --value p_death (default 389).
    --test wilcoxon        Default. Paired Wilcoxon signed-rank.
    --test ttest           Paired t-test.
    --zscore               Standardise each risk vector (mean 0, SD 1) before
                           testing.
    --vmax                 Top of the colour scale in -log10(p).
                           Default: max(3, ceil(max)).
    --out                  Output prefix (default "risk_pvalues").
    --width                Figure width in inches (default 7.0).
    --font                 Base font size (default 10).


5.3 Outputs

    <out>.png   (600 dpi)  one 4x4 image per encoder, 3 columns x 2 rows for the
                           default 6 encoders. Lower triangle = p-values, upper
                           triangle left empty, diagonal = dash, colourbar with
                           the p = 0.05 line marked.
    <out>.pdf              vector version of the same figure.
    <out>.csv              long table:
                           encoder, seq_a, seq_b, n, median_a, median_b,
                           median_diff, p, neglog10p


5.4 Notes

    - Patient alignment is enforced: all sequences for one encoder must have
      identical test IDs in the same sorted order, otherwise the script exits
      with an error.
    - With --value p_death, each run folder must contain both "val" and "test"
      rows in predictions.csv, because beta and H0 are fitted on the validation
      rows.
    - The test-set order is fixed by sorting on ID inside load_vector, so the
      pairwise tests are always paired on the same patients.


6. TYPICAL WORKFLOW
--------------------------------------------------------------------------------

    Step 1
        Train the imaging runs with the imaging scripts (not in this folder) so
        each run folder contains predictions.csv with
        split, ID, time_days, event, log_hazard.

    Step 2
        Train the clinical baselines:

            python UPENN-baseline-refined-WU-combine-age.py
            python UPENN-baseline-refined-WU-combine-age-gender.py

        Because the cohort and the split (SEED = 2024) are identical to the
        imaging scripts, all run folders share the same test patients.

    Step 3
        Run DCA at the clinical horizon (e.g. 365 days) with one --run per model,
        including the clinical baselines:

            python dca_survival.py --t 365 --out DCA ^
                --run "FLAIR (Swin-3D-B)=runs\v1FLAIR_swin3d_b" ^
                --run "Age + Gender=runs\v1combine_age_gender" ^
                --run "Age=runs\v1combine_age" ^
                --run "Gender=runs\v1combine_gender"

    Step 4
        Run the pairwise p-value matrices with one --seq per MRI sequence:

            python risk_pvalue_matrix.py --out risk_pvalues ^
                --seq "T1=Runs\Shazmina\T1_single\v1_T1_{enc}" ^
                --seq "T1GD=Runs\Shazmina\T1GD_single\v1T1GD_{enc}" ^
                --seq "T2=Runs\Shazmina\T2_single\v1T2_{enc}" ^
                --seq "FLAIR=Runs\Shazmina\FLAIR_single\v1FLAIR_{enc}"

    Step 5
        Report:
            - C-Index and td-AUC from each run's metrics.json
            - Decision curves and net benefit from DCA_<T>d_net_benefit.csv
            - Pairwise p-values from risk_pvalues.csv


7. DEPENDENCIES AND ENVIRONMENT
--------------------------------------------------------------------------------

    Python 3.9+ (tested with PyTorch 1.13+ / 2.x)
    numpy
    pandas
    matplotlib
    scipy              (wilcoxon / ttest_rel in risk_pvalue_matrix.py)
    torch              (the two baseline scripts)

lifelines is NOT required:
    - Cox fitting and Breslow baseline are implemented in dca_survival.py and
      risk_pvalue_matrix.py.
    - C-Index, td-AUC (IPCW), log-rank, and KM are implemented in the baseline
      scripts.

Determinism: all scripts are deterministic given SEED = 2024. Python, NumPy,
Torch, and cuDNN are fixed; torch.use_deterministic_algorithms(True,
warn_only=True) is set in the baseline scripts.


8. NOTES AND CAVEATS
--------------------------------------------------------------------------------

    Censoring before T in DCA
        Test patients with time <= T and event = 0 have unknown status at T and
        are excluded from the net-benefit computation. The number excluded is
        printed as a warning for each model.

    p_death in risk_pvalue_matrix.py
        Uses the validation split of the same run to fit beta and H0, exactly as
        dca_survival.py does. This requires each run folder to contain both
        "val" and "test" rows in predictions.csv.

    Patient alignment in risk_pvalue_matrix.py
        All sequences for one encoder must have identical test IDs in the same
        sorted order; otherwise the script exits with an error.

    CLASS_SOURCE = "os"
        When classes are defined by observed OS, the between-group log-rank is a
        tautology and is not reported; the ordinal class-discrimination AUC is
        reported instead.

    SURVIVAL_CUTOFF_MODE = "median"
        Cut points are derived from the cohort OS distribution (median for 2
        classes, 33.3/66.7 percentiles for 3 classes) so val and test share the
        same boundary. Set to "fixed" to use SURVIVAL_CUTOFFS (calendar values,
        e.g. 365 / 730 days).

    Windows paths
        Pass paths with backslashes as shown. The scripts strip surrounding
        quotes, so "Label=path with spaces" works.

    Output folders
        The two baseline scripts write to separate OUT_DIR folders, so their
        results never overwrite each other or the imaging runs.

    --dry-run
        In the baseline scripts, --dry-run builds the index, the splits, and the
        clinical matrix, writes splits.json, and exits without training.


================================================================================
 End of README
================================================================================