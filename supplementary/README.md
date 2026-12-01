# Supplementary material

**S1_clip_groups/**
- `pcosgen_clip_groups.csv`: every PCOSGen image (file name, official split, both labels, MD5 hash) with its near-duplicate clip group. Groups were formed by union-find over exact duplicates (MD5) and near-duplicates (pHash and dHash, Hamming distance ≤ 6 on both). 4,668 images form 1,175 groups.
- `dedup_audit_summary.json`: summary of the audit (Table 2 of the paper).

**S2_fold_definitions/**
- `clinical_folds_*.json`: for each of the 15 folds (5-fold cross-validation × 3 repeats), the row indices used for model fitting, calibration and testing. Settings: screening (primary), full, and the seed-7 confirmation runs of both. Row indices refer to the cleaned Kerala dataset in the order produced by `clinical/prep.py`.
- `ultrasound_folds_*.json`: image indices (rows of `pcosgen_clip_groups.csv`) of the training, calibration and test sets of the official split (`proto: official`) and the five clip-aware folds (`proto: group`), for the main and confirmation runs of each label.

**S3_preregistration/**
- `PREREGISTERED_confirmation_criteria.md`: criteria for the clinical confirmation run, written before its results were seen, with the outcome.
- `PREREGISTERED_extensions.md`: criteria for every extension analysis, each written before the analysis was run, with outcomes appended unchanged.
- `README.md`: glossary of the internal labels used in these files.

**S4_tables_figures/**
- `Supplementary_Tables_Figures.docx` and `.pdf`: Table S1 (every pre-specified criterion and its outcome), Table S2 (age and BMI subgroups), Table S3 (TRIPOD+AI checklist), Table S4 (retraining without cycle-regularity features), Table S5 (missingness-only AUROC), Table S6 (per-release AUROC, tier decisions and missed cases), Table S7 (leave-one-degradation-out evaluation), Table S8 (decision curves with an imperfect work-up, referral workload), Table S9 (Certified Accept, confirmation run), Tables S10–S11 (ablations), Figures S1–S3 (degradations, calibration, abnormal-label report cards) and Supplementary Note 1 (proof of validity of the Certified Accept rule).
