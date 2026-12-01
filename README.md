# Reliability-conditional deep learning for PCOS detection

Code and supplementary material for the paper

> **Reliability-Aware Deep Learning for PCOS Detection with Certified Automatic Decisions**

The framework has two tracks and two shared layers:

| Part | What it does | Code |
|---|---|---|
| RASG-Net | Reliability-aware source-gated network for multi-source clinical records | `clinical/rasg.py` |
| UA-PCOSNet | Fine-tuned EfficientNet-B0 ensemble for ovarian ultrasound, clip-aware | `ultrasound/us_finetune.py` |
| Uncertainty layer | Conformal prediction conditioned on missingness or image quality, conformal risk control of missed PCOS, Certified Accept rule (Learn-then-Test), Accept / Refer / Abstain | `clinical/uncertainty.py`, `clinical/ext_rcc_clinical.py`, `ultrasound/ext_rcc_ultrasound.py`, `ultrasound/ext_e1_clip_exact.py` |
| Explainability layer | Group and hierarchical Shapley values, ensemble Grad-CAM, reason codes, per-case deletion test | `clinical/explain.py`, `ultrasound/us_finetune.py`, `*/ext_e3_faithfulness_*.py` |

## 1. Installation

Python 3.10 or later.

```bash
git clone https://github.com/priyadahiya2905-dotcom/pcos-reliability-framework.git
cd pcos-reliability-framework
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The clinical track runs on a CPU. Fine-tuning the ultrasound models needs a GPU (we used a free Kaggle NVIDIA T4); all ultrasound analyses after training run on a CPU.

## 2. Data

The datasets are public but are not redistributed here. See `data/README.md`.

- **Clinical:** Kerala PCOS dataset (541 patients) from Kaggle → `data/clinical/PCOS_data_without_infertility.xlsx`
- **Ultrasound:** PCOSGen (updated train and test releases) from Zenodo → `work/ultrasound/data/updated train dataset/` and `work/ultrasound/data/updated test dataset/`

## 3. Reproducing the clinical results

Run every command from inside `clinical/`. `PCOS_SETTING` is `screening` (S1–S4, the primary analysis) or `full` (all five sources); `PCOS_SEED=7` gives the confirmation run.

```bash
cd clinical
export PCOS_SETTING=screening                 # Windows PowerShell: $env:PCOS_SETTING="screening"
python run_main.py                            # RASG-Net and 8 baselines (standard training), 5x3 CV, all scenarios -> results_<setting>/
python run_deep.py                            # TabNet and FT-Transformer
python aug_baselines.py                       # 5 baselines retrained with RASG-Net's reliability-aware augmentation
python evaluate.py                            # Table 6 (RASG-Net ablation)
python uncertainty.py                         # conformal coverage and three tiers
python reanalysis.py                          # Tables 3, 9, 10 (AUROC, selective prediction, missed cases with CIs), Tables S2, S5, calibration
python reanalysis_penalty_sensitivity.py       # same without the disagreement penalty (PCOS_PEN=0)
python recal_check.py                         # temperature vs logistic recalibration (ECE)
python certified_accept_clinical.py           # Certified Accept rule (proof: Supplementary Note 1) and missingness-conditional calibration for 3 models (Tables 11, 12, S9)
python dca_imperfect.py                       # decision curves with an imperfect confirmatory work-up, referral workload (Table S8)
python ci_tiers.py                            # corrected confidence intervals and p-values
python gate_response.py                       # Table 5
python explain.py                             # Shapley explanations, deletion test (Table 14, Figure 4)
python ext_clinical.py                        # missed-case control, decision curves, reason codes
python ext_rcc_clinical.py                    # missingness-conditional calibration (Table 11)
python ext_e3_faithfulness_clin.py            # per-patient faithfulness (Table 14)
python tier_ablation.py                       # tier-rule ablation (Table S10, clinical rows)
```

Repeat with `PCOS_SETTING=full`, and with `PCOS_SEED=7` for the confirmation run. `PCOS_NOCYCLE=1` (screening setting) retrains without the cycle-regularity features (Table S4). Then, from the repository root, `PCOS_CLIN_DIR=clinical python figures_revision/clinical_revision_figures.py` draws Figures 2, 3 and S2 into `outputs/`.

## 4. Reproducing the ultrasound results

All ultrasound analysis scripts read from a working folder set by `PCOS_US_WORK` (default `work/ultrasound`) with this layout:

```
work/ultrasound/
├── data/                                   PCOSGen images (see data/README.md)
├── results/                                image_index_with_groups.csv and fold files (step 1)
├── finetuned_results/pco_v3/finetuned_pco/            main run, PCO label (step 2)
├── finetuned_results/abnormal_v3/finetuned_abnormal/  main run, abnormal label
├── step2/pco/confirm_pco/                  confirmation run, PCO label (step 3)
├── step2/abnormal/confirm_abnormal/        confirmation run, abnormal label
└── gap2/                                   image-quality measures (created automatically)
```

**Step 1, duplicate audit and clip groups** (CPU):
```bash
cd work/ultrasound
python ../../ultrasound/dedup.py            # -> results/image_index_with_groups.csv (Table 2)
mkdir -p results && cp ../../supplementary/S2_fold_definitions/ultrasound_folds_*.json results/
# rename: ultrasound_folds_pco.json -> folds_pco.json, and likewise for the other three files
cd ../..
```
The clip groups and folds used in the paper are also given in `supplementary/`, so step 1 can be skipped by copying them.

**Step 2, fine-tuning (GPU).** Run `notebooks/PCOS_ultrasound_KAGGLE.ipynb` on Kaggle (GPU T4), or locally:
```bash
python ultrasound/us_finetune.py --data_root <folder with the PCOSGen releases and ultrasound_track/results> --label pco
python ultrasound/us_finetune.py --data_root <same> --label abnormal
```
This trains UA-PCOSNet and the six baselines and produces Table 4 and Figure 5. Copy each output folder to the layout above.

**Step 3, confirmation run and graded degradation (GPU):** `notebooks/PCOS_ultrasound_KAGGLE_step2.ipynb`.

**Step 4, member predictions at ten image-quality levels (GPU):** `notebooks/PCOS_ultrasound_KAGGLE_step3_final.ipynb`, or
```bash
python ultrasound/us_reliability_preds.py --data_root <...> --label pco --models_dir <.../finetuned_pco/models> --out reliability_preds_pco.npz
```

**Step 5, analyses (CPU), from the repository root:**
```bash
python ultrasound/quality_gate.py pco work/ultrasound/finetuned_results/pco_v3/finetuned_pco   # quality measures
python ultrasound/ext_ultrasound.py original pco                       # missed cases, decision curves, reasons
python ultrasound/ext_ultrasound.py confirm pco
python ultrasound/ext_rcc_ultrasound.py reliability_preds_pco.npz pco  # quality-conditional calibration (Table 11)
python ultrasound/ext_e1_clip_exact.py                                  # clip-exact conformal (Table 8)
python ultrasound/ext_e2_gated_ensemble.py reliability_preds_pco.npz pco   # reliability gate (Table 7)
python ultrasound/ext_e3_faithfulness_us.py                             # per-image faithfulness (Table 14)
python ultrasound/ablation_us.py                                        # ablations (Tables S10-S11)
python ultrasound/certified_accept_us.py reliability_preds_pco.npz pco  # Certified Accept for images, leave-one-degradation-out gate (Tables 13, S7)
python ultrasound/rcc_loco.py reliability_preds_pco.npz pco             # leave-one-degradation-out calibration (Table S7)
python ultrasound/release_check.py                                      # per-release AUROC (Table S6)
python figures_revision/figure_s1_degradations.py                       # Figure S1
python figures_revision/figure_s3_abnormal_cards.py                     # Figure S3
```
Repeat the label-specific commands with `abnormal`. Results are written to `outputs/` or next to the inputs.

## 5. Supplementary material

| Folder | Content |
|---|---|
| `supplementary/S1_clip_groups/` | Near-duplicate clip group of every PCOSGen image (MD5 + pHash/dHash, Hamming distance ≤ 6) and the audit summary |
| `supplementary/S2_fold_definitions/` | Exact train / calibration / test indices of every fold: clinical (full, screening, confirmation) and ultrasound (main, confirmation) |
| `supplementary/S3_preregistration/` | Pre-specified analysis plans, written before each analysis, with outcomes appended unchanged (glossary of internal labels in its README) |
| `supplementary/S4_tables_figures/` | Supplementary Tables S1–S11, Figures S1–S3 and Supplementary Note 1 (proof of the Certified Accept rule) |

## 6. Citation

If you use this code, please cite the paper (citation to be added on publication).

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
