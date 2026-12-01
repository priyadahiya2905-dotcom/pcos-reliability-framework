# Gap 2 / Gap 3 extensions - analysis plan and success criteria
Written 2026-11-13 11:45 IST, BEFORE any of these analyses were run. Nothing below may be changed after results are seen;
any deviation is reported as a deviation.

Data: saved predictions and models only (no retraining). Clinical = full setting, repeat-0 RASG-Net ensembles (5 folds, every
patient once), replicated on the seed-7 confirmation run. Ultrasound = fine-tuned UA-PCOSNet, original and confirmation folds.
Primary alpha stays 0.10. Tier rules stay v3.

## 2A Missingness-aware conformal prediction (clinical)
Method: conformal prediction with missing-data augmentation (CP-MDA-Exact, Zaffran et al. 2023): for each test patient, the
calibration patients are masked with that patient's missingness pattern, re-scored by the same network, and the class-conditional
quantile is taken from those masked scores. Compared with standard (complete-data) Mondrian calibration.
Reported: coverage overall and stratified by the number of missing features (0 / 1-10 / 11-20 / >20) in the scenarios
complete, MCAR 30%, MCAR 50%, clinic-driven missingness, no S3+S5.
Success: in every stratum with >= 30 test patients, CP-MDA coverage >= 0.88; and in strata where standard coverage < 0.88,
CP-MDA is closer to 0.90. If standard calibration is already >= 0.88 in every stratum, 2A is reported as "no gain needed".

## 2B Guaranteed limit on missed PCOS (both tracks)
Method: conformal risk control (Angelopoulos et al. 2022) on the calibration set chooses the threshold below which a case is
cleared as negative, so that the expected false-negative rate (PCOS cases cleared as negative / all PCOS cases) <= 5%.
Cases above the threshold that the conformal set and v3 rules would accept as positive stay positive; the rest are referred.
Clip weights are used for ultrasound.
Reported: test FNR, share cleared as negative, share referred, for clean/complete data and under the degradation scenarios.
Success: mean test FNR <= 0.05 on clean/complete data in both tracks, with fold-level values not systematically above 0.05
(upper 95% CI <= 0.08). Degraded scenarios are a stress test with no pass criterion.

## 2D Clinical utility (both tracks)
Method: decision-curve analysis (net benefit) at thresholds 0.10-0.50 for every model; plus net benefit of the three-tier policy
in which referred/abstained cases receive a confirmatory test (assumed correct) at a cost of r = 0.02, 0.05 and 0.10
true-positive units per referred case.
Success: the three-tier policy's net benefit is higher than treat-all and treat-none at every threshold 0.10-0.50 for r = 0.05.
Model comparison (RASG-Net / UA-PCOSNet vs baselines) is reported without a pass criterion.

## 3A Explanation disagreement as an uncertainty signal
Method: attributions computed separately for each ensemble member (clinical: exact source Shapley; ultrasound: Grad-CAM,
needs saved models on GPU). Disagreement = mean across members of the SD of attributions (clinical) or 1 - mean pairwise
Spearman correlation of maps (ultrasound).
Success: disagreement detects misclassified cases with AUROC >= 0.60, and adding it to prediction SD + confidence in a
cross-validated logistic model raises error-detection AUROC by >= 0.02.

## 3B Reason-coded deferral
Method: every Refer/Abstain gets the rule(s) that triggered it (ambiguous prediction set, empty set, high disagreement,
very high disagreement, fewer than 3 sources, out-of-distribution, image-quality gate with the failed measure).
Success: 100% of deferred cases have at least one reason; the error rate within every reason category with >= 20 cases is
higher than the error rate among accepted cases.

## 3C Uncertainty of explanations (clinical; ultrasound if GPU run is done)
Method: per-patient 95% interval of each source's Shapley value across ensemble members (t-interval, 5 members).
Success: the patient's top-ranked source is the same in >= 4 of 5 members for >= 70% of patients on complete data.

---------------------------------------------------------------------------------------------------------------
# OUTCOMES (added 2026-11-13 after the analyses ran; criteria above unchanged)
Original = original folds/models; Confirm = seed-7 confirmation run. Clinical = RASG-Net, full setting.

## 2A  - criterion applies only where standard coverage < 0.88
Original: standard >= 0.88 in every stratum with >= 30 patients (lowest 0.882, first visit) -> "no gain needed" (as pre-specified).
          CP-MDA >= 0.912 in every stratum. (Not a criterion: PCOS-class coverage at first visit 0.853 -> 0.949, set size 1.20 -> 1.53.)
Confirm:  standard < 0.88 in 2 strata: MCAR 30% with 1-10 missing 0.865 -> CP-MDA 0.890 (closer: yes);
          first visit 0.872 -> 0.928 (equally far from 0.90: tie). CP-MDA >= 0.88 in every stratum.
Verdict: PARTLY MET - CP-MDA never under-covers; it fixes one under-covered stratum and over-corrects the other.

## 2B  - mean FNR <= 0.05 and upper 95% CI <= 0.08 on clean/complete data
Clinical original 4.5% [0.3, 8.8]; confirm 4.3% [-1.1, 9.7]          -> mean met, CI not met (only ~35 PCOS patients per calibration set)
Ultrasound PCO original 1.9% [-0.4, 4.2]; confirm 1.8% [-2.0, 5.6]   -> MET
Ultrasound abnormal original 3.1% [-2.8, 9.0]; confirm 2.3% [-0.5, 5.0] -> original CI not met, confirm MET
Stress tests (no criterion): under 50% missing RASG-Net FNR 4.0% / 7.3% vs random forest 33.4% / 34.4%.
Cost: abnormal clears only 11-12% of images as negative (about half referred).
Verdict: MEAN TARGET MET EVERYWHERE; interval criterion met for PCO and abnormal-confirm only.

## 2D  - tier policy (r = 0.05) above treat-all and treat-none at every threshold 0.10-0.50
Clinical: met in every scenario, both runs.  PCO: met in every view, both runs.
Abnormal: NOT met at thresholds 0.10-0.25 (prevalence 72%, treat-all is better there); met at 0.30-0.50; both runs.
Verdict: MET for clinical and PCO; NOT MET for abnormal at low thresholds.

## 3A  - AUROC >= 0.60 alone AND >= +0.02 over confidence + prediction SD
Clinical complete: alone 0.769 / 0.800 (met); increment +0.000 / +0.000 (NOT met). Same under MCAR 50% and noisy S5.
Ultrasound: pending (Kaggle step 3).
Verdict (clinical): NOT MET - explanation disagreement detects errors but adds nothing beyond prediction uncertainty.

## 3B  - every deferred case has a reason; every reason (n >= 20) more error-prone than accepted cases
Clinical: met in every scenario, both runs (e.g. complete: ambiguous 33.5%, high disagreement 43.1% vs accepted 8.0%).
Ultrasound (clean images, all 4 runs): reasons present for 100%; ambiguous set 44-59% and disagreement 29-47% error,
  but out-of-distribution (0-2.6%) and image-quality (3.7-10.0%) deferrals have LOWER error than accepted images (9.9-14.7%).
Verdict: MET for clinical; NOT MET for ultrasound (OOD and quality rules defer mostly correct clean images).

## 3C  - top source identical in >= 4 of 5 members for >= 70% of patients (complete data)
Clinical: 77.4% (original), 77.8% (confirm) -> MET. Mean 3.8-4.0 of 5 sources have a 95% interval excluding zero.
Ultrasound: pending (Kaggle step 3).

---------------------------------------------------------------------------------------------------------------
# ADDENDUM - Reliability-conditional conformal prediction (RCC) and ultrasound 3C
Written 2026-11-13 12:15 IST, BEFORE the Kaggle step-3 run and before the clinical RCC analysis below was run.

## RCC, clinical (missingness = reliability)
Method: conformal calibration conditioned on the test patient's missingness pattern (CP-MDA-Exact, as in 2A), now also
for the missed-PCOS limit: lambda_i is chosen by conformal risk control on the calibration PCOS patients masked with
patient i's pattern (FNR target 0.05). Compared with standard (complete-data) lambda.
Strata = number of missing features (0 / 1-10 / 11-20 / >20); scenarios as in 2A.
Success: mean FNR <= 0.05 in every stratum with >= 30 PCOS patients (pooled over folds), and RCC FNR <= standard FNR in
every stratum where standard FNR > 0.05.

## RCC, ultrasound (image quality = reliability)
Method: the reliability level of each image (clean / mild / moderate / severe) is ESTIMATED from its four quality measures
by a multinomial logistic regression trained on the calibration images of the fold (all 10 views, labelled by the level
of degradation applied). Conformal thresholds (clip-weighted Mondrian, alpha 0.10) and the missed-PCOS threshold
(clip-weighted CRC, target 0.05) are computed separately for each ESTIMATED level, from the calibration images
assigned to that level. A level whose calibration pool has fewer than 20 positive clips -> abstain (no guarantee possible).
Compared with: (a) standard clean calibration without gate, (b) clean calibration with the current quality gate.
Reported per true view (clean + 9 degraded views).
Success (each label):
 1. clip-weighted coverage >= 0.88 at every view where RCC accepts any image;
 2. mean FNR <= 0.05 at every view;
 3. RCC accepts (single-label set) more images than policy (b) at every mild level and at moderate low gain.

## 3C, ultrasound (unchanged from the main plan)
Top region (7 x 7 grid) identical in >= 4 of 5 members for >= 70% of clean test images.

## OUTCOME - RCC clinical (added after the run; criteria above unchanged)
Criterion 1 (RCC FNR <= 0.05 in every stratum with >= 30 PCOS patients): NOT MET in either run.
  Original: above 0.05 in MCAR 30% 11-20 missing (5.9%) and clinic-driven 1-10 missing (9.2%).
  Confirm : above 0.05 in MCAR 30% 1-10 (5.8%), MCAR 50% 11-20 (5.8%) and >20 (8.3%).
Criterion 2 (RCC FNR <= standard wherever standard > 0.05): MET in both runs. Largest gains: first visit 10.7% -> 2.8%
  and 9.6% -> 2.8%; MCAR 50% with >20 missing 7.8% -> 3.9% and 9.7% -> 8.3%; MCAR 30% 11-20 missing 8.5% -> 5.9%.
  Cost at first visit: share cleared as non-PCOS 37-38% -> 12-15%.
Verdict: PARTLY MET - conditioning on missingness always lowers missed PCOS where the standard method exceeds 5%, but does not
  bring every stratum to 5% (strata hold 52-177 PCOS patients; clinic-driven missingness is not random).

## Note before the ultrasound RCC run (no model outputs seen)
Level-estimation check on quality measures only: the pre-registered 4-class logistic regression identifies the true level
for 3-94% of images depending on view (speckle levels and clean images are poorly separated). The estimator is kept as
pre-registered; estimated levels still define valid calibration bins, but bins mix corruption types.

## OUTCOME - ultrasound step 3, ABNORMAL (added after the run; criteria unchanged)
Check: clean calibration logits reproduce the original run (correlation 0.99996; differences only from half precision).
Implementation fix (disclosed): the Kaggle script stored top-region agreement on a 32 x 32 grid by mistake; it was
recomputed offline from the saved member maps on the pre-registered 7 x 7 grid. Both give the same verdict.
3C: top region identical in >= 4 of 5 members for 0.5% of images (criterion >= 70%) -> NOT MET.
    Member maps barely agree: mean pairwise Spearman 0.25, exact peak match between two members 6.7%; even allowing
    the peak to be one cell away, only 18% of images reach 4 of 5.
3A: disagreement alone AUROC 0.758 (met); added to confidence + prediction SD: -0.012 (NOT MET).
RCC: criterion 1 (coverage >= 0.88 wherever accepting) NOT MET - severe blur 0.858 (all other views 0.888-0.937);
     criterion 2 (FNR <= 0.05 at every view) MET - max 4.7% (severe blur);
     criterion 3 (accepts more than the gate at mild levels + moderate low gain) MET - mild blur 58% vs 27%,
     mild speckle 70% vs 0.5%, mild low gain 61% vs 52%, moderate low gain 64% vs 4%.
     Not a criterion: coverage under degradation improves on clean calibration, e.g. severe blur 0.692 -> 0.858,
     severe speckle 0.818 -> 0.891, moderate blur 0.851 -> 0.888.

## OUTCOME - ultrasound step 3, PCO (added after the run; criteria unchanged)
Check: clean calibration logits reproduce the original run (correlation 0.999999).
3C: top region identical in >= 4 of 5 members for 3.4% of images -> NOT MET (pairwise Spearman 0.37, peak match 11.5%).
3A: disagreement alone AUROC 0.640 (met); added to confidence + prediction SD: +0.024 (criterion numerically MET).
    Caveat: the cross-validated reference model (0.737) is far below confidence alone (0.872), so the combined model
    (0.761) is still worse than confidence alone - no practical added value. Same pattern, smaller, for abnormal.
RCC: criterion 1 (coverage >= 0.88 wherever accepting) MET - 0.910-0.947 at every view;
     criterion 2 (FNR <= 0.05 at every view) NOT MET - severe speckle 8.1% (all other views 0.3-2.7%);
     criterion 3 (accepts more than the gate) MET - mild blur 91% vs 60%, mild speckle 96% vs 0.7%,
     mild low gain 96% vs 61%, moderate low gain 96% vs 4%.
     Not a criterion: missed PCO falls sharply versus clean calibration under degradation - severe speckle 45.0% -> 8.1%,
     severe blur 23.2% -> 0.3%, moderate blur 6.0% -> 2.7%, moderate speckle 5.6% -> 2.2%.

## ADDENDUM 3 - written 2026-11-13, BEFORE any of the analyses below were run
All three use only saved predictions / attributions (no retraining, no new GPU run). Alpha 0.10 throughout.

### E1 Clip-exact conformal prediction (ultrasound, RG2)
Method: for each fold and each class c, draw ONE calibration image per clip among clip-class pairs (clips are the
exchangeable units), take the standard split-conformal quantile at level ceil((n_c+1)(1-alpha))/n_c, repeat for
B = 200 independent draws. Each draw is an exactly valid conformal predictor when clips are exchangeable; the reported
coverage is the mean over draws (= expected coverage of the randomised procedure). Test coverage is clip-weighted
(every test clip total weight 1). Same temperature scaling and UA-PCOSNet predictions as the main tables.
Criteria (both labels, main run AND confirmation run):
 C1  mean clip-weighted test coverage >= 0.90 for UA-PCOSNet on clean images;
 C2  error among accepted (singleton) images not more than 2 points worse than the clip-weighted method.
Also reported (not a criterion): 95% bootstrap interval (over test clips) of the existing clip-weighted coverage.

### E2 Reliability-gated ensemble integration (ultrasound, RG1)
Method: per fold, the quality-level estimator of the RCC analysis (unchanged) assigns each image a level; for each
estimated level a logistic regression on [the 5 member logits, member-probability SD] is fitted on the calibration
images of that level (all 10 versions), giving level-specific member weights. Compared with the equal-weight mean.
Evaluated on test images, all 10 versions, AUROC and log-loss.
Criteria (both labels): C1 mean AUROC over the 9 degraded versions improves by >= 0.005; C2 clean AUROC not lower by
more than 0.005. If C1 fails, E2 is reported as not adding value and the RG1 claim stays on calibration-level adaptation.

### E3 Per-case explanation faithfulness and reliability flag (both tracks, RG3)
Per case: faithfulness margin = deletion AUC(random order) - deletion AUC(proposed explanation) (> 0 = the
explanation identifies what the model uses better than chance). Clinical: source-level group Shapley, 5 random orders
averaged, complete data, repeat 0. Ultrasound: ensemble Grad-CAM, the 200/164 explained images already saved
(image identities reconstructed from the deterministic selection in us_finetune.py).
Criteria (each track): C1 share of cases with margin > 0 is >= 0.60; C2 median margin in Accept >= median margin in
Refer/Abstain (justifies attaching the reliability tier as a trust flag to each explanation).

## OUTCOME - ADDENDUM 3 (added after the runs; criteria unchanged)
E1 clip-exact conformal (UA-PCOSNet, clean, alpha 0.10; mean over 200 draws; clip-weighted coverage):
   abnormal main 0.925 (clip-weighted method 0.898), abnormal confirmation 0.919 (0.890),
   PCO main 0.941 (0.917), PCO confirmation 0.948 (0.916)                          -> C1 MET in all four.
   Error among singleton (accepted) sets: abnormal 9.8% / 11.2% (clip-weighted 14.0% / 16.5%),
   PCO 7.9% / 8.3% (10.7% / 10.9%)                                                 -> C2 MET. Cost: fewer singletons
   (abnormal 61% / 63% vs 69% / 74%; PCO 89% / 92% vs 97%).
   Bootstrap 95% interval of the clip-weighted coverage (over 1,175 test clips): abnormal main 0.900 [0.884, 0.917],
   confirmation 0.890 [0.873, 0.906]; PCO 0.914 [0.899, 0.928] / 0.914 [0.899, 0.928].
E2 reliability-gated ensemble: PCO: degraded views +0.019 AUROC (severe speckle 0.529 -> 0.649, severe blur
   0.715 -> 0.761), clean -0.002                                                   -> C1 MET, C2 MET.
   Abnormal: degraded views +0.006 (severe blur 0.561 -> 0.649), clean -0.008      -> C1 MET, C2 NOT MET.
   Log-loss lower at every view in both labels (note: the comparator is the uncalibrated equal-weight mean).
E3 per-case faithfulness (margin = deletion AUC random - proposed explanation):
   share of cases with margin > 0: clinical full 91.3%, screening 92.8%; ultrasound PCO 76.1%, abnormal 77.5%
                                                                                   -> C1 MET in both tracks.
   median margin Accept vs Refer/Abstain: clinical full 0.108 vs 0.111 (NOT MET), screening 0.104 vs 0.094 (MET),
   ultrasound PCO 0.022 vs 0.059 (NOT MET), abnormal 0.102 vs 0.105 (NOT MET).
   Share with margin > 0, Accept vs deferred: clinical 95.9% vs 71.3% (full), 98.8% vs 84.1% (screening);
   ultrasound 74% vs 80% (PCO), 75% vs 82% (abnormal).
   Reading: explanations of deferred cases are as faithful as those of accepted cases in ultrasound (median), so the
   pre-registered trust-flag rationale is not supported; explanations can be shown alongside referrals.
   Ultrasound E3 uses the confirmation run (the only run whose per-image deletion file was saved).
