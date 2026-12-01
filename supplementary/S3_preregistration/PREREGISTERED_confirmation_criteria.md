# Clinical confirmation run (seed 7) - criteria fixed before results were seen
Written 2026-11-13 00:50 IST, while results_*_confirm7 was still training.
Rules frozen: v3 (probability-scale disagreement), alpha = 0.10 primary, Mondrian split conformal, same tiers.
Full setting passes if ALL hold:
1. RASG-Net error among accepted patients < its overall error, complete data and 50% missing.
2. RASG-Net conformal coverage at 50% missing >= 0.88 and higher than random forest.
3. RASG-Net AUROC at 50% missing >= random forest (point estimate) and > XGBoost.
4. RASG-Net error among accepted patients on complete data is within the range of the three best baselines or lower.
Screening setting: reported, no pass criteria (original run already showed random forest best).

## Outcome, full setting (checked 2026-11-13 after results_full_confirm7 finished)
1. Error among accepted < overall error: complete 7.6% < 12.8%; 50% missing 12.2% < 16.7%  -> PASS
2. Coverage at 50% missing 0.899 >= 0.88 and > random forest 0.847                      -> PASS (difference p = 0.13)
3. AUROC at 50% missing 0.890 >= random forest 0.856 (p = 0.086) and > XGBoost 0.810       -> PASS (vs RF not significant this run)
4. Error among accepted on complete data 7.6% vs RF 9.0%, XGBoost 8.4%, CatBoost 8.1%     -> PASS (no difference significant)
Not replicated at p < 0.05: RASG vs random forest at 50% missing (AUROC p 0.030 -> 0.086; accepted error p 0.008 -> 0.139).
Replicated: gate down-weights the corrupted source per patient (S5 -21%, S3 -21%, S1 -16%, S4 -15%; S2 +2%).
Gate ablation across both runs: removing the gate changes AUROC by -0.001 to +0.004 (not meaningful).
