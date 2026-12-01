"""95% confidence intervals for the three-tier and conformal metrics (clinical track).

Fold-level results (5 folds x 3 repeats) are not independent, so the interval uses the Nadeau-Bengio corrected
variance, the same correction as the corrected resampled t-test used for AUROC:
    var = (1/J + n_test/n_train) * s^2,  J = 15 folds,  n_test/n_train = 1/4 (5-fold CV)
    CI  = mean +/- t_(J-1, 0.975) * sqrt(var)
Paired differences (RASG-Net minus baseline) use the same correction on the per-fold differences.
usage: PCOS_SETTING=full [PCOS_SEED=7] python ci_tiers.py
"""
import numpy as np, pandas as pd
from scipy import stats
from common import RESULTS

RATIO = 1 / 4
MAIN = "RASG-Net (ensemble)"
BASE = ["Random forest", "XGBoost", "CatBoost", "Logistic regression"]
SCEN = ["complete", "MCAR 30%", "MCAR 50%", "clinic-driven missingness", "no S3+S5 (first visit)",
        "per-patient unreliable source", "noisy S5 (2 SD)"]


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; J = len(x)
    if J < 2: return np.nan, np.nan, np.nan
    se = np.sqrt((1 / J + RATIO) * x.var(ddof=1)); t = stats.t.ppf(.975, J - 1)
    return x.mean(), x.mean() - t * se, x.mean() + t * se


def ptest(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; J = len(d)
    se = np.sqrt((1 / J + RATIO) * d.var(ddof=1))
    return d.mean(), 2 * stats.t.sf(abs(d.mean()) / se, J - 1) if se > 0 else np.nan


TI = pd.read_csv(f"{RESULTS}/table7_three_tier_per_fold.csv"); TI = TI[TI.alpha == 0.10]
CP = pd.read_csv(f"{RESULTS}/table6_conformal_per_fold.csv"); CP = CP[CP.alpha == 0.10]
rows = []
for s in [x for x in SCEN if x in set(TI.scenario)]:
    for m in [MAIN] + BASE:
        t = TI[(TI.Model == m) & (TI.scenario == s)].sort_values("fold")
        c = CP[(CP.Model == m) & (CP.scenario == s)].sort_values("fold")
        if t.empty: continue
        r = dict(scenario=s, Model=m)
        for col, src in [("accept", t), ("error_all", t), ("error_accepted", t), ("errors_deferred", t), ("coverage", c)]:
            if col in src: r[col], r[col + "_lo"], r[col + "_hi"] = ci(src[col])
        if m != MAIN:
            a = TI[(TI.Model == MAIN) & (TI.scenario == s)].sort_values("fold").set_index("fold")
            b = t.set_index("fold")
            r["diff_error_accepted_RASG_minus_this"], r["p_error_accepted"] = ptest(a.error_accepted - b.error_accepted)
            ca = CP[(CP.Model == MAIN) & (CP.scenario == s)].sort_values("fold").set_index("fold")
            r["diff_coverage_RASG_minus_this"], r["p_coverage"] = ptest(ca.coverage - c.set_index("fold").coverage)
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f"{RESULTS}/table7c_tiers_coverage_CI.csv", index=False)
pd.set_option("display.width", 250)
fmt = lambda r, c: f"{r[c]*100:.1f} [{r[c+'_lo']*100:.1f}, {r[c+'_hi']*100:.1f}]"
for _, r in R.iterrows():
    extra = "" if r.Model == MAIN else f"  | dErrAcc {r.diff_error_accepted_RASG_minus_this*100:+.1f} p={r.p_error_accepted:.3f}  dCov {r.diff_coverage_RASG_minus_this*100:+.1f} p={r.p_coverage:.3f}"
    print(f"{r.scenario[:28]:28s} {r.Model[:20]:20s} acc {fmt(r,'accept')}  errAcc {fmt(r,'error_accepted')}  cov {fmt(r,'coverage')}{extra}")
