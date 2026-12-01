"""Revision analyses for the clinical track (reviewer Majors 1, 2, 4, 5; Minors 13, 14).

For RASG-Net, the original baselines and the baselines retrained with RASG-Net's augmentation (aug_baselines.py):
  AUROC per scenario, Mondrian conformal coverage (alpha 0.10), three-tier decisions (v3 rules), missed PCOS under
  conformal risk control (FNR target 5%) with share cleared / referred, selective error at matched acceptance rates and
  AURC, ECE after temperature scaling and reliability-diagram data, age and BMI subgroups.
All intervals and p-values use the Nadeau-Bengio corrected resampled t (J = 15 folds, ratio 1/4).
usage: PCOS_SETTING=full|screening [PCOS_SEED=7] python reanalysis.py
"""
import pickle, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from common import *
from cp_utils import fit_T, conformal_q, pred_sets, ALPHA

sig = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = dict(R["preds"])
P.update(pickle.load(open(f"{RESULTS}/preds_aug.pkl", "rb"))["preds"])
F, SCN = R["folds"], R["scenarios"]
MAIN = "RASG-Net (ensemble)"
BASE = ["Random forest", "CatBoost", "XGBoost", "Logistic regression", "MLP (early fusion)"]
MODELS = [MAIN] + BASE + [b + " (augmented)" for b in BASE]
MODELS = [m for m in MODELS if (m, 0, "cal") in P]
SCEN = [s for s in ["complete", "MCAR 10%", "MCAR 30%", "MCAR 50%", "no S1", "no S2", "no S3", "no S4", "no S5",
                    "no S3+S5 (first visit)", "clinic-driven missingness", "per-patient unreliable source",
                    "per-patient lab error (S3)", "noisy S3 (1 SD)", "noisy S5 (2 SD)"] if s in SCN]
ACC_GRID = [0.6, 0.7, 0.8, 0.9]
RATIO = 1 / 4
import os
PEN = float(os.environ.get("PCOS_PEN", "0.5")); SUF = "" if PEN == 0.5 else f"_pen{PEN:g}"


def raw(m, k, s):
    v = P[(m, k, s)]
    if isinstance(v, dict):
        return lg(sig(v["logit"]).mean(0)), sig(v["logit"]).std(0), v["m"].sum(1)
    return lg(v), None, None


def crc_lambda(p_pos, alpha):
    s = np.sort(p_pos); n1 = len(s); j = int(np.floor(alpha * (n1 + 1) - 1))
    if j < 0: return 0.0
    return s[j] if j < n1 else 1.0


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; J = len(x)
    se = np.sqrt((1 / J + RATIO) * x.var(ddof=1)); t = stats.t.ppf(.975, J - 1)
    return x.mean(), x.mean() - t * se, x.mean() + t * se


def ptest(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; J = len(d)
    se = np.sqrt((1 / J + RATIO) * d.var(ddof=1))
    return d.mean(), (2 * stats.t.sf(abs(d.mean()) / se, J - 1) if se > 0 else np.nan)


rows, rel = [], []
age = X["Age (yrs)"].to_numpy(); bmi = X["BMI"].to_numpy()
for m in MODELS:
    for f in F:
        k = f["k"]; yc, yt = y[f["cal"]], y[f["te"]]
        zc, sdc, _ = raw(m, k, "cal"); T = fit_T(zc, yc); pc = sig(zc / T)
        q = conformal_q(pc, yc, ALPHA); lam = crc_lambda(pc[yc == 1], 0.05)
        t_ref = np.quantile(sdc, .9) if sdc is not None else None
        t_abs = np.quantile(sdc, .99) if sdc is not None else None
        for s in SCEN:
            zt, sdt, nsrc = raw(m, k, s); p = sig(zt / T)
            i0, i1 = pred_sets(p, q); size = i0.astype(int) + i1
            cov = np.where(yt == 1, i1, i0)
            tier = np.where(size == 2, "Refer", "Accept").astype(object)
            blocked = size == 0
            if sdt is not None:
                tier[(sdt > t_ref) & (tier == "Accept")] = "Refer"
                tier[(sdt > t_abs) | (nsrc < 3)] = "Abstain"
                blocked = blocked | (sdt > t_ref) | (nsrc < 3)
            tier[size == 0] = "Abstain"
            yhat = np.where(size == 1, i1.astype(int), (p >= .5).astype(int))
            acc = tier == "Accept"
            wrong = (p >= .5).astype(int) != yt
            acc_neg = (p < lam) & ~blocked
            r = dict(Model=m, fold=k, scenario=s,
                     AUROC=roc_auc_score(yt, p), coverage=cov.mean(), cov_PCOS=cov[yt == 1].mean(),
                     accept=acc.mean(), error_all=wrong.mean(),
                     error_accepted=(yhat[acc] != yt[acc]).mean() if acc.any() else np.nan,
                     FNR=((yt == 1) & acc_neg).sum() / (yt == 1).sum(), cleared_neg=acc_neg.mean(),
                     NPV_cleared=1 - ((yt == 1) & acc_neg).sum() / max(acc_neg.sum(), 1))
            # selective error: rank by confidence (plus ensemble SD for RASG-Net, as in the tier rules)
            conf = np.maximum(p, 1 - p)
            score = conf if sdt is None else conf - sdt / (sdt.max() + 1e-9) * PEN
            order = np.argsort(-score); e = wrong[order]
            cg = np.arange(1, len(yt) + 1) / len(yt); risk = np.cumsum(e) / np.arange(1, len(yt) + 1)
            grid = np.linspace(0.05, 1, 96)
            r["AURC"] = np.trapezoid(np.interp(grid, cg, risk), grid) / 0.95
            for a in ACC_GRID:
                r[f"err_at_{int(a*100)}"] = risk[max(int(round(a * len(yt))) - 1, 0)]
            # error at RASG-Net's own acceptance rate is filled below
            r["riskcurve"] = risk
            if s == "complete":
                r["ECE"] = ece(yt, p)
                bins = np.linspace(0, 1, 11)
                for b in range(10):
                    mk = (p >= bins[b]) & (p < bins[b + 1] if b < 9 else p <= 1)
                    rel.append(dict(Model=m, fold=k, bin=b, n=mk.sum(), p_mean=p[mk].mean() if mk.any() else np.nan,
                                    y_mean=yt[mk].mean() if mk.any() else np.nan))
                for g, mk in [("age < 28", age[f["te"]] < 28), ("age >= 28", age[f["te"]] >= 28),
                              ("BMI < 25", bmi[f["te"]] < 25), ("BMI >= 25", bmi[f["te"]] >= 25)]:
                    r[f"sub_{g}_cov"] = cov[mk].mean()
                    r[f"sub_{g}_FNR"] = ((yt == 1) & acc_neg & mk).sum() / max(((yt == 1) & mk).sum(), 1)
                    r[f"sub_{g}_AUROC"] = roc_auc_score(yt[mk], p[mk]) if len(set(yt[mk])) > 1 else np.nan
                    r[f"sub_{g}_n"] = mk.sum()
            rows.append(r)

D = pd.DataFrame(rows)
# matched acceptance: baseline error at RASG-Net's acceptance rate in the same fold and scenario
ra = D[D.Model == MAIN].set_index(["fold", "scenario"])
D["err_at_RASG_accept"] = [row.riskcurve[max(int(round(ra.loc[(row.fold, row.scenario), "accept"] * len(row.riskcurve))) - 1, 0)]
                           for row in D.itertuples()]
D = D.drop(columns="riskcurve")
D.to_csv(f"{RESULTS}/rev_per_fold{SUF}.csv", index=False)

COLS = ["AUROC", "coverage", "cov_PCOS", "accept", "error_accepted", "err_at_RASG_accept", "AURC", "err_at_80",
        "FNR", "cleared_neg", "NPV_cleared"]
out = []
for (m, s), g in D.groupby(["Model", "scenario"], sort=False):
    r = dict(Model=m, scenario=s)
    for c in COLS:
        r[c], r[c + "_lo"], r[c + "_hi"] = ci(g.sort_values("fold")[c])
    if m != MAIN:
        a = D[(D.Model == MAIN) & (D.scenario == s)].set_index("fold"); b = g.set_index("fold")
        for c in ["AUROC", "coverage", "AURC", "FNR"]:
            r[f"d_{c}"], r[f"p_{c}"] = ptest(a[c] - b[c])
        # RASG accepted error vs baseline error at the same acceptance rate
        r["d_err_matched"], r["p_err_matched"] = ptest(a["error_accepted"] - b["err_at_RASG_accept"])
    out.append(r)
S = pd.DataFrame(out); S.to_csv(f"{RESULTS}/rev_summary{SUF}.csv", index=False)
C = D[D.scenario == "complete"]
sub = C.groupby("Model")[[c for c in C.columns if c.startswith("sub_")] + ["ECE"]].mean()
sub.to_csv(f"{RESULTS}/rev_subgroups_ece{SUF}.csv")
pd.DataFrame(rel).groupby(["Model", "bin"])[["n", "p_mean", "y_mean"]].mean().to_csv(f"{RESULTS}/rev_reliability_diagram{SUF}.csv")

# Major 2: how much does missingness alone reveal the label under each scenario?
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
mi = []
for si, (name, cfg) in enumerate(scenario_list()):
    if name not in ("clinic-driven missingness", "MCAR 30%", "MCAR 50%", "no S3+S5 (first visit)"): continue
    rng = np.random.default_rng(10_000 * 0 + si)
    Xs, _, _ = apply_scenario(X, imp, cfg, rng)
    M = Xs.isna().to_numpy().astype(float)
    if M.std(0).sum() == 0:
        mi.append(dict(scenario=name, AUROC_missingness_only=0.5)); continue
    pp = cross_val_predict(LogisticRegression(max_iter=2000), M, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    mi.append(dict(scenario=name, AUROC_missingness_only=roc_auc_score(y, pp)))
pd.DataFrame(mi).to_csv(f"{RESULTS}/rev_missingness_only{SUF}.csv", index=False)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
show = ["complete", "MCAR 30%", "MCAR 50%", "no S1", "no S3+S5 (first visit)", "clinic-driven missingness", "noisy S5 (2 SD)"]
for s in show:
    if s not in SCEN: continue
    print(f"\n=== {s}")
    print(S[S.scenario == s][["Model", "AUROC", "p_AUROC", "coverage", "accept", "error_accepted", "err_at_RASG_accept",
                              "p_err_matched", "AURC", "p_AURC", "FNR", "FNR_hi", "p_FNR", "cleared_neg"]].round(3).to_string(index=False))
print(sub.round(3).to_string()); print(pd.DataFrame(mi))
