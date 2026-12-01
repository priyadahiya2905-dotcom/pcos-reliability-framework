"""Extensions 2B, 2D and 3B for the clinical track (pre-registered in gap_ext/PREREGISTERED_extensions.md).

2B  Conformal risk control (Angelopoulos et al. 2022) of the false-negative rate: a patient is cleared as non-PCOS only if
    p < lambda, where lambda is the largest threshold with (n1 * FNR_cal(lambda) + 1) / (n1 + 1) <= 0.05 on the calibration
    PCOS patients, and the v3 rules do not defer the patient. Patients the v3 tiers accept as PCOS stay accepted as PCOS;
    everyone else is referred.
2D  Decision-curve analysis: net benefit of each model (treat if p >= threshold) and of the three-tier policy (accepted
    positives treated, accepted negatives not, deferred patients get a confirmatory test assumed correct, cost r each).
3B  Reason codes for every deferred patient and the error rate within each reason.
Same 5 x 3 folds, v3 tier rules, alpha = 0.10.  usage: PCOS_SETTING=full [PCOS_SEED=7] python ext_clinical.py
"""
import pickle
import numpy as np, pandas as pd
from scipy import stats
from common import *
from cp_utils import fit_T, conformal_q, pred_sets, ALPHA

sig = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = R["preds"]
MAIN = "RASG-Net (ensemble)"
MODELS = [MAIN, "Random forest", "XGBoost", "CatBoost", "Logistic regression", "Stacked ensemble", "FT-Transformer", "TabNet"]
MODELS = [m for m in MODELS if (m, 0, "cal") in P]
SCEN = [s for s in ["complete", "MCAR 30%", "MCAR 50%", "clinic-driven missingness", "no S3+S5 (first visit)",
                    "per-patient unreliable source", "noisy S5 (2 SD)"] if s in R["scenarios"]]
MIN_SOURCES = 3
FNR_TARGET = 0.05
PT = np.round(np.arange(0.10, 0.51, 0.05), 2)
COSTS = [0.02, 0.05, 0.10]


def raw(m, k, s):
    v = P[(m, k, s)]
    if isinstance(v, dict):
        return lg(sig(v["logit"]).mean(0)), sig(v["logit"]).std(0), v["m"].sum(1)
    return lg(v), None, None


def crc_lambda(p_pos, alpha):
    """largest lambda (clear if p < lambda) with (n1*FNR_hat + 1)/(n1 + 1) <= alpha."""
    s = np.sort(p_pos); n1 = len(s); j = int(np.floor(alpha * (n1 + 1) - 1))
    if j < 0: return 0.0                       # too few positives for any guarantee: clear nobody
    return s[j] if j < n1 else 1.0             # j positives lie strictly below s[j]


rec = []
for m in MODELS:
    for f in R["folds"]:
        k = f["k"]; yc, yt = y[f["cal"]], y[f["te"]]
        zc, sdc, _ = raw(m, k, "cal"); T = fit_T(zc, yc); pcal = sig(zc / T)
        q = conformal_q(pcal, yc, ALPHA); lam = crc_lambda(pcal[yc == 1], FNR_TARGET)
        t_ref = np.quantile(sdc, .9) if sdc is not None else None; t_abs = np.quantile(sdc, .99) if sdc is not None else None
        for s in SCEN:
            zt, sdt, nsrc = raw(m, k, s); p = sig(zt / T)
            i0, i1 = pred_sets(p, q); size = i0.astype(int) + i1
            reasons = [[] for _ in range(len(yt))]
            tier = np.where(size == 2, "Refer", "Accept").astype(object)
            for i in np.where(size == 2)[0]: reasons[i].append("ambiguous prediction set")
            if sdt is not None:
                r1 = (sdt > t_ref) & (sdt <= t_abs); r2 = sdt > t_abs; r3 = nsrc < MIN_SOURCES
                tier[r1 & (tier == "Accept")] = "Refer"; tier[r2] = "Abstain"; tier[r3] = "Abstain"
                for i in np.where(r1)[0]: reasons[i].append("high ensemble disagreement")
                for i in np.where(r2)[0]: reasons[i].append("very high ensemble disagreement")
                for i in np.where(r3)[0]: reasons[i].append("fewer than 3 sources")
            tier[size == 0] = "Abstain"
            for i in np.where(size == 0)[0]: reasons[i].append("empty prediction set")
            yhat = np.where(size == 1, i1.astype(int), (p >= .5).astype(int))
            # 2B: FNR-controlled clearing
            blocked = np.array([any(r != "ambiguous prediction set" for r in rr) for rr in reasons])
            acc_neg = (p < lam) & ~blocked
            acc_pos = (tier == "Accept") & (yhat == 1) & ~acc_neg
            for i in range(len(yt)):
                rec.append(dict(Model=m, fold=k, scenario=s, idx=int(f["te"][i]), y=int(yt[i]), p=float(p[i]),
                                tier=tier[i], yhat=int(yhat[i]), reasons="; ".join(reasons[i]), lam=lam,
                                crc=("neg" if acc_neg[i] else "pos" if acc_pos[i] else "refer")))
D = pd.DataFrame(rec); D["wrong"] = (D.p >= .5).astype(int) != D.y
D.to_csv(f"{RESULTS}/ext_clinical_per_patient.csv", index=False)
pd.set_option("display.width", 220)


def tci(x):
    x = np.asarray(x, float); J = len(x); se = np.sqrt((1 / J + 1 / 4) * x.var(ddof=1)); t = stats.t.ppf(.975, J - 1)
    return x.mean(), x.mean() - t * se, x.mean() + t * se


# ---------------- 2B
rows = []
for (m, s), g in D.groupby(["Model", "scenario"], sort=False):
    pf = g.groupby("fold").apply(lambda h: pd.Series(dict(
        FNR=((h.y == 1) & (h.crc == "neg")).sum() / max((h.y == 1).sum(), 1),
        FOR=((h.y == 1) & (h.crc == "neg")).sum() / max((h.crc == "neg").sum(), 1),
        cleared_neg=(h.crc == "neg").mean(), accepted_pos=(h.crc == "pos").mean(), referred=(h.crc == "refer").mean(),
        PPV_acc_pos=((h.y == 1) & (h.crc == "pos")).sum() / max((h.crc == "pos").sum(), 1))), include_groups=False)
    mu, lo, hi = tci(pf.FNR)
    rows.append(dict(Model=m, scenario=s, FNR=mu, FNR_lo=lo, FNR_hi=hi, **pf.drop(columns="FNR").mean().to_dict()))
B = pd.DataFrame(rows); B.to_csv(f"{RESULTS}/ext2b_fnr_control.csv", index=False)
print("=== 2B FNR control (target 0.05)"); print(B.round(3).to_string(index=False))

# ---------------- 2D
rows = []
for (m, s), g in D.groupby(["Model", "scenario"], sort=False):
    n = len(g); prev = g.y.mean()
    for pt in PT:
        w = pt / (1 - pt)
        tp = ((g.p >= pt) & (g.y == 1)).sum(); fp = ((g.p >= pt) & (g.y == 0)).sum()
        r = dict(Model=m, scenario=s, threshold=pt, NB_model=tp / n - fp / n * w, NB_treat_all=prev - (1 - prev) * w, NB_treat_none=0.0)
        acc = g.tier == "Accept"; tpa = (acc & (g.yhat == 1) & (g.y == 1)).sum(); fpa = (acc & (g.yhat == 1) & (g.y == 0)).sum()
        tpd = (~acc & (g.y == 1)).sum(); nd = (~acc).sum()
        for c in COSTS: r[f"NB_tiers_r{c}"] = (tpa + tpd) / n - fpa / n * w - c * nd / n
        rows.append(r)
DC = pd.DataFrame(rows); DC.to_csv(f"{RESULTS}/ext2d_decision_curve.csv", index=False)
print("=== 2D net benefit, RASG-Net"); print(DC[DC.Model == MAIN].round(3).to_string(index=False))

# ---------------- 3B
rows = []
for (m, s), g in D[D.Model == MAIN].groupby(["Model", "scenario"], sort=False):
    acc = g[g.tier == "Accept"]; dfr = g[g.tier != "Accept"]
    row = dict(scenario=s, accepted=len(acc), err_accepted=acc.wrong.mean(), deferred=len(dfr),
               deferred_with_reason=(dfr.reasons != "").mean() if len(dfr) else np.nan)
    rows.append(row)
    for reason in ["ambiguous prediction set", "high ensemble disagreement", "very high ensemble disagreement",
                   "fewer than 3 sources", "empty prediction set"]:
        h = g[g.reasons.str.contains(reason, regex=False) & (g.tier != "Accept")]
        rows.append(dict(scenario=s, reason=reason, n=len(h), err_reason=h.wrong.mean() if len(h) else np.nan,
                         err_accepted=acc.wrong.mean()))
RB = pd.DataFrame(rows); RB.to_csv(f"{RESULTS}/ext3b_reasons.csv", index=False)
print("=== 3B reasons, RASG-Net"); print(RB.round(3).to_string(index=False))
