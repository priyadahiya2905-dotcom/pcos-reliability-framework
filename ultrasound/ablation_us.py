"""Ultrasound ablation from the saved v3 fine-tuned predictions (no retraining).
A. Tier rules: pure conformal -> + ensemble disagreement -> + out-of-distribution -> + quality gate (= full framework).
B. Ensemble vs single member (mean over the 5 members): AUROC and ECE, clean and degraded.
C. Calibration of the conformal sets on clean images: unweighted vs clip-weighted vs clip-exact (from E1)."""
import os
import json
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

R = os.environ.get("PCOS_US_WORK", "work/ultrasound"); ALPHA = 0.10
os.makedirs("outputs", exist_ok=True)
df = pd.read_csv(f"{R}/results/image_index_with_groups.csv"); G = df.group.to_numpy()
Q = np.load(f"{R}/gap2/quality_measures.npy")                    # [clean, speckle, blur, low_gain] x images x 4
VIEWS = ["clean", "speckle", "blur", "low_gain"]
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(.05, 20), method="bounded").x


def cw(g):
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True); return 1. / cnt[inv]


def conformal_q(pc, yc, w):
    q = {}
    for c in (0, 1):
        mk = yc == c; s = (1 - pc[mk]) if c == 1 else pc[mk]; ww = w[mk]; o = np.argsort(s); s, ww = s[o], ww[o]
        lev = min(1., (1 - ALPHA) * (1 + 1 / max(ww.sum(), 1)))
        q[c] = 1. if lev >= 1 else s[min(np.searchsorted(np.cumsum(ww) / ww.sum(), lev), len(s) - 1)]
    return q


def ece(y, p, b=10):
    e = np.minimum((p * b).astype(int), b - 1); return sum(abs(p[e == k].mean() - y[e == k].mean()) * (e == k).mean() for k in range(b) if (e == k).any())


A, B = [], []
for lab, d in [("pco", "finetuned_results/pco_v3/finetuned_pco"), ("abnormal", "finetuned_results/abnormal_v3/finetuned_abnormal")]:
    y = df[lab].to_numpy().astype(int)
    for f in [f for f in json.load(open(f"{R}/results/folds_{lab}.json"))["folds"] if f["proto"] == "group"]:
        Z = np.load(f"{R}/{d}/preds/group_{f['k']}_UA-PCOSNet.npz"); ci, ti = np.array(f["cal"]), np.array(f["te"]); yc, yt = y[ci], y[ti]
        zc = lg(sig(Z["logit_cal"]).mean(0)); T = fit_T(zc, yc); q = conformal_q(sig(zc / T), yc, cw(G[ci]))
        sdc = sig(Z["logit_cal"]).std(0); t_ref, t_abs = np.quantile(sdc, .9), np.quantile(sdc, .99); othr = np.quantile(Z["ood_cal"], .99)
        lo, hi = np.percentile(Q[0, ci], .5, 0), np.percentile(Q[0, ci], 99.5, 0)
        for vi, v in enumerate(VIEWS):
            L = Z[f"logit_{v}"]; pm = sig(L).mean(0); pc = sig(lg(pm) / T); sd = sig(L).std(0)
            i1 = (1 - pc) <= q[1]; i0 = pc <= q[0]; size = i0.astype(int) + i1
            yhat = np.where(size == 1, i1.astype(int), (pc >= .5).astype(int)); wrong = (pc >= .5).astype(int) != yt
            flag = ((Q[vi, ti] < lo) | (Q[vi, ti] > hi)).any(1)
            tier = np.where(size == 2, "Refer", "Accept").astype(object)
            steps = {}
            t0 = tier.copy(); t0[size == 0] = "Abstain"; steps["1 Pure conformal"] = t0
            t1 = tier.copy(); t1[(sd > t_ref) & (t1 == "Accept")] = "Refer"; t1[sd > t_abs] = "Abstain"; t1[size == 0] = "Abstain"; steps["2 + ensemble disagreement"] = t1
            t2 = t1.copy(); t2[Z[f"ood_{v}"] > othr] = "Abstain"; steps["3 + out-of-distribution"] = t2
            t3 = t2.copy(); t3[flag] = "Abstain"; steps["4 + quality gate (full)"] = t3
            for nm, t in steps.items():
                acc = t == "Accept"
                A.append(dict(label=lab, view=v, variant=nm, fold=f["k"], accepted=acc.mean(), error_all=wrong.mean(),
                              error_accepted=(yhat[acc] != yt[acc]).mean() if acc.any() else np.nan,
                              errors_deferred=(wrong & ~acc).sum() / max(wrong.sum(), 1)))
            for m in range(L.shape[0]):
                pmm = sig(L[m]); B.append(dict(label=lab, view=v, model="single member", fold=f["k"], member=m, AUROC=roc_auc_score(yt, pmm), ECE=ece(yt, pmm)))
            B.append(dict(label=lab, view=v, model="5-member ensemble", fold=f["k"], member=-1, AUROC=roc_auc_score(yt, pm), ECE=ece(yt, pm)))
pd.set_option("display.width", 220)
TA = pd.DataFrame(A).groupby(["label", "view", "variant"]).mean(numeric_only=True).drop(columns="fold")
TB = pd.DataFrame(B).groupby(["label", "view", "model"]).mean(numeric_only=True).drop(columns=["fold", "member"])
print(TA.round(3).to_string()); print(); print(TB.round(3).to_string())
TA.to_csv("outputs/ablation_us_tiers.csv"); TB.to_csv("outputs/ablation_us_ensemble.csv")
