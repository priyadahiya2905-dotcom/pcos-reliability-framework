"""E1 clip-exact conformal prediction (pre-registered, ADDENDUM 3). usage: python ext_e1_clip_exact.py
For each label and run (main, confirmation): clip-weighted (existing) vs clip-exact (one image per clip, B = 200 draws)."""
import json
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar

import os
ROOT = os.environ.get("PCOS_US_WORK", "work/ultrasound"); os.makedirs("outputs", exist_ok=True); ALPHA, B = 0.10, 200
DRAWS = []
df = pd.read_csv(f"{ROOT}/results/image_index_with_groups.csv"); G = df.group.to_numpy()
sig = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
RUNS = {("abnormal", "main"): ("finetuned_results/abnormal_v3/finetuned_abnormal", "folds_abnormal.json"),
        ("abnormal", "confirm"): ("step2/abnormal/confirm_abnormal", "folds_abnormal_confirm.json"),
        ("pco", "main"): ("finetuned_results/pco_v3/finetuned_pco", "folds_pco.json"),
        ("pco", "confirm"): ("step2/pco/confirm_pco", "folds_pco_confirm.json")}


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(.05, 20), method="bounded").x


def cw(g):
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True); return 1. / cnt[inv]


def q_weighted(pc, yc, w):                                   # identical to us_finetune.conformal_q
    q = {}
    for c in (0, 1):
        mk = yc == c; s = (1 - pc[mk]) if c == 1 else pc[mk]; ww = w[mk]; o = np.argsort(s); s, ww = s[o], ww[o]
        lev = min(1., (1 - ALPHA) * (1 + 1 / max(ww.sum(), 1)))
        q[c] = 1. if lev >= 1 else s[min(np.searchsorted(np.cumsum(ww) / ww.sum(), lev), len(s) - 1)]
    return q


def q_exact(pc, yc, gc, rng):
    """one image per (clip, class), standard split-conformal quantile ceil((n+1)(1-alpha))/n."""
    q = {}
    for c in (0, 1):
        mk = np.where(yc == c)[0]; s = (1 - pc[mk]) if c == 1 else pc[mk]
        perm = rng.permutation(len(mk)); _, first = np.unique(gc[mk][perm], return_index=True)
        s1 = np.sort(s[perm][first]); n = len(s1); r = int(np.ceil((n + 1) * (1 - ALPHA)))
        q[c] = 1. if r > n else s1[r - 1]
    return q


def evaluate(pt, yt, q, wt):
    i1 = (1 - pt) <= q[1]; i0 = pt <= q[0]; cov = np.where(yt == 1, i1, i0); single = (i0 ^ i1)
    pred = i1.astype(int); err = single & (pred != yt)
    return dict(cov_clip=(cov * wt).sum() / wt.sum(), cov_img=cov.mean(), set_size=(i0.astype(int) + i1).mean(),
                accepted=single.mean(), err_accepted=err.sum() / max(single.sum(), 1))


rows, boot = [], []
for (lab, run), (d, ff) in RUNS.items():
    y = df[lab].to_numpy()
    F = [f for f in json.load(open(f"{ROOT}/results/{ff}"))["folds"] if f["proto"] == "group"]
    covs_w = []
    for f in F:
        Z = np.load(f"{ROOT}/{d}/preds/group_{f['k']}_UA-PCOSNet.npz")
        ci, ti = np.array(f["cal"]), np.array(f["te"]); yc, yt = y[ci], y[ti]
        zc = lg(sig(Z["logit_cal"]).mean(0)); T = fit_T(zc, yc); pc = sig(zc / T); pt = sig(lg(sig(Z["logit_clean"]).mean(0)) / T)
        wt = cw(G[ti])
        r = evaluate(pt, yt, q_weighted(pc, yc, cw(G[ci])), wt); rows.append(dict(label=lab, run=run, fold=f["k"], method="clip-weighted", **r))
        rng = np.random.default_rng(1000 + f["k"])
        Edraw = pd.DataFrame([evaluate(pt, yt, q_exact(pc, yc, G[ci], rng), wt) for _ in range(B)]); E = Edraw.mean()
        DRAWS.append(Edraw.assign(label=lab, run=run, fold=f["k"], draw=np.arange(B)))
        rows.append(dict(label=lab, run=run, fold=f["k"], method="clip-exact", **E.to_dict()))
        # per test-clip coverage of the clip-weighted method, for the bootstrap
        q = q_weighted(pc, yc, cw(G[ci])); i1 = (1 - pt) <= q[1]; i0 = pt <= q[0]; cov = np.where(yt == 1, i1, i0)
        covs_w.append(pd.DataFrame(dict(g=G[ti], c=cov)).groupby("g").c.mean().to_numpy())
    cc = np.concatenate(covs_w); rb = np.random.default_rng(0)
    bs = [rb.choice(cc, len(cc)).mean() for _ in range(5000)]
    boot.append(dict(label=lab, run=run, clips=len(cc), cov_clip=cc.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))

D = pd.DataFrame(rows); A = D.groupby(["label", "run", "method"]).mean(numeric_only=True).drop(columns="fold")
pd.set_option("display.width", 200); print(A.round(4).to_string()); print(); Bt = pd.DataFrame(boot); print(Bt.round(4).to_string())
A.to_csv("outputs/ext_e1_clip_exact.csv"); D.to_csv("outputs/ext_e1_clip_exact_per_fold.csv", index=False)
Bt.to_csv("outputs/ext_e1_bootstrap_clipweighted.csv", index=False)
ex = A.xs("clip-exact", level="method"); w = A.xs("clip-weighted", level="method")
print("C1 coverage >= 0.90 (all label x run):", bool((ex.cov_clip >= .90).all()))
print("C2 accepted error not > 2 points worse:", bool(((ex.err_accepted - w.err_accepted) <= .02).all()))

DR = pd.concat(DRAWS); DR.to_csv("outputs/ext_e1_clip_exact_draws.csv", index=False)
M = DR.groupby(["label", "run", "draw"]).cov_clip.mean().reset_index()
S = M.groupby(["label", "run"]).cov_clip.agg(mean="mean", sd="std", p5=lambda x: np.percentile(x, 5), p95=lambda x: np.percentile(x, 95), min="min",
                                             share_ge_090=lambda x: (x >= .90).mean())
print(S.round(3).to_string()); S.to_csv("outputs/ext_e1_clip_exact_spread.csv")
print("fold-level single draws below 0.90:", round((DR.cov_clip < .90).mean(), 3))
