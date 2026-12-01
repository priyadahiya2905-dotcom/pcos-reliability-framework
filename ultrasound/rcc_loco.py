"""Leave-one-degradation-out version of ext_rcc_ultrasound.py (revision analysis, Table S6): the quality estimator and
quality-level calibration pools are fitted on clean images plus two corruption types and evaluated on the held-out type
(mode 'all' reproduces the in-family analysis). usage: python ultrasound/rcc_loco.py <reliability_preds npz> <label>
"""
"""Reliability-conditional conformal prediction (RCC), ultrasound half: image quality = reliability.
Pre-registered in gap_ext/PREREGISTERED_extensions.md (addendum). Analyses reliability_preds_<label>.npz (Kaggle step 3).

Per fold:
 * the reliability level of every image (0 clean, 1 mild, 2 moderate, 3 severe) is ESTIMATED from its four quality
   measures by multinomial logistic regression trained on the fold's calibration images in all 10 versions;
 * for each estimated level, Mondrian conformal thresholds (alpha 0.10) and the conformal-risk-control threshold for
   missed PCOS (target 0.05) come from the calibration images assigned to that level; every clip gets total weight 1
   in a level's pool; a level with < 20 positive clips abstains;
 * compared with (a) clean calibration, no gate, and (b) clean calibration + the current quality gate.
usage: python ext_rcc_ultrasound.py <reliability_preds npz> <label> [--quality_cache path]
"""
import sys, json, os
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

NPZ, LAB = sys.argv[1], sys.argv[2]
ROOT = Path(os.environ.get("PCOS_US_WORK", "work/ultrasound"))
Z = np.load(NPZ); VIEWS = list(Z["views"])
df = pd.read_csv(ROOT / "results/image_index_with_groups.csv"); y = df[LAB].to_numpy(); G = df.group.to_numpy()
SEVERITY = {"blur": [1.0, 2.0, 4.0], "speckle": [0.10, 0.25, 0.50], "low_gain": [(.75, .85), (.55, .70), (.35, .50)]}
VIEW_ID = {"clean": 0}
for i, k in enumerate(SEVERITY):
    for j in range(3): VIEW_ID[f"{k}@{j}"] = 500 + 10 * i + j
LEVEL = {v: 0 if v == "clean" else int(v.split("@")[1]) + 1 for v in VIEWS}
SEED, ALPHA, TARGET, MIN_POS_CLIPS = 2026, 0.10, 0.05, 20
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def corrupt(im, view, rng):
    if view == "clean": return im
    a = np.asarray(im, np.float32); base, j = view.split("@"); lv = SEVERITY[base][int(j)]
    if base == "speckle": a = a * (1 + rng.normal(0, lv, a.shape))
    elif base == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(lv)), np.float32)
    else: a = (a - a.mean()) * lv[0] + a.mean() * lv[1]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def measures(im):
    a = np.asarray(im, np.float32)
    return (np.log(ndimage.laplace(a).var() + 1e-6), np.log((a - ndimage.gaussian_filter(a, 1)).std() + 1e-6), np.log(a.std() + 1e-6), a.mean())


QC = ROOT / "gap2/quality_measures_graded_seed2026.npy"
if QC.exists(): Q = np.load(QC)
else:
    Q = np.zeros((len(VIEWS), len(df), 4))
    for j, pth in enumerate(df.path):
        base = Image.open(ROOT / pth).convert("L").resize((299, 299), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
        for vi, v in enumerate(VIEWS):
            Q[vi, j] = measures(corrupt(base, v, np.random.default_rng(SEED * 7919 + j * 31 + VIEW_ID[v])))
    np.save(QC, Q)


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def clipw(groups):
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]


def wq(s, w, lev):
    o = np.argsort(s, kind="stable"); s, w = s[o], w[o]; c = np.cumsum(w) / w.sum()
    return s[min(np.searchsorted(c, lev), len(s) - 1)]


def calibrate(p, yy, groups):
    """clip-weighted Mondrian conformal thresholds + clip-weighted CRC lambda; None if too few positive clips."""
    w = clipw(groups); q = {}
    for c in (0, 1):
        m = yy == c; n = w[m].sum(); lev = min(1.0, (1 - ALPHA) * (1 + 1 / max(n, 1)))
        q[c] = 1.0 if lev >= 1 or m.sum() == 0 else wq((1 - p[m]) if c == 1 else p[m], w[m], lev)
    pos = yy == 1; npos = len(np.unique(groups[pos]))
    if npos < MIN_POS_CLIPS: return None
    wp = clipw(groups[pos]); s = p[pos]; o = np.argsort(s); s, wp = s[o], wp[o]; n = wp.sum()
    cum = np.concatenate([[0], np.cumsum(wp)]) / n; ok = np.where((n * cum + 1) / (n + 1) <= TARGET)[0]
    lam = 0.0 if len(ok) == 0 else (s[ok.max()] if ok.max() < len(s) else 1.0)
    return q, lam


MODES = ["all", "blur", "speckle", "low_gain"]
folds = sorted({int(k.split("_")[0][1:]) for k in Z.files if k.startswith("f")})
rows = []
for k in folds:
    ci, ti = Z[f"f{k}_cal_idx"], Z[f"f{k}_te_idx"]
    pc = lambda part, v: sig(Z[f"f{k}_{part}_{v}"]).mean(0)
    T = fit_T(lg(pc("cal", "clean")), y[ci]); cal = lambda part, v: sig(lg(pc(part, v)) / T)
    std = calibrate(cal("cal", "clean"), y[ci], G[ci])
    lo, hi = np.percentile(Q[0, ci], .5, 0), np.percentile(Q[0, ci], 99.5, 0)
    wte = clipw(G[ti])
    for mode in MODES:
        fitv = [v for v in VIEWS if mode == "all" or not v.startswith(mode)]
        testv = VIEWS if mode == "all" else [v for v in VIEWS if v.startswith(mode)]
        Xq = np.concatenate([Q[VIEWS.index(v), ci] for v in fitv]); Lq = np.concatenate([[LEVEL[v]] * len(ci) for v in fitv])
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xq, Lq)
        P_ = np.concatenate([cal("cal", v) for v in fitv]); Y_ = np.tile(y[ci], len(fitv)); G_ = np.tile(G[ci], len(fitv))
        Lhat = est.predict(Xq)
        CAL = {L: calibrate(P_[Lhat == L], Y_[Lhat == L], G_[Lhat == L]) if (Lhat == L).sum() else None for L in range(4)}
        for v in testv:
            vi = VIEWS.index(v); p = cal("te", v); yt = y[ti]; Lt = est.predict(Q[vi, ti]); gate = ((Q[vi, ti] < lo) | (Q[vi, ti] > hi)).any(1)
            for pol in ["a_standard", "b_gate", "rcc"]:
                acc = np.zeros(len(ti), bool); cov = np.zeros(len(ti), bool); clr = np.zeros(len(ti), bool); live = np.ones(len(ti), bool)
                for i in range(len(ti)):
                    c = std if pol != "rcc" else CAL[Lt[i]]
                    if c is None or (pol == "b_gate" and gate[i]): live[i] = False; continue
                    q, lam = c; i1 = (1 - p[i]) <= q[1]; i0 = p[i] <= q[0]
                    cov[i] = i1 if yt[i] == 1 else i0; acc[i] = (int(i0) + int(i1)) == 1; clr[i] = p[i] < lam
                pos = yt == 1
                rows.append(dict(fold=k, mode=mode, view=v, policy=pol, live=live.mean(),
                                 coverage=(cov * wte)[live].sum() / max(wte[live].sum(), 1e-9) if live.any() else np.nan,
                                 accepted=(acc & live).mean(), FNR=(clr & live & pos).sum() / max(pos.sum(), 1)))
    print("fold", k, flush=True)
D = pd.DataFrame(rows); D.to_csv(Path(NPZ).with_name(f"rcc_loco_{LAB}.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
print(D.groupby(["mode", "view", "policy"], sort=False).mean(numeric_only=True).drop(columns="fold").round(3).to_string())
