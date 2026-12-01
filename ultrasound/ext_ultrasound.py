"""Extensions 2B, 2D and 3B for the ultrasound track (pre-registered in gap_ext/PREREGISTERED_extensions.md).

Recomputes, from the saved predictions, exactly the v3 tiers of us_finetune.py (clip-aware Mondrian conformal, alpha 0.10,
member-probability disagreement, cross-fitted OOD score, image-quality gate) and adds:
2B  clip-weighted conformal risk control of the false-negative rate (target 0.05): an image is cleared as negative only if
    p < lambda and no other rule defers it; images the v3 tiers accept as positive stay positive; the rest are referred.
2D  decision-curve analysis for every model and for the three-tier policy (deferred = confirmatory test, cost r).
3B  reason codes for every deferred image and the error rate per reason.
usage: python ext_ultrasound.py <run: original|confirm> <label>
"""
import os
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageFilter
from scipy import ndimage, stats
from scipy.optimize import minimize_scalar

RUN, LAB = sys.argv[1], sys.argv[2]
ROOT = Path(os.environ.get("PCOS_US_WORK", "work/ultrasound"))
D_ = {("original", "pco"): ("finetuned_results/pco_v3/finetuned_pco", "folds_pco.json", 2026),
      ("original", "abnormal"): ("finetuned_results/abnormal_v3/finetuned_abnormal", "folds_abnormal.json", 2026),
      ("confirm", "pco"): ("step2/pco/confirm_pco", "folds_pco_confirm.json", 7),
      ("confirm", "abnormal"): ("step2/abnormal/confirm_abnormal", "folds_abnormal_confirm.json", 7)}[(RUN, LAB)]
PRED, FOLDS, SEED = ROOT / D_[0] / "preds", ROOT / "results" / D_[1], D_[2]
df = pd.read_csv(ROOT / "results/image_index_with_groups.csv"); y = df[LAB].to_numpy(); G = df.group.to_numpy()
F = [f for f in json.load(open(FOLDS))["folds"] if f["proto"] == "group"]
VIEWS = ["clean", "speckle", "blur", "low_gain"]; VIEW_ID = {"clean": 0, "speckle": 101, "blur": 202, "low_gain": 303}
MODELS = sorted({p.name.split("_", 2)[2][:-4] for p in PRED.glob("group_0_*.npz")}, key=lambda m: (m != "UA-PCOSNet", m))
ALPHA, FNR_TARGET, PT, COSTS = 0.10, 0.05, np.round(np.arange(0.10, 0.51, 0.05), 2), [0.02, 0.05, 0.10]
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def cw(idx):
    _, inv, cnt = np.unique(G[idx], return_inverse=True, return_counts=True); return 1.0 / cnt[inv]


def conformal_q(p, yy, w):
    q = {}
    for c in (0, 1):
        m = yy == c; s = (1 - p[m]) if c == 1 else p[m]; ww = w[m]; o = np.argsort(s, kind="stable"); s, ww = s[o], ww[o]
        n = ww.sum(); lev = min(1.0, (1 - ALPHA) * (1 + 1 / max(n, 1)))
        q[c] = 1.0 if lev >= 1 else s[min(np.searchsorted(np.cumsum(ww) / n, lev), len(s) - 1)]
    return q


def crc_lambda(p_pos, w_pos, alpha):
    """weighted conformal risk control: clip-weighted FNR, effective n = number of positive clips."""
    o = np.argsort(p_pos); s, w = p_pos[o], w_pos[o]; n = w.sum()
    cum = np.concatenate([[0], np.cumsum(w)]) / n                  # FNR_hat if lambda just above s[j-1]
    ok = (n * cum + 1) / (n + 1) <= alpha
    j = np.where(ok)[0].max() if ok.any() else -1
    if j < 0: return 0.0
    return s[j] if j < len(s) else 1.0


# ---- quality measures (same definition and seeds as us_finetune.py)
def corrupt(im, kind, rng):
    a = np.asarray(im, np.float32)
    if kind == "speckle": a = a * (1 + rng.normal(0, .5, a.shape))
    elif kind == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(4)), np.float32)
    elif kind == "low_gain": a = (a - a.mean()) * .35 + a.mean() * .5
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def measures(im):
    a = np.asarray(im, np.float32)
    return (np.log(ndimage.laplace(a).var() + 1e-6), np.log((a - ndimage.gaussian_filter(a, 1)).std() + 1e-6), np.log(a.std() + 1e-6), a.mean())


QN = ["sharpness", "noise", "contrast", "brightness"]
qc = ROOT / f"gap2/quality_measures_seed{SEED}.npy"
if SEED == 2026 and (ROOT / "gap2/quality_measures.npy").exists(): qc = ROOT / "gap2/quality_measures.npy"
if qc.exists(): Q = np.load(qc)
else:
    Q = np.zeros((4, len(df), 4))
    for j, p in enumerate(df.path):
        base = Image.open(ROOT / p).convert("L").resize((299, 299), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
        for vi, v in enumerate(VIEWS):
            Q[vi, j] = measures(base if v == "clean" else corrupt(base, v, np.random.default_rng(SEED * 7919 + j * 31 + VIEW_ID[v])))
    np.save(qc, Q)

rec = []
for m in MODELS:
    for f in F:
        d = np.load(PRED / f"group_{f['k']}_{m}.npz"); cal, te = np.array(f["cal"]), np.array(f["te"]); yc, yt = y[cal], y[te]
        Lc = d["logit_cal"]; zc = lg(sig(Lc).mean(0)); T = fit_T(zc, yc); pcal = sig(zc / T)
        q = conformal_q(pcal, yc, cw(cal)); lam = crc_lambda(pcal[yc == 1], cw(cal)[yc == 1], FNR_TARGET)
        ens = Lc.shape[0] > 1
        if ens:
            sdc = sig(Lc).std(0); t_ref, t_abs = np.quantile(sdc, .9), np.quantile(sdc, .99); ood_thr = np.quantile(d["ood_cal"], .99)
        lo, hi = np.percentile(Q[0, cal], .5, 0), np.percentile(Q[0, cal], 99.5, 0)
        wte = cw(te)
        for vi, v in enumerate(VIEWS):
            Lv = d[f"logit_{v}"]; p = sig(lg(sig(Lv).mean(0)) / T)
            i1 = (1 - p) <= q[1]; i0 = p <= q[0]; size = i0.astype(int) + i1
            qt = Q[vi, te]; qfail = (qt < lo) | (qt > hi)
            reasons = [[] for _ in te]
            tier = np.where(size == 2, "Refer", "Accept").astype(object)
            for i in np.where(size == 2)[0]: reasons[i].append("ambiguous prediction set")
            if ens:
                sd = sig(Lv).std(0); r1 = (sd > t_ref) & (sd <= t_abs); r2 = sd > t_abs; r3 = d[f"ood_{v}"] > ood_thr
                tier[r1 & (tier == "Accept")] = "Refer"; tier[r2] = "Abstain"; tier[r3] = "Abstain"
                for i in np.where(r1)[0]: reasons[i].append("high ensemble disagreement")
                for i in np.where(r2)[0]: reasons[i].append("very high ensemble disagreement")
                for i in np.where(r3)[0]: reasons[i].append("unusual image (out-of-distribution)")
            for i in np.where(qfail.any(1))[0]:
                reasons[i].append("image quality: " + "/".join(QN[c] for c in range(4) if qfail[i, c]))
            tier[qfail.any(1)] = "Abstain"
            tier[size == 0] = "Abstain"
            for i in np.where(size == 0)[0]: reasons[i].append("empty prediction set")
            yhat = np.where(size == 1, i1.astype(int), (p >= .5).astype(int))
            blocked = np.array([any(r != "ambiguous prediction set" for r in rr) for rr in reasons])
            acc_neg = (p < lam) & ~blocked; acc_pos = (tier == "Accept") & (yhat == 1) & ~acc_neg
            for i in range(len(te)):
                rec.append(dict(Model=m, fold=f["k"], view=v, image=int(te[i]), w=wte[i], y=int(yt[i]), p=float(p[i]),
                                tier=tier[i], yhat=int(yhat[i]), reasons="; ".join(reasons[i]), lam=lam,
                                crc="neg" if acc_neg[i] else "pos" if acc_pos[i] else "refer"))
D = pd.DataFrame(rec); D["wrong"] = (D.p >= .5).astype(int) != D.y
OUT = ROOT / "gap_ext" / f"{RUN}_{LAB}"; OUT.mkdir(parents=True, exist_ok=True)
D.to_csv(OUT / "ext_ultrasound_per_image.csv.gz", index=False)
pd.set_option("display.width", 230)


def tci(x):
    x = np.asarray(x, float); J = len(x); se = np.sqrt((1 / J + 1 / 4) * x.var(ddof=1)); t = stats.t.ppf(.975, J - 1)
    return x.mean(), x.mean() - t * se, x.mean() + t * se


rows = []
for (m, v), g in D.groupby(["Model", "view"], sort=False):
    pf = []
    for k, h in g.groupby("fold"):
        pos = h.y == 1; neg = h.crc == "neg"
        pf.append(dict(FNR=(pos & neg).sum() / max(pos.sum(), 1),
                       FNR_clip=(h.w * (pos & neg)).sum() / max((h.w * pos).sum(), 1e-9),
                       cleared_neg=neg.mean(), accepted_pos=(h.crc == "pos").mean(), referred=(h.crc == "refer").mean()))
    pf = pd.DataFrame(pf); mu, lo, hi = tci(pf.FNR)
    rows.append(dict(Model=m, view=v, FNR=mu, FNR_lo=lo, FNR_hi=hi, **pf.drop(columns="FNR").mean().to_dict()))
B = pd.DataFrame(rows); B.to_csv(OUT / "ext2b_fnr_control.csv", index=False)
print(f"=== {RUN} {LAB} 2B (target 0.05)"); print(B.round(3).to_string(index=False))

rows = []
for (m, v), g in D.groupby(["Model", "view"], sort=False):
    n = len(g); prev = g.y.mean()
    for pt in PT:
        w = pt / (1 - pt); tp = ((g.p >= pt) & (g.y == 1)).sum(); fp = ((g.p >= pt) & (g.y == 0)).sum()
        r = dict(Model=m, view=v, threshold=pt, NB_model=tp / n - fp / n * w, NB_treat_all=prev - (1 - prev) * w, NB_treat_none=0.0)
        acc = g.tier == "Accept"; tpa = (acc & (g.yhat == 1) & (g.y == 1)).sum(); fpa = (acc & (g.yhat == 1) & (g.y == 0)).sum()
        tpd = (~acc & (g.y == 1)).sum(); nd = (~acc).sum()
        for c in COSTS: r[f"NB_tiers_r{c}"] = (tpa + tpd) / n - fpa / n * w - c * nd / n
        rows.append(r)
DC = pd.DataFrame(rows); DC.to_csv(OUT / "ext2d_decision_curve.csv", index=False)
u = DC[DC.Model == "UA-PCOSNet"]
print("2D tier NB (r=0.05) > treat-all and treat-none at every threshold, per view:",
      u.assign(ok=u["NB_tiers_r0.05"] > u[["NB_treat_all", "NB_treat_none"]].max(axis=1)).groupby("view").ok.all().to_dict())
print(DC[(DC.view == "clean") & DC.threshold.isin([0.2, 0.3, 0.5])].pivot_table(index="threshold", columns="Model", values="NB_model").round(3).to_string())

rows = []
g = D[D.Model == "UA-PCOSNet"]
for v, h in g.groupby("view", sort=False):
    acc = h[h.tier == "Accept"]; dfr = h[h.tier != "Accept"]
    rows.append(dict(view=v, reason="(accepted)", n=len(acc), err=acc.wrong.mean(),
                     deferred_with_reason=(dfr.reasons != "").mean() if len(dfr) else np.nan))
    ex = dfr.reasons.str.split("; ").explode()
    ex = ex.str.replace(r"image quality: .*", "image quality", regex=True)
    for rsn in sorted(set(ex.dropna())):
        hh = dfr[dfr.reasons.str.contains(rsn if rsn != "image quality" else "image quality", regex=False)]
        rows.append(dict(view=v, reason=rsn, n=len(hh), err=hh.wrong.mean()))
RB = pd.DataFrame(rows); RB.to_csv(OUT / "ext3b_reasons.csv", index=False)
print("=== 3B UA-PCOSNet"); print(RB.round(3).to_string(index=False))
