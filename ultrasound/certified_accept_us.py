"""Certified Accept rule (ultrasound) and leave-one-corruption-type-out evaluation (revision analyses).

Uses reliability_preds_<label>.npz (member logits for calibration and test images at ten quality views) and the cached
image-quality measures. Per fold:
 * temperature scaling on clean calibration images; quality-level estimator and quality-level calibration pools as in
   ext_rcc_ultrasound.py;
 * Certified Accept: in each calibration pool, ONE image per clip is drawn (clips are the exchangeable units); on that
   draw, lambda (conformal risk control, missed-positive target 5%) and tau (Learn-then-Test, fixed sequence over
   1.00, 0.99, ..., 0.50; binomial test of H0: P(accepted and wrong) > eps at delta = 0.05) are computed. A scan is
   accepted if max(p, 1-p) >= tau and, when predicted negative, p < lambda; otherwise referred. Reported metrics are
   clip-weighted on test images and averaged over B = 50 independent draws (each draw is a valid certified rule);
   pools with < 20 positive clips abstain;
 * policies: standard (clean calibration, no gate), standard + fixed quality gate, quality-conditional (level pools);
 * LOCO: the quality estimator, the level pools and the reliability gate (logistic combination of member logits and
   their spread, per estimated level) are fitted on calibration images of clean + two corruption types only, and
   evaluated on the held-out type.
usage: python certified_accept_us.py <reliability_preds npz> <label>
"""
import sys, os
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import binom
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

NPZ, LAB = sys.argv[1], sys.argv[2]
ROOT = Path(os.environ.get("PCOS_US_WORK", "work/ultrasound"))
Z = np.load(NPZ); VIEWS = list(Z["views"])
df = pd.read_csv(ROOT / "results/image_index_with_groups.csv"); y = df[LAB].to_numpy(); G = df.group.to_numpy()
Q = np.load(ROOT / "gap2/quality_measures_graded_seed2026.npy")
LEVEL = {v: 0 if v == "clean" else int(v.split("@")[1]) + 1 for v in VIEWS}
TYPE = {v: v.split("@")[0] for v in VIEWS}
TARGET, DELTA, MIN_POS_CLIPS, B = 0.05, 0.05, 20, 50
GRID = np.round(np.arange(1.0, 0.495, -0.01), 2)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def clipw(g):
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]


def one_per_clip(g, rng):
    perm = rng.permutation(len(g)); _, first = np.unique(g[perm], return_index=True); return perm[first]


def crc_lambda(p, yy):
    s = np.sort(p[yy == 1]); n1 = len(s); j = int(np.floor(TARGET * (n1 + 1) - 1))
    return 0.0 if j < 0 else (s[j] if j < n1 else 1.0)


def ltt_tau(p, yy, lam, eps):
    u = np.maximum(p, 1 - p); pred = (p >= .5).astype(int); tau = np.inf
    for t in GRID:
        acc = (u >= t) & ((pred == 1) | (p < lam)); k = (acc & (pred != yy)).sum()
        if binom.cdf(k, len(p), eps) <= DELTA: tau = t
        else: break
    return tau


def certify(p, yy, g, rng, eps):
    """List of (tau, lambda) over B one-per-clip draws, or None if too few positive clips."""
    if len(np.unique(g[yy == 1])) < MIN_POS_CLIPS: return None
    out = []
    for _ in range(B):
        i = one_per_clip(g, rng); lam = crc_lambda(p[i], yy[i]); out.append((ltt_tau(p[i], yy[i], np.inf, eps), lam))
    return out


rows, gate_rows = [], []
folds = sorted({int(k.split("_")[0][1:]) for k in Z.files if k.startswith("f")})
for k in folds:
    rng = np.random.default_rng(1000 + k)
    ci, ti = Z[f"f{k}_cal_idx"], Z[f"f{k}_te_idx"]
    lc = lambda part, v: lg(sig(Z[f"f{k}_{part}_{v}"]).mean(0))
    T = fit_T(lc("cal", "clean"), y[ci]); cal = lambda part, v: sig(lc(part, v) / T)
    memb = lambda part, v: np.column_stack([Z[f"f{k}_{part}_{v}"].T, sig(Z[f"f{k}_{part}_{v}"]).std(0)])
    lo, hi = np.percentile(Q[0, ci], .5, 0), np.percentile(Q[0, ci], 99.5, 0)
    wte = clipw(G[ti]); yt = y[ti]
    for mode in ["all", "blur", "speckle", "low_gain"]:
        fitv = [v for v in VIEWS if mode == "all" or TYPE[v] != mode]
        testv = VIEWS if mode == "all" else [v for v in VIEWS if TYPE[v] == mode]
        vi_fit = [VIEWS.index(v) for v in fitv]
        Xq = np.concatenate([Q[vi, ci] for vi in vi_fit]); Lq = np.concatenate([[LEVEL[VIEWS[vi]]] * len(ci) for vi in vi_fit])
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xq, Lq); Lhat = est.predict(Xq)
        P_ = np.concatenate([cal("cal", v) for v in fitv]); Y_ = np.tile(y[ci], len(fitv)); G_ = np.tile(G[ci], len(fitv))
        M_ = np.concatenate([memb("cal", v) for v in fitv])
        gates = {}
        for L in range(4):
            m = Lhat == L
            if m.sum() > 50 and len(np.unique(Y_[m])) == 2:
                gates[L] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(M_[m], Y_[m])
        for eps in (0.05, 0.10):
            CER = {L: certify(P_[Lhat == L], Y_[Lhat == L], G_[Lhat == L], rng, eps) if (Lhat == L).sum() else None for L in range(4)}
            STD = certify(cal("cal", "clean"), y[ci], G[ci], rng, eps)
            for v in testv:
                vi = VIEWS.index(v); p = cal("te", v); Lt = est.predict(Q[vi, ti]); gate = ((Q[vi, ti] < lo) | (Q[vi, ti] > hi)).any(1)
                pred = (p >= .5).astype(int); u = np.maximum(p, 1 - p)
                for pol in ["standard", "standard + fixed gate", "quality-conditional"]:
                    acc_d, wr_d, mis_d = [], [], []
                    for b in range(B):
                        if pol == "quality-conditional":
                            tL = np.array([CER[L][b][0] if CER[L] else np.inf for L in range(4)])
                            lL = np.array([CER[L][b][1] if CER[L] else 0.0 for L in range(4)])
                            tau, lam = tL[Lt], lL[Lt]
                        else:
                            tau = np.full(len(ti), STD[b][0] if STD else np.inf); lam = np.full(len(ti), STD[b][1] if STD else 0.0)
                            if pol == "standard + fixed gate": tau = np.where(gate, np.inf, tau)
                        acc = (u >= tau) & ((pred == 1) | (p < lam)); wrong = acc & (pred != yt)
                        acc_d.append((acc * wte).sum() / wte.sum()); wr_d.append((wrong * wte).sum() / wte.sum())
                        pos = yt == 1; mis_d.append(((acc & (pred == 0) & pos) * wte).sum() / (wte * pos).sum())
                    rows.append(dict(fold=k, mode=mode, eps=eps, view=v, level=LEVEL[v], policy=pol, accepted=np.mean(acc_d),
                                     wrong_rate=np.mean(wr_d), error_accepted=np.mean(wr_d) / max(np.mean(acc_d), 1e-9),
                                     missed=np.mean(mis_d), within_eps=np.mean(np.array(wr_d) <= eps)))
        for v in testv:  # reliability gate under LOCO
            vi = VIEWS.index(v); Lt = est.predict(Q[vi, ti]); Mt = memb("te", v); p_eq = sig(Z[f"f{k}_te_{v}"]).mean(0)
            p_g = p_eq.copy()
            for L, gm in gates.items():
                m = Lt == L
                if m.any(): p_g[m] = gm.predict_proba(Mt[m])[:, 1]
            gate_rows.append(dict(fold=k, mode=mode, view=v, AUROC_equal=roc_auc_score(yt, p_eq), AUROC_gated=roc_auc_score(yt, p_g)))
    print("fold", k, "done", flush=True)

D = pd.DataFrame(rows); GR = pd.DataFrame(gate_rows)
out = Path(NPZ).with_name(f"certified_accept_us_{LAB}.csv"); D.to_csv(out, index=False)
GR.to_csv(Path(NPZ).with_name(f"loco_gate_{LAB}.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
A = D.groupby(["mode", "eps", "policy", "view"], sort=False)[["accepted", "wrong_rate", "error_accepted", "missed", "within_eps"]].mean()
print(A.round(3).to_string())
print(GR.groupby(["mode", "view"], sort=False)[["AUROC_equal", "AUROC_gated"]].mean().round(3).to_string())
