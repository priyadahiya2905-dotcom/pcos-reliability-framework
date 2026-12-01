"""Certified Accept rule and model-agnostic reliability-conditional calibration, clinical track (revision analysis).

For RASG-Net and the augmented random forest and XGBoost (refitted with their tuned hyper-parameters, identical to
aug_baselines.py), repeat-0 folds (every patient tested once):

 * Missed-case control (conformal risk control, target FNR 5%): a case may be cleared as negative only if p < lambda.
   standard  = lambda from complete calibration data;
   reliability-conditional (RC) = lambda from the calibration patients re-scored with the test patient's own
   missingness pattern (CP-MDA-Exact), as in ext_rcc_clinical.py.
 * Certified Accept (Learn-then-Test, fixed-sequence testing): a case is accepted automatically if its confidence
   u = max(p, 1 - p) >= tau, and, when predicted negative, also p < lambda. tau is the most lenient value on a grid
   (1.00, 0.99, ..., 0.50, tested in that order) for which the binomial test rejects
        H0(tau): P(u >= tau and wrong) > eps
   (certified WITHOUT the lambda restriction, so lambda, which is estimated from the same calibration data, does not enter
   the test; applying lambda afterwards only removes accepted cases, so the certified bound still holds)
   at level delta, stopping at the first non-rejection. Fixed-sequence testing controls the family-wise error, so with
   probability >= 1 - delta the chosen rule makes at most eps wrong automatic decisions per patient seen
   (exchangeable data; for the RC version, data missing independently of the label, as for CP-MDA).
   Everything not accepted is referred.
usage: PCOS_SETTING=screening|full python certified_accept_clinical.py
"""
import pickle, time
import numpy as np, pandas as pd
from scipy.stats import binom
from common import *
import rasg
from run_main import GRIDS
from aug_baselines import expand

sig = lambda z: 1 / (1 + np.exp(-z))
EPS, DELTA, TARGET = 0.05, 0.05, 0.05
GRID = np.round(np.arange(1.0, 0.495, -0.01), 2)
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = R["preds"]
PARAMS = pickle.load(open(f"{RESULTS}/preds_aug.pkl", "rb"))["params"]
SC = scenario_list(); names = [n for n, _ in SC]
SCEN = [s for s in ["complete", "MCAR 30%", "MCAR 50%", "clinic-driven missingness", "no S3+S5 (first visit)", "no S3"] if s in names]
BASE = ["Random forest", "XGBoost"]


def crc_lambda(pp, yy, alpha=TARGET):
    """Rows of pp: one calibration pool per row. Returns lambda per row."""
    pp = np.atleast_2d(pp); s = np.sort(pp[:, yy == 1], axis=1); n1 = s.shape[1]; j = int(np.floor(alpha * (n1 + 1) - 1))
    return np.zeros(len(pp)) if j < 0 else (s[:, j] if j < n1 else np.ones(len(pp)))


def ltt_tau(pp, yy, lam, eps=EPS, delta=DELTA):
    """Fixed-sequence Learn-then-Test over GRID. pp: (m, n) calibration pools, lam: (m,). Returns tau per row (inf = none)."""
    pp = np.atleast_2d(pp); m, n = pp.shape
    tau = np.full(m, np.inf); alive = np.ones(m, bool)
    u = np.maximum(pp, 1 - pp); pred = (pp >= .5).astype(int)
    for t in GRID:
        acc = (u >= t) & ((pred == 1) | (pp < lam[:, None]))
        k = (acc & (pred != yy[None, :])).sum(1)
        ok = binom.cdf(k, n, eps) <= delta
        tau[alive & ok] = t; alive &= ok
        if not alive.any(): break
    return tau


def decide(p, tau, lam):
    u = np.maximum(p, 1 - p); pred = (p >= .5).astype(int)
    acc = (u >= tau) & ((pred == 1) | (p < lam)); return acc, pred


def models_for_fold(f):
    """Yield (name, predict_fn(DataFrame X, DataFrame implaus) -> p, p_cal)."""
    k = f["k"]; S = pickle.load(open(f"{RESULTS}/rasg_fold{k}.pkl", "rb"))
    sc = Scaler(); sc.med, sc.scale = S["med"], S["scale"]
    fr = lambda Xm, Im: sig(rasg.predict_ensemble(S["members"], S["cfg"], *encode(Xm, Im, sc))["logit"]).mean(0)
    yield "RASG-Net", fr, sc
    Xf, yf = X.iloc[f["fit"]], y[f["fit"]]; scf = Scaler().fit(Xf)
    XA, yA, _ = expand(Xf.reset_index(drop=True), yf, scf, 500 + k)
    pw = float((yf == 0).sum() / (yf == 1).sum())
    for b in BASE:
        make, _ = GRIDS[b]; extra = dict(pw=pw) if b == "XGBoost" else {}
        mdl = make(**PARAMS[(b + " (augmented)", k)], **extra).fit(XA, yA)
        yield b + ", augmented", (lambda Xm, Im, mdl=mdl: mdl.predict_proba(Xm)[:, 1]), scf


rows = []; t0 = time.time()
for f in R["folds"][:N_SPLITS]:
    k = f["k"]
    Xc, Ic, yc = X.iloc[f["cal"]], imp.iloc[f["cal"]], y[f["cal"]]
    Xt, It, yt = X.iloc[f["te"]], imp.iloc[f["te"]], y[f["te"]]
    nc = len(Xc)
    for mname, pred_fn, sc in models_for_fold(f):
        pc = pred_fn(Xc, Ic); lam_s = crc_lambda(pc, yc)[0]; INF1 = np.array([np.inf])
        tau_s = ltt_tau(pc, yc, INF1)[0]; tau_s10 = ltt_tau(pc, yc, INF1, eps=0.10)[0]
        for scen in SCEN:
            si = names.index(scen)
            Xs, Is, noise = apply_scenario(Xt, It, SC[si][1], np.random.default_rng(10_000 * k + si))
            pt = pred_fn(Xs, Is)
            miss = Xs.isna().to_numpy()
            Xm = pd.concat([Xc] * len(Xs), ignore_index=True).mask(np.repeat(miss, nc, axis=0))
            Im = pd.concat([Ic] * len(Xs), ignore_index=True).mask(np.repeat(miss, nc, axis=0), False).astype(bool)
            pm = pred_fn(Xm, Im).reshape(len(Xs), nc)
            lam_r = crc_lambda(pm, yc); INF = np.full(len(pm), np.inf)
            tau_r = ltt_tau(pm, yc, INF); tau_r10 = ltt_tau(pm, yc, INF, eps=0.10)
            for rule, tau, lam in [("standard", np.full(len(pt), tau_s), np.full(len(pt), lam_s)),
                                   ("reliability-conditional", tau_r, lam_r),
                                   ("standard, eps 0.10", np.full(len(pt), tau_s10), np.full(len(pt), lam_s)),
                                   ("reliability-conditional, eps 0.10", tau_r10, lam_r)]:
                acc, pred = decide(pt, tau, lam)
                for i in range(len(pt)):
                    rows.append(dict(fold=k, model=mname, scenario=scen, rule=rule, y=int(yt[i]), n_missing=int(miss[i].sum()),
                                     accepted=bool(acc[i]), wrong=bool(acc[i] and pred[i] != yt[i]),
                                     cleared=bool(pt[i] < lam[i]), cleared_accepted=bool(acc[i] and pred[i] == 0)))
            print(f"fold {k} {mname} {scen}: {time.time() - t0:.0f}s", flush=True)

D = pd.DataFrame(rows); D.to_csv(f"{RESULTS}/certified_accept_per_patient.csv.gz", index=False)


def summ(g):
    pos = g.y == 1
    fold_risk = g.groupby("fold").apply(lambda h: h.wrong.mean(), include_groups=False)
    return pd.Series(dict(n=len(g), accepted=g.accepted.mean(), error_accepted=g.wrong.sum() / max(g.accepted.sum(), 1),
                          wrong_per_100=100 * g.wrong.mean(), folds_within_eps=(fold_risk <= (0.10 if "0.10" in g.name[2] else EPS)).mean(),
                          missed_PCOS=(g.cleared_accepted & pos).sum() / max(pos.sum(), 1),
                          missed_PCOS_clearing=(g.cleared & pos).sum() / max(pos.sum(), 1),
                          referred=1 - g.accepted.mean()))


O = D.groupby(["model", "scenario", "rule"], sort=False).apply(summ, include_groups=False)
O.to_csv(f"{RESULTS}/certified_accept_summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); print(O.round(3).to_string())
