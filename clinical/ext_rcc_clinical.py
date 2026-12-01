"""Reliability-conditional conformal prediction (RCC), clinical half: missingness = reliability.
Pre-registered in gap_ext/PREREGISTERED_extensions.md (addendum).

For every test patient i, the calibration patients are masked with i's missingness pattern and re-scored (CP-MDA-Exact).
From these masked calibration scores we take (a) the Mondrian conformal thresholds (alpha 0.10) and (b) the conformal-
risk-control threshold lambda_i for the missed-PCOS rate (target 0.05). Standard = the same from complete calibration data.
A patient is cleared as non-PCOS if p < lambda and the v3 rules (disagreement, < 3 sources, empty set) do not defer them.
usage: PCOS_SETTING=full [PCOS_SEED=7] python ext_rcc_clinical.py
"""
import pickle, time
import numpy as np, pandas as pd
from common import *
import rasg
from cp_utils import conformal_q, pred_sets, ALPHA

sig = lambda z: 1 / (1 + np.exp(-z))
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = R["preds"]
SC = scenario_list(); names = [n for n, _ in SC]
SCEN = [s for s in ["complete", "MCAR 30%", "MCAR 50%", "clinic-driven missingness", "no S3+S5 (first visit)", "no S3"] if s in names]
MAIN, TARGET, MIN_SOURCES = "RASG-Net (ensemble)", 0.05, 3


def crc_lambda(p_pos, alpha=TARGET):
    s = np.sort(p_pos); n1 = len(s); j = int(np.floor(alpha * (n1 + 1) - 1))
    return 0.0 if j < 0 else (s[j] if j < n1 else 1.0)


rows = []; t0 = time.time()
for f in R["folds"][:N_SPLITS]:
    k = f["k"]; S = pickle.load(open(f"{RESULTS}/rasg_fold{k}.pkl", "rb"))
    sc = Scaler(); sc.med, sc.scale = S["med"], S["scale"]
    Xc, Ic, yc = X.iloc[f["cal"]], imp.iloc[f["cal"]], y[f["cal"]]
    Xt, It, yt = X.iloc[f["te"]], imp.iloc[f["te"]], y[f["te"]]
    oc = P[(MAIN, k, "cal")]; pcal = sig(oc["logit"]).mean(0); sdc = sig(oc["logit"]).std(0)
    t_ref = np.quantile(sdc, .9)
    q_std = conformal_q(pcal, yc, ALPHA); lam_std = crc_lambda(pcal[yc == 1])
    nc = len(Xc)
    for scen in SCEN:
        si = names.index(scen)
        Xs, Is, noise = apply_scenario(Xt, It, SC[si][1], np.random.default_rng(10_000 * k + si))
        o = P[(MAIN, k, scen)]; pt = sig(o["logit"]).mean(0); sdt = sig(o["logit"]).std(0); nsrc = o["m"].sum(1)
        miss = Xs.isna().to_numpy()
        Xm = pd.concat([Xc] * len(Xs), ignore_index=True).mask(np.repeat(miss, nc, axis=0))
        Im = pd.concat([Ic] * len(Xs), ignore_index=True).mask(np.repeat(miss, nc, axis=0), False).astype(bool)
        pm = sig(rasg.predict_ensemble(S["members"], S["cfg"], *encode(Xm, Im, sc))["logit"]).mean(0).reshape(len(Xs), nc)
        for i in range(len(Xs)):
            block = (sdt[i] > t_ref) or (nsrc[i] < MIN_SOURCES)
            res = {}
            for name, q, lam in [("std", q_std, lam_std), ("rcc", conformal_q(pm[i], yc, ALPHA), crc_lambda(pm[i][yc == 1]))]:
                i0, i1 = pred_sets(pt[i:i + 1], q); empty = not (i0[0] or i1[0])
                res[f"cleared_{name}"] = bool(pt[i] < lam and not block and not empty)
                res[f"cov_{name}"] = bool(i1[0] if yt[i] == 1 else i0[0])
            rows.append(dict(fold=k, scenario=scen, y=int(yt[i]), n_missing=int(miss[i].sum()), **res))
        print(f"fold {k} {scen}: {time.time() - t0:.0f}s", flush=True)
D = pd.DataFrame(rows); D["stratum"] = pd.cut(D.n_missing, [-1, 0, 10, 20, 99], labels=["0", "1-10", "11-20", ">20"])
D.to_csv(f"{RESULTS}/ext_rcc_clinical_per_patient.csv", index=False)
pos = D[D.y == 1]
T = pos.groupby(["scenario", "stratum"], observed=True).agg(PCOS_patients=("y", "size"), FNR_std=("cleared_std", "mean"),
                                                            FNR_rcc=("cleared_rcc", "mean"))
A_ = D.groupby(["scenario", "stratum"], observed=True).agg(n=("y", "size"), cleared_std=("cleared_std", "mean"),
                                                         cleared_rcc=("cleared_rcc", "mean"), cov_std=("cov_std", "mean"), cov_rcc=("cov_rcc", "mean"))
O = T.join(A_); O.to_csv(f"{RESULTS}/ext_rcc_clinical.csv")
pd.set_option("display.width", 200); print(O.round(3).to_string())
ok = O[O.PCOS_patients >= 30]
print("criterion 1 (RCC FNR <= 0.05 in every stratum with >= 30 PCOS):", bool((ok.FNR_rcc <= .05).all()))
bad = ok[ok.FNR_std > .05]
print("criterion 2 (RCC FNR <= standard where standard > 0.05):", bool((bad.FNR_rcc <= bad.FNR_std).all()) if len(bad) else "no stratum with standard > 0.05")
