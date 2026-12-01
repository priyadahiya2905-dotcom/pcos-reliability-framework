"""E3 clinical: per-patient source-level explanation faithfulness margin and its relation to the reliability tier
(ADDENDUM 3). Same models, attributions (repeat 0) and deletion protocol as explain.py, but kept per patient.
usage: PCOS_SETTING=full python ext_e3_faithfulness_clin.py"""
import pickle
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from common import *
import rasg

X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); F = R["folds"][:N_SPLITS]
A = np.load(f"{RESULTS}/attributions_repeat0.npz"); PHI = dict(zip(A["idx"], A["phi"]))
sig = lambda z: 1 / (1 + np.exp(-z)); rng = np.random.default_rng(11); N_RAND = 5


def recompute_R(M, R):
    R = R.copy()
    for s, idx in enumerate(SRC_IDX):
        a = M[:, idx].sum(1) / len(idx); R[:, s, 0] = a; R[:, s, 1] *= (a > 0); R[:, s, 2] *= (a > 0)
    return R


def make_f(members, c):
    ps = [{k: jnp.asarray(v) for k, v in m.items()} for m in members]
    return jax.jit(lambda V, M, R: jnp.mean(jnp.stack([rasg.forward(p, V, M, R, c["gate"], tuple(c["signals"]), c["fusion"], c["depth"])[0] for p in ps]), 0))


def deletion_per_patient(f, V, M, R, order, steps=3):
    base = np.asarray(f(V, M, R)); pred = base >= 0
    conf = lambda z: np.where(pred, sig(z), 1 - sig(z)); curve = [conf(base)]; Mc = M.copy()
    for t in range(steps):
        for i in range(len(V)): Mc[i, SRC_IDX[order[i][t]]] = 0
        curve.append(conf(np.asarray(f(V, Mc, recompute_R(Mc, R)))))
    return np.trapezoid(np.array(curve), dx=1 / steps, axis=0)


rows = []
for f_ in F:
    S = pickle.load(open(f"{RESULTS}/rasg_fold{f_['k']}.pkl", "rb")); sc = Scaler(); sc.med, sc.scale = S["med"], S["scale"]
    te = f_["te"]; V, M, Rr = encode(X.iloc[te], imp.iloc[te], sc); f = make_f(S["members"], S["cfg"])
    phi = np.stack([PHI[i] for i in te])
    a_sh = deletion_per_patient(f, V, M, Rr, np.argsort(-np.abs(phi), 1))
    a_rd = np.mean([deletion_per_patient(f, V, M, Rr, np.array([rng.permutation(NSRC) for _ in te])) for _ in range(N_RAND)], 0)
    rows += [dict(patient=int(i), margin=float(r - s)) for i, s, r in zip(te, a_sh, a_rd)]
    print("fold", f_["k"], flush=True)
E = pd.DataFrame(rows)
T = pd.read_csv(f"{RESULTS}/patient_tiers_repeat0.csv"); T = T[T.scenario == "complete"].set_index("patient")
E["tier"] = T.tier.reindex(E.patient).to_numpy(); E["deferred"] = E.tier != "Accept"
acc, dfr = E[~E.deferred].margin, E[E.deferred].margin
r = dict(track="clinical", label=RESULTS, n=len(E), share_margin_pos=(E.margin > 0).mean(), median_margin=E.margin.median(),
         n_accept=len(acc), median_accept=acc.median(), n_deferred=len(dfr), median_deferred=dfr.median(),
         share_pos_accept=(acc > 0).mean(), share_pos_deferred=(dfr > 0).mean())
r["C1"] = r["share_margin_pos"] >= .6; r["C2"] = r["median_accept"] >= r["median_deferred"]
print(pd.Series(r).to_string()); E.to_csv(f"{RESULTS}/ext_e3_faithfulness_per_patient.csv", index=False)
pd.DataFrame([r]).to_csv(f"{RESULTS}/ext_e3_faithfulness.csv", index=False)
