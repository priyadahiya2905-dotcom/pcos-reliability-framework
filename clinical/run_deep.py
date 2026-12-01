"""Adds the PyTorch deep tabular baselines (TabNet, FT-Transformer) to an existing v2 run.
Uses exactly the same outer folds, fit/cal split and perturbed test sets (same random seeds)
as run_main.py, then appends the predictions to <RESULTS>/preds.pkl."""
import pickle, time
import numpy as np
from common import *
from run_main import TorchTabular, HAVE_TORCH

assert HAVE_TORCH, "PyTorch is required"
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb"))
P = R["preds"]
SC = scenario_list()
t0 = time.time()
for f in R["folds"]:
    k = f["k"]
    Xf, Xc, Xt, It = X.iloc[f["fit"]], X.iloc[f["cal"]], X.iloc[f["te"]], imp.iloc[f["te"]]
    sc = Scaler().fit(Xf)
    tests = []
    for si, (name, cfg) in enumerate(SC):
        rng = np.random.default_rng(10_000 * k + si)
        Xs, Is, noise = apply_scenario(Xt, It, cfg, rng)
        tests.append((name, Xs if noise is None else Xs + np.nan_to_num(noise) * sc.scale))
    for kind in ("TabNet", "FT-Transformer"):
        m = TorchTabular(kind, k).fit(Xf, y[f["fit"]])
        R["params"][(kind, k)] = m.params
        P[(kind, k, "cal")] = m.predict_proba(Xc)[:, 1]
        for name, Xs in tests:
            P[(kind, k, name)] = m.predict_proba(Xs)[:, 1]
    print(f"fold {k+1}/{len(R['folds'])}  {time.time()-t0:.0f}s", flush=True)
pickle.dump(R, open(f"{RESULTS}/preds.pkl", "wb"))
