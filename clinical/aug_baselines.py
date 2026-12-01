"""Baselines retrained with the same reliability-aware augmentation as RASG-Net (reviewer Major 1).

Each fit fold is expanded to 1 clean copy + 4 augmented copies of every patient. An augmented copy has
  - source dropout: each source removed with probability 0.3 (never all sources),
  - cell dropout: each remaining value removed with probability 0.3,
  - corruption with probability 0.5: one random source gets Gaussian noise of SD U(0.5, 2.5) (robust-scaled units)
    on continuous features and 30% flips on binary features,
exactly the augmentation RASG-Net sees during training (rasg.py). Missing values are then median-imputed with missing
indicators as before. Hyper-parameters are chosen by 3-fold CV grouped by patient inside the fit rows. Calibration and
test rows, folds and test scenarios (same random seeds) are identical to run_main.py.
usage: PCOS_SETTING=full [PCOS_SEED=7] python aug_baselines.py
"""
import pickle, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import *
from run_main import GRIDS, grid_iter
warnings.filterwarnings("ignore")

N_AUG = 4
MODELS = ["Random forest", "CatBoost", "XGBoost", "Logistic regression", "MLP (early fusion)"]


def augment(X, sc, rng):
    """Return augmented copy of X (DataFrame, raw units)."""
    Xa = X.to_numpy(float).copy()
    n = len(Xa)
    keep = rng.random((n, NSRC)) > 0.3
    keep[keep.sum(1) == 0] = True
    for s, idx in enumerate(SRC_IDX):
        Xa[np.ix_(~keep[:, s], idx)] = np.nan
    Xa[rng.random(Xa.shape) < 0.3] = np.nan
    hit = rng.random(n) < 0.5
    which = rng.integers(0, NSRC, n)
    sd = rng.uniform(0.5, 2.5, n)
    for i in np.where(hit)[0]:
        for j in SRC_IDX[which[i]]:
            if np.isnan(Xa[i, j]):
                continue
            if IS_BIN[j]:
                if rng.random() < 0.3:
                    Xa[i, j] = 1 - Xa[i, j]
            else:
                Xa[i, j] += rng.normal(0, sd[i]) * sc.scale[j]
    return pd.DataFrame(Xa, columns=X.columns, index=X.index)


def expand(X, y, sc, seed):
    rng = np.random.default_rng(seed)
    parts, ys, gs = [X], [y], [np.arange(len(y))]
    for _ in range(N_AUG):
        parts.append(augment(X, sc, rng)); ys.append(y); gs.append(np.arange(len(y)))
    return pd.concat(parts, ignore_index=True), np.concatenate(ys), np.concatenate(gs)


def tune(make, grid, X, y, g, seed, extra=None):
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    best, best_auc = None, -1
    for p in grid_iter(grid):
        aucs = []
        for a, b in cv.split(X, y, g):
            m = make(**p, **(extra or {})).fit(X.iloc[a], y[a])
            aucs.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = p, np.mean(aucs)
    return make(**best, **(extra or {})).fit(X, y), best


def main():
    X, imp, y, audit = data()
    F = folds(y)
    SC = scenario_list()
    P, params = {}, {}
    t0 = time.time()
    for f in F:
        k = f["k"]
        Xf, Xc, Xt = X.iloc[f["fit"]], X.iloc[f["cal"]], X.iloc[f["te"]]
        It = imp.iloc[f["te"]]
        yf = y[f["fit"]]
        sc = Scaler().fit(Xf)
        tests = []
        for si, (name, cfg) in enumerate(SC):
            rng = np.random.default_rng(10_000 * k + si)
            Xs, Is, noise = apply_scenario(Xt, It, cfg, rng)
            Xs_raw = Xs if noise is None else Xs + np.nan_to_num(noise) * sc.scale
            tests.append((name, Xs_raw))
        XA, yA, gA = expand(Xf.reset_index(drop=True), yf, sc, 500 + k)
        pw = float((yf == 0).sum() / (yf == 1).sum())
        for bn in MODELS:
            make, grid = GRIDS[bn]
            extra = dict(pw=pw) if bn == "XGBoost" else None
            mdl, bp = tune(make, grid, XA, yA, gA, k, extra)
            key = bn + " (augmented)"
            params[(key, k)] = bp
            P[(key, k, "cal")] = mdl.predict_proba(Xc)[:, 1]
            for name, Xs_raw in tests:
                P[(key, k, name)] = mdl.predict_proba(Xs_raw)[:, 1]
        print(f"fold {k+1}/{len(F)} done {time.time()-t0:.0f}s", flush=True)
    with open(f"{RESULTS}/preds_aug.pkl", "wb") as fh:
        pickle.dump(dict(preds=P, params=params), fh)


if __name__ == "__main__":
    main()
