"""Shared encoding, folds, scenarios and metrics for the clinical track."""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             balanced_accuracy_score, matthews_corrcoef,
                             brier_score_loss, recall_score)
from prep import FEATURES, SOURCES, SRC_OF, BINARY, load

import os
N_SPLITS, N_REPEATS = 5, 3
SEED = int(os.environ.get('PCOS_SEED', 2026))   # 2026 = original run; another value = confirmation run
import os
RESULTS = f"results_{os.environ.get('PCOS_SETTING', 'full')}" + (f"_confirm{SEED}" if SEED != 2026 else "") + ("_nocycle" if os.environ.get("PCOS_NOCYCLE") == "1" else "")
os.makedirs(RESULTS, exist_ok=True)
CAL_FRAC = 0.30          # share of each outer-train fold held out for calibration/conformal
SRC_IDX = [[FEATURES.index(f) for f in cols] for cols in SOURCES.values()]
NSRC = len(SRC_IDX)
MAXF = max(len(s) for s in SRC_IDX)
IS_BIN = np.array([f in BINARY for f in FEATURES])


def folds(y):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    out = []
    for k, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        fit, cal = train_test_split(tr, test_size=CAL_FRAC, stratify=y[tr],
                                    random_state=SEED + k)
        out.append(dict(k=k, rep=k // N_SPLITS, fit=fit, cal=cal, te=te, tr=tr))
    return out


class Scaler:
    """Robust scaling (median / IQR) fit on training rows only; binaries untouched."""
    def fit(self, X):
        Xv = X.to_numpy(float)
        self.med = np.nanmedian(Xv, 0)
        q75, q25 = np.nanpercentile(Xv, 75, 0), np.nanpercentile(Xv, 25, 0)
        iqr = q75 - q25
        sd = np.nanstd(Xv, 0)
        self.scale = np.where(iqr > 0, iqr / 1.349, np.where(sd > 0, sd, 1.0))
        self.med[IS_BIN] = 0.0
        self.scale[IS_BIN] = 1.0
        return self

    def z(self, X):
        Xv = X.to_numpy(float) if isinstance(X, pd.DataFrame) else X
        return (Xv - self.med) / self.scale


def encode(X, implaus, sc, extra_noise=None):
    """Arrays for the source-gated network.

    V: scaled values, 0 where missing   [N, F]
    M: 1 if recorded and plausible      [N, F]
    R: reliability signals per source   [N, S, 3] = availability, plausibility, density
    """
    Z = sc.z(X)
    if extra_noise is not None:
        Z = Z + extra_noise
    M = (~np.isnan(Z)).astype(np.float32)
    V = np.nan_to_num(np.clip(Z, -8, 8)).astype(np.float32)
    imp = implaus.to_numpy(bool) if isinstance(implaus, pd.DataFrame) else implaus
    R = np.zeros((len(V), NSRC, 3), np.float32)
    for s, idx in enumerate(SRC_IDX):
        idx = np.array(idx)
        present = M[:, idx].sum(1)
        flagged = imp[:, idx].sum(1)
        R[:, s, 0] = present / len(idx)
        R[:, s, 1] = np.where(present + flagged > 0,
                              present / np.maximum(present + flagged, 1), 0.0)
        cont = idx[~IS_BIN[idx]]
        if len(cont):
            z2 = np.minimum(V[:, cont] ** 2, 25.0) * M[:, cont]
            n = M[:, cont].sum(1)
            R[:, s, 2] = np.log1p(np.where(n > 0, z2.sum(1) / np.maximum(n, 1), 0.0))
    return V, M, R


# ---------------- test-time scenarios (Gap 1 robustness) -------------------
def scenario_list():
    S = [n.split()[0] for n in SOURCES]
    sc = [("complete", {})]
    for p in (0.1, 0.3, 0.5):
        sc.append((f"MCAR {int(p*100)}%", dict(mcar=p)))
    for s, name in enumerate(S):
        sc.append((f"no {name}", dict(drop=[s])))
    if "S5" in S:
        sc.append(("no S3+S5 (first visit)", dict(drop=[S.index("S3"), S.index("S5")])))
    # realistic, clinic-driven missingness (missing at random given symptoms)
    sc.append(("clinic-driven missingness", dict(clinic=True)))
    # per-patient source reliability (a different source is unreliable for different patients)
    sc.append(("per-patient unreliable source", dict(perpatient=0.5)))
    sc.append(("per-patient lab error (S3)", dict(laberr=2.5)))
    sc.append(("noisy S3 (1 SD)", dict(noise=[S.index("S3")], sd=1.0)))
    if "S5" in S:
        sc.append(("noisy S5 (2 SD)", dict(noise=[S.index("S5")], sd=2.0)))
    return sc


def apply_scenario(X, implaus, cfg, rng):
    """Return perturbed (X, implaus, noise_in_scaled_units). Binary flips are applied to X directly."""
    X = X.copy()
    implaus = implaus.copy()
    noise = None
    n = len(X)
    S = [s.split()[0] for s in SOURCES]
    cols_of = lambda s: [FEATURES[i] for i in SRC_IDX[s]]
    if "mcar" in cfg:
        mask = rng.random(X.shape) < cfg["mcar"]
        X = X.mask(mask)
        implaus = implaus & ~mask
    if "drop" in cfg:
        for s in cfg["drop"]:
            X[cols_of(s)] = np.nan
            implaus[cols_of(s)] = False
    if cfg.get("clinic"):
        # low suspicion = regular cycle and no hyperandrogenic sign recorded
        s2 = [c for c in cols_of(S.index("S2"))]
        cyc = X["Cycle irregular"] if "Cycle irregular" in X else pd.Series(0, index=X.index)
        low = (cyc.fillna(0) == 0) & (X[s2].fillna(0).sum(1) == 0)
        p3 = np.where(low, 0.7, 0.2)                       # hormone panel often not ordered
        miss3 = rng.random(n) < p3
        X.loc[miss3, cols_of(S.index("S3"))] = np.nan
        amh = (~miss3) & (rng.random(n) < 0.4)             # AMH is expensive: often absent
        X.loc[amh, "AMH(ng/mL)"] = np.nan
        if "S5" in S:
            p5 = np.where(low, 0.5, 0.1)                   # scan deferred for low suspicion
            X.loc[rng.random(n) < p5, cols_of(S.index("S5"))] = np.nan
        implaus = implaus & X.notna()
    if "perpatient" in cfg or "laberr" in cfg or "noise" in cfg:
        noise = np.zeros(X.shape)
    if "perpatient" in cfg:
        hit = rng.random(n) < cfg["perpatient"]
        which = rng.integers(0, len(S), n)
        for i in np.where(hit)[0]:
            for j in SRC_IDX[which[i]]:
                if IS_BIN[j]:
                    if rng.random() < 0.3 and not np.isnan(X.iat[i, j]):
                        X.iat[i, j] = 1 - X.iat[i, j]
                else:
                    noise[i, j] = rng.normal(0, 2.0)
    if "laberr" in cfg:
        sd = rng.uniform(0, cfg["laberr"], n)
        for j in SRC_IDX[S.index("S3")]:
            noise[:, j] += rng.normal(0, 1, n) * sd
    if "noise" in cfg:
        for s in cfg["noise"]:
            idx = [i for i in SRC_IDX[s] if not IS_BIN[i]]
            noise[:, idx] += rng.normal(0, cfg["sd"], (n, len(idx)))
    return X, implaus, noise


# ---------------- metrics ----------------------------------------------------
def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def disc_metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                Sens=recall_score(y, yh), Spec=recall_score(1 - y, 1 - yh),
                F1=f1_score(y, yh), BalAcc=balanced_accuracy_score(y, yh),
                MCC=matthews_corrcoef(y, yh), Brier=brier_score_loss(y, p),
                ECE=ece(y, p))


def data():
    X, implaus, y, audit = load()
    return X, implaus, y, audit
