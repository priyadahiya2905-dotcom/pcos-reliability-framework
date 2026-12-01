"""Minor 8: logistic (Platt) recalibration with an intercept versus temperature scaling; ECE on complete test data."""
import pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from common import *
from cp_utils import fit_T
sig = lambda z: 1 / (1 + np.exp(-z)); lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
X, imp, y, _ = data(); R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = dict(R["preds"]); P.update(pickle.load(open(f"{RESULTS}/preds_aug.pkl", "rb"))["preds"])
def raw(m, k, s):
    v = P[(m, k, s)]; return lg(sig(v["logit"]).mean(0)) if isinstance(v, dict) else lg(v)
rows = []
for m in ["RASG-Net (ensemble)", "Random forest (augmented)", "XGBoost (augmented)"]:
    for f in R["folds"]:
        k = f["k"]; yc, yt = y[f["cal"]], y[f["te"]]; zc, zt = raw(m, k, "cal"), raw(m, k, "complete")
        T = fit_T(zc, yc); pl = LogisticRegression(C=1e6).fit(zc[:, None], yc)
        rows.append(dict(Model=m, fold=k, ECE_temperature=ece(yt, sig(zt / T)), ECE_platt=ece(yt, pl.predict_proba(zt[:, None])[:, 1])))
D = pd.DataFrame(rows).groupby("Model").mean(numeric_only=True).drop(columns="fold"); print(RESULTS); print(D.round(3))
D.to_csv(f"{RESULTS}/rev_recalibration.csv")
