"""E2 reliability-gated ensemble integration (pre-registered, ADDENDUM 3).
usage: python ext_e2_gated_ensemble.py <reliability_preds npz> <label>"""
import os
import sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss

NPZ, LAB = sys.argv[1], sys.argv[2]
ROOT = Path(os.environ.get("PCOS_US_WORK", "work/ultrasound"))
os.makedirs("outputs", exist_ok=True)
Z = np.load(NPZ); VIEWS = list(Z["views"])
df = pd.read_csv(ROOT / "results/image_index_with_groups.csv"); y = df[LAB].to_numpy()
Q = np.load(ROOT / "gap2/quality_measures_graded_seed2026.npy")          # same cache as the RCC analysis
LEVEL = {v: 0 if v == "clean" else int(v.split("@")[1]) + 1 for v in VIEWS}
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
feat = lambda L: np.column_stack([L.T, sig(L).std(0)])                    # 5 member logits + member-probability SD

folds = sorted({int(k.split("_")[0][1:]) for k in Z.files if k.startswith("f")})
rows = []
for k in folds:
    ci, ti = Z[f"f{k}_cal_idx"], Z[f"f{k}_te_idx"]
    Xq = np.concatenate([Q[vi, ci] for vi in range(len(VIEWS))]); Lq = np.concatenate([[LEVEL[v]] * len(ci) for v in VIEWS])
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xq, Lq)
    Xc = np.concatenate([feat(Z[f"f{k}_cal_{v}"]) for v in VIEWS]); Yc = np.tile(y[ci], len(VIEWS)); Lh = est.predict(Xq)
    glob = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xc, Yc)
    gate = {L: (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xc[Lh == L], Yc[Lh == L])
                if (Lh == L).sum() > 50 and len(np.unique(Yc[Lh == L])) == 2 else glob) for L in range(4)}
    for vi, v in enumerate(VIEWS):
        Lt = Z[f"f{k}_te_{v}"]; yt = y[ti]; Xt = feat(Lt); lt = est.predict(Q[vi, ti])
        p_eq = sig(Lt).mean(0)
        p_g = np.empty(len(ti))
        for L in range(4):
            m = lt == L
            if m.any(): p_g[m] = gate[L].predict_proba(Xt[m])[:, 1]
        for nm, p in [("equal-weight mean", p_eq), ("reliability-gated", p_g)]:
            rows.append(dict(fold=k, view=v, method=nm, AUROC=roc_auc_score(yt, p), logloss=log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6))))
D = pd.DataFrame(rows); A = D.groupby(["view", "method"], sort=False).mean(numeric_only=True).drop(columns="fold")
pd.set_option("display.width", 200); print(A.round(4).to_string())
A.to_csv(f"outputs/ext_e2_gated_{LAB}.csv")
W = A.AUROC.unstack(); deg = [v for v in VIEWS if v != "clean"]
d_deg = (W.loc[deg, "reliability-gated"] - W.loc[deg, "equal-weight mean"]).mean(); d_cl = W.loc["clean", "reliability-gated"] - W.loc["clean", "equal-weight mean"]
print(f"mean AUROC change over degraded views {d_deg:+.4f} | clean {d_cl:+.4f}")
print("C1 degraded >= +0.005:", d_deg >= .005, "| C2 clean not < -0.005:", d_cl >= -.005)
