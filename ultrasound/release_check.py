"""Is the PCO result a release shortcut? (revision analysis, not pre-specified)

AUROC of UA-PCOSNet within each PCOSGen release (fold means, clip-aware CV), AUROC of release membership alone, and the
effect of the release on the predicted log-odds given the true label (OLS, standard errors clustered by clip).
Reads results/image_index_with_groups.csv and the per-image predictions written by ext_ultrasound.py.
usage: python ultrasound/release_check.py     (working folder from PCOS_US_WORK, default work/ultrasound)
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
import statsmodels.formula.api as smf

ROOT = os.environ.get("PCOS_US_WORK", "work/ultrasound")
idx = pd.read_csv(f"{ROOT}/results/image_index_with_groups.csv")
idx["image"] = np.arange(len(idx)); idx["release"] = (idx.split == "test").astype(int)
sq = ((idx.w == 300) & (idx.h == 300)).astype(int)
print("image size alone identifies the release: AUROC", round(A(idx.release, sq), 3))
rows = []
for run in ["original", "confirm"]:
    for lab in ["pco", "abnormal"]:
        D = pd.read_csv(f"{ROOT}/gap_ext/{run}_{lab}/ext_ultrasound_per_image.csv.gz")
        g = D[(D.view == "clean") & (D.Model == "UA-PCOSNet")].merge(idx[["image", "release", "group"]], on="image")
        r = dict(run=run, label=lab, auc_all=np.mean([A(h.y, h.p) for _, h in g.groupby("fold")]))
        for rel in (0, 1):
            r[f"auc_release{rel}"] = np.mean([A(h.y, h.p) for _, h in g[g.release == rel].groupby("fold") if h.y.nunique() > 1])
            r[f"prev_release{rel}"] = g[g.release == rel].y.mean()
        r["auc_release_as_predictor"] = A(g.y, g.release)
        g = g.assign(lp=np.log(np.clip(g.p, 1e-6, 1 - 1e-6) / np.clip(1 - g.p, 1e-6, 1)))
        f = smf.ols("lp ~ y + release", data=g).fit(cov_type="cluster", cov_kwds={"groups": g.group})
        r.update(release_coef=f.params["release"], lo=f.conf_int().loc["release", 0], hi=f.conf_int().loc["release", 1], p=f.pvalues["release"])
        rows.append(r)
os.makedirs("outputs", exist_ok=True)
O = pd.DataFrame(rows); O.to_csv("outputs/release_check.csv", index=False); print(O.round(3).to_string())
