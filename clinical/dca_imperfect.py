"""Decision curves with an imperfect confirmatory pathway, and referral workload (revision analysis, Major 6).
Accepted cases are treated by their predicted label; referred/abstained cases receive a confirmatory work-up with
sensitivity Se and specificity Sp, costing r true-positive units per referred case. Compared with treat-all, treat-none
and the model alone (treat if p >= threshold). usage: PCOS_SETTING=... python dca_imperfect.py"""
import numpy as np, pandas as pd
from common import RESULTS
D = pd.read_csv(f"{RESULTS}/ext_clinical_per_patient.csv"); D = D[D.Model == "RASG-Net (ensemble)"]
TH = np.round(np.arange(0.10, 0.51, 0.05), 2); rows = []
for scen, g in D.groupby("scenario"):
    n = len(g); y = g.y.to_numpy(); p = g.p.to_numpy(); acc = (g.tier == "Accept").to_numpy(); yh = g.yhat.to_numpy()
    for Se in (1.0, 0.9, 0.8):
        for Sp in (1.0, 0.9, 0.8):
            for r in (0.05, 0.10, 0.20):
                for t in TH:
                    w = t / (1 - t)
                    tp = ((acc & (yh == 1) & (y == 1)).sum() + Se * (~acc & (y == 1)).sum()) / n
                    fp = ((acc & (yh == 1) & (y == 0)).sum() + (1 - Sp) * (~acc & (y == 0)).sum()) / n
                    nb_t = tp - fp * w - r * (~acc).mean()
                    nb_all = y.mean() - (1 - y.mean()) * w
                    nb_m = ((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * w
                    rows.append(dict(scenario=scen, Se=Se, Sp=Sp, r=r, t=t, NB_tiers=nb_t, NB_all=nb_all, NB_none=0.0, NB_model=nb_m,
                                     referred_per_100=100 * (~acc).mean()))
O = pd.DataFrame(rows); O.to_csv(f"{RESULTS}/dca_imperfect.csv", index=False)
O["beats_all_none"] = (O.NB_tiers > O[["NB_all", "NB_none"]].max(1))
O["beats_model"] = O.NB_tiers > O.NB_model
S = O.groupby(["scenario", "Se", "Sp", "r"]).agg(share_t_beats_all_none=("beats_all_none", "mean"), share_t_beats_model=("beats_model", "mean"),
                                                  referred_per_100=("referred_per_100", "first")).reset_index()
S.to_csv(f"{RESULTS}/dca_imperfect_summary.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 400); print(S.round(2).to_string(index=False))
