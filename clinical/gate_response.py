"""Gap 1 check: does RASG-Net's gate down-weight the source that is corrupted FOR THAT PATIENT?

For each corruption scenario the perturbed test sets are regenerated with exactly the seeds used in run_main.py
(rng = default_rng(10_000 * fold + scenario index)), so we know which source was corrupted for which patient.
For those patients we compare the gate weight of the corrupted source with its weight for the same patients on
complete data (ensemble-mean gate weights, saved in preds.pkl).
usage: PCOS_SETTING=full python gate_response.py
"""
import pickle, numpy as np, pandas as pd
from common import *

SN = list(SOURCES.keys())
X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb")); P = R["preds"]; SC = scenario_list(); names = [n for n, _ in SC]
MAIN = "RASG-Net (ensemble)"
rows = []
for scen in ["per-patient unreliable source", "per-patient lab error (S3)", "noisy S3 (1 SD)", "noisy S5 (2 SD)"]:
    if scen not in names: continue
    si = names.index(scen); cfg = SC[si][1]
    for f in R["folds"]:
        k = f["k"]; Xt, It = X.iloc[f["te"]], imp.iloc[f["te"]]
        Xs, Is, noise = apply_scenario(Xt, It, cfg, np.random.default_rng(10_000 * k + si))
        w = P[(MAIN, k, scen)]["w"].mean(0); wc = P[(MAIN, k, "complete")]["w"].mean(0)
        for s in range(len(SN)):
            cols = SRC_IDX[s]; hit = np.zeros(len(Xt), bool)
            if noise is not None: hit |= (np.abs(noise[:, cols]) > 0).any(1)
            a = Xt.iloc[:, cols].to_numpy(float); b = Xs.iloc[:, cols].to_numpy(float)
            hit |= ((a != b) & ~np.isnan(a) & ~np.isnan(b)).any(1)
            if hit.any():
                rows.append(dict(scenario=scen, source=SN[s], fold=k, n=int(hit.sum()),
                                 weight_complete=wc[hit, s].mean(), weight_corrupted=w[hit, s].mean()))
D = pd.DataFrame(rows)
T = D.groupby(["scenario", "source"]).agg(patients=("n", "sum"), weight_complete=("weight_complete", "mean"),
                                           weight_corrupted=("weight_corrupted", "mean"))
T["relative_change"] = T.weight_corrupted / T.weight_complete - 1
# share of folds in which the weight fell
T["folds_with_decrease"] = D.assign(dec=D.weight_corrupted < D.weight_complete).groupby(["scenario", "source"]).dec.mean()
T.to_csv(f"{RESULTS}/table_gate_response.csv")
pd.set_option("display.width", 200); print(T.round(3).to_string())
