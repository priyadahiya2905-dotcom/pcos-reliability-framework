"""Objective 3/4 analysis: discrimination, robustness to unreliable sources,
ablations, gate behaviour and statistical comparison."""
import pickle, json
import numpy as np, pandas as pd
from scipy import stats
from common import disc_metrics, N_SPLITS, N_REPEATS, SOURCES, RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb"))
y, F, SCN, P = R["y"], R["folds"], R["scenarios"], R["preds"]
SRC = [s.split()[0] for s in SOURCES]
SRCN = list(SOURCES)
MAIN = "RASG-Net (ensemble)"
BASE = [b for b in ["Logistic regression", "SVM (RBF)", "Random forest", "XGBoost", "CatBoost",
        "MLP (early fusion)", "Stacked ensemble", "Late fusion (per-source LR)", "TabNet", "FT-Transformer"]
        if (b, 0, "complete") in P]
ABL = ["RASG (single model)", "w/o gate (uniform weights)", "w/o reliability signals", "w/o cross-source consistency", "w/o source dropout", "w/o corruption augmentation", "embedding fusion"]
sig = lambda z: 1 / (1 + np.exp(-z))


def prob(model, k, scn):
    v = P[(model, k, scn)]
    if isinstance(v, dict):
        return sig(v["logit"]).mean(0)
    return v


def per_fold(model, scn, metric="AUROC"):
    return np.array([disc_metrics(y[f["te"]], prob(model, f["k"], scn))[metric] for f in F])


def nb_ttest(a, b, f0=F[0]):
    """Nadeau-Bengio corrected resampled t-test over the 25 outer folds."""
    d = a - b
    J = len(d)
    n_te = len(f0["te"]); n_tr = len(f0["fit"])
    var = d.var(ddof=1) * (1 / J + n_te / n_tr)
    t = d.mean() / np.sqrt(var)
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)


def boot_ci(v, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (B, len(v))).mean(1)
    return np.percentile(m, [2.5, 97.5])


out = {}
# ---------------- Table 1: clean-data discrimination + calibration ---------
rows = []
models = [MAIN] + BASE
allm = {}
for m in models:
    recs = [disc_metrics(y[f["te"]], prob(m, f["k"], "complete")) for f in F]
    df = pd.DataFrame(recs)
    allm[m] = df
    lo, hi = boot_ci(df.AUROC.values)
    row = {"Model": m}
    for c in df.columns:
        row[c] = f"{df[c].mean():.3f} ± {df[c].std():.3f}"
    row["AUROC 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
    rows.append(row)
T1 = pd.DataFrame(rows)
T1.to_csv(f"{RESULTS}/table1_clean_performance.csv", index=False)
print(T1.to_string(index=False))

# ---------------- statistical tests --------------------------------------
st = []
a = allm[MAIN].AUROC.values
for b in BASE:
    d, t, p = nb_ttest(a, allm[b].AUROC.values)
    st.append(dict(Comparison=f"RASG-Net vs {b}", **{"Mean ΔAUROC": round(d, 4), "t": round(t, 2), "p (corrected)": round(p, 4)}))
mat = np.array([allm[m].AUROC.values for m in models]).T      # folds x models
fr = stats.friedmanchisquare(*mat.T)
ranks = pd.DataFrame(-mat).rank(axis=1).mean().values
ST = pd.DataFrame(st)
ST.to_csv(f"{RESULTS}/table2_significance_clean.csv", index=False)
RK = pd.DataFrame({"Model": models, "Mean rank (AUROC, 1 = best)": ranks.round(2)}).sort_values("Mean rank (AUROC, 1 = best)")
RK.to_csv(f"{RESULTS}/table2b_friedman_ranks.csv", index=False)
print(ST.to_string(index=False)); print("Friedman", fr); print(RK.to_string(index=False))
out["friedman"] = dict(stat=float(fr.statistic), p=float(fr.pvalue))

# ---------------- Table 3: robustness under unreliable sources -------------
rob = {}
for m in models:
    rob[m] = {s: per_fold(m, s).mean() for s in SCN}
RB = pd.DataFrame(rob).T[SCN]
RB.to_csv(f"{RESULTS}/table3_robustness_auroc.csv")
print(RB.round(3).to_string())
# significance under the hardest realistic scenario(s)
rs = []
for s in SCN[1:]:
    a = per_fold(MAIN, s)
    for b in BASE:
        d, t, p = nb_ttest(a, per_fold(b, s))
        rs.append(dict(Scenario=s, Baseline=b, dAUROC=round(d, 4), p=round(p, 4)))
pd.DataFrame(rs).to_csv(f"{RESULTS}/table3b_robustness_significance.csv", index=False)

# ---------------- Table 4: ablations -------------------------------------
miss = [s for s in SCN if s.startswith("MCAR") or s.startswith("no ") or s.startswith("clinic")]
noisy = [s for s in SCN if s.startswith("noisy") or s.startswith("per-patient")]
ab = []
for m in [MAIN] + ABL:
    ab.append({"Variant": m,
               "Complete": per_fold(m, "complete").mean(),
               "Mean over missing-data scenarios": np.mean([per_fold(m, s).mean() for s in miss]),
               "Mean over noisy-source scenarios": np.mean([per_fold(m, s).mean() for s in noisy]),
               "Clinic-driven missingness": per_fold(m, "clinic-driven missingness").mean(),
               "Per-patient unreliable source": per_fold(m, "per-patient unreliable source").mean(),
               "Per-patient lab error": per_fold(m, "per-patient lab error (S3)").mean()})
AB = pd.DataFrame(ab)
AB.to_csv(f"{RESULTS}/table4_ablation.csv", index=False)
print(AB.round(4).to_string(index=False))

# ---------------- gate weights & source-only performance ------------------
gw = {}
for s in SCN:
    W = np.concatenate([P[(MAIN, f["k"], s)]["w"].mean(0) for f in F])
    Mk = np.concatenate([P[(MAIN, f["k"], s)]["m"] for f in F])
    gw[s] = W.sum(0) / np.maximum(Mk.sum(0), 1)       # mean weight when present
GW = pd.DataFrame(gw, index=SRCN).T
GW.to_csv(f"{RESULTS}/gate_weights_by_scenario.csv")
print(GW.round(3).to_string())
so = []
for si, sn in enumerate(SRCN):
    v = [disc_metrics(y[f["te"]], sig(P[(MAIN, f["k"], "complete")]["src_logit"][:, :, si].mean(0)))["AUROC"] for f in F]
    so.append(dict(Source=sn, **{"Source-only AUROC": f"{np.mean(v):.3f} ± {np.std(v):.3f}"}))
SO = pd.DataFrame(so); SO.to_csv(f"{RESULTS}/source_only_auroc.csv", index=False); print(SO.to_string(index=False))

# per-patient gate adaptivity: spread of weights across patients (complete data)
W = np.concatenate([P[(MAIN, f["k"], "complete")]["w"].mean(0) for f in F[:N_SPLITS]])
out["gate_weight_sd_across_patients"] = dict(zip(SRC, W.std(0).round(3).tolist()))
out["gate_weight_range"] = {s: [float(W[:, i].min().round(3)), float(W[:, i].max().round(3))] for i, s in enumerate(SRC)}

# ---------------- figures ------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {MAIN: "#C2410C", "Logistic regression": "#1D4ED8", "XGBoost": "#047857", "CatBoost": "#7C3AED",
       "Random forest": "#0E7490", "SVM (RBF)": "#64748B", "MLP (early fusion)": "#A16207",
       "Stacked ensemble": "#7F1D1D", "Late fusion (per-source LR)": "#475569", "TabNet": "#94A3B8", "FT-Transformer": "#DB2777"}
# Fig 1: robustness
fig, ax = plt.subplots(figsize=(10, 4.2))
xs = np.arange(len(SCN))
for m in models:
    ax.plot(xs, RB.loc[m].values, marker="o", ms=3.5, lw=2.4 if m == MAIN else 1.1,
            color=COL[m], label=m, zorder=5 if m == MAIN else 2)
ax.set_xticks(xs); ax.set_xticklabels(SCN, rotation=35, ha="right")
ax.set_ylabel("Mean AUROC (15 folds)"); ax.set_title("Robustness to missing and unreliable diagnostic sources")
ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="lower left"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig1_robustness.png", dpi=200); plt.close(fig)
# Fig 2: gate weights per scenario
sel = [s for s in ["complete", "no S3", "no S5", "no S3+S5 (first visit)", "clinic-driven missingness", "per-patient unreliable source", "noisy S3 (1 SD)", "noisy S5 (2 SD)"] if s in SCN]
fig, ax = plt.subplots(figsize=(8, 3.6))
cols = ["#1D4ED8", "#0E7490", "#047857", "#A16207", "#C2410C"][:len(SRCN)]
b = np.zeros(len(sel))
for i, s in enumerate(SRCN):
    v = np.array([GW.loc[x, s] * (0 if (x.startswith("no ") and SRC[i] in x) else 1) for x in sel])
    ax.barh(sel, v, left=b, color=cols[i], label=s); b += v
ax.invert_yaxis(); ax.set_xlabel("Mean gate weight (sources present)")
ax.set_title("RASG-Net reallocates trust when sources are missing or noisy")
ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_gate_weights.png", dpi=200); plt.close(fig)

json.dump(out, open(f"{RESULTS}/summary_eval.json", "w"), indent=1)
