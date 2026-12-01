import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
B = os.environ.get("PCOS_CLIN_DIR", "clinical") + "/"
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
STY = {"RASG-Net (ensemble)": ("RASG-Net", "#1f4e9a", "-", "o"),
       "Random forest": ("Random forest, standard training", "#c0392b", "--", "s"),
       "XGBoost": ("XGBoost, standard training", "#e67e22", "--", "^"),
       "Random forest (augmented)": ("Random forest, augmented", "#c0392b", "-", "s"),
       "XGBoost (augmented)": ("XGBoost, augmented", "#e67e22", "-", "^"),
       "Logistic regression (augmented)": ("Logistic regression, augmented", "#2e8b57", "-", "D")}

# Figure 2: AUROC vs MCAR missingness, both settings
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for a, (st, title) in zip(ax, [("screening", "Screening setting (S1–S4, primary)"), ("full", "Full setting (S1–S5)")]):
    S = pd.read_csv(f"{B}results_{st}/rev_summary.csv")
    xs = [0, 10, 30, 50]; sc = ["complete", "MCAR 10%", "MCAR 30%", "MCAR 50%"]
    for m, (lab, c, ls, mk) in STY.items():
        v = [S[(S.Model == m) & (S.scenario == s)].AUROC.iloc[0] for s in sc]
        a.plot(xs, v, ls=ls, color=c, marker=mk, ms=4, lw=1.6 if m.startswith("RASG") else 1.2, label=lab)
    a.set_title(title, fontsize=9.5); a.set_xticks(xs); a.set_xlabel("Values missing completely at random at test time (%)")
    a.grid(alpha=.3); a.set_ylim(0.70, 0.97)
ax[0].set_ylabel("AUROC (mean of 15 folds)")
ax[1].legend(fontsize=7.5, loc="lower left", frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/Figure2_auroc_missingness.png", dpi=200)

# Figure 5: selective error vs acceptance rate
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=False)
panels = [("screening", "complete", "Screening, complete data"), ("screening", "MCAR 50%", "Screening, 50% missing"),
          ("full", "MCAR 50%", "Full, 50% missing")]
for a, (st, s, title) in zip(ax, panels):
    D = pd.read_csv(f"{B}results_{st}/rev_per_fold.csv"); D = D[D.scenario == s]
    for m, (lab, c, ls, mk) in STY.items():
        if m == "XGBoost": continue
        g = D[D.Model == m]
        if len(g) == 0: continue
        y = [g[f"err_at_{k}"].mean() for k in (60, 70, 80, 90)] + [g.error_all.mean()]
        a.plot([60, 70, 80, 90, 100], np.array(y) * 100, ls=ls, color=c, marker=mk, ms=4, lw=1.6 if m.startswith("RASG") else 1.2, label=lab)
    a.set_title(title, fontsize=9.5); a.set_xlabel("Cases accepted (%), most confident first"); a.grid(alpha=.3)
ax[0].set_ylabel("Error among accepted cases (%)")
ax[2].legend(fontsize=7, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/Figure3_risk_coverage.png", dpi=200)

# Figure S2: reliability diagram, complete data
fig, ax = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for a, st in zip(ax, ["screening", "full"]):
    R = pd.read_csv(f"{B}results_{st}/rev_reliability_diagram.csv")
    E = pd.read_csv(f"{B}results_{st}/rev_subgroups_ece.csv").set_index("Model").ECE
    for m in ["RASG-Net (ensemble)", "Random forest (augmented)", "XGBoost (augmented)", "Logistic regression (augmented)"]:
        lab, c, ls, mk = STY[m]; g = R[R.Model == m]
        a.plot(g.p_mean, g.y_mean, color=c, marker=mk, ms=4, ls="-", label=f"{lab} (ECE {E[m]:.3f})")
    a.plot([0, 1], [0, 1], color="grey", lw=.8, ls=":")
    a.set_title(f"{st.capitalize()} setting, complete data", fontsize=9.5); a.set_xlabel("Mean predicted probability (bin)")
    a.grid(alpha=.3); a.legend(fontsize=7, frameon=False, loc="upper left")
ax[0].set_ylabel("Observed share with PCOS")
fig.tight_layout(); fig.savefig(f"{OUT}/FigureS2_calibration.png", dpi=200)
print("ok")
