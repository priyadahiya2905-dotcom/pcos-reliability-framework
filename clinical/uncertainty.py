"""Gap 2: calibration, class-conditional (Mondrian) split conformal prediction and the
three-tier accept / refer / abstain decision, for RASG-Net and existing techniques."""
import pickle, json
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from common import ece, N_SPLITS, RESULTS
from sklearn.metrics import brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb"))
y, F, SCN, P = R["y"], R["folds"], R["scenarios"], R["preds"]
MAIN = "RASG-Net (ensemble)"
CMP = [m for m in ["Logistic regression", "XGBoost", "CatBoost", "Random forest", "FT-Transformer", "TabNet"] if (m, 0, "complete") in P]
ALPHAS = (0.05, 0.10)
ALPHA = 0.10                                    # primary operating point
MIN_SOURCES = 3                                 # abstain if fewer sources present
sig = lambda z: 1 / (1 + np.exp(-z))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def raw(model, k, scn):
    """(logit of mean prob, epistemic sd of member PROBABILITIES or None, n sources present or None).
    v3: the SD is taken on the probability scale; on the logit scale it is largest for the most confident
    (and almost always correct) patients, which made the disagreement rule refer the wrong cases."""
    v = P[(model, k, scn)]
    if isinstance(v, dict):
        p = sig(v["logit"]).mean(0)
        return logit(p), sig(v["logit"]).std(0), v["m"].sum(1)   # disagreement = SD of member probabilities
    return logit(v), None, None


from cp_utils import fit_T, conformal_q, pred_sets


rows_cal, rows_cp, rows_tier, rc_curves = [], [], [], {}
tier_records = []
for model in [MAIN] + CMP:
    for f in F:
        k = f["k"]
        yc, yt = y[f["cal"]], y[f["te"]]
        zc, sdc, _ = raw(model, k, "cal")
        T = fit_T(zc, yc)
        pc = sig(zc / T)
        # epistemic thresholds from calibration set (RASG ensemble only)
        tau_ref = np.quantile(sdc, 0.90) if sdc is not None else None
        tau_abs = np.quantile(sdc, 0.99) if sdc is not None else None
        qs = {a: conformal_q(pc, yc, a) for a in ALPHAS}
        for scn in SCN:
            zt, sdt, nsrc = raw(model, k, scn)
            p_raw, p = sig(zt), sig(zt / T)
            if scn == "complete":
                rows_cal.append(dict(Model=model, fold=k, T=T,
                                     ECE_before=ece(yt, p_raw), ECE_after=ece(yt, p),
                                     Brier_before=brier_score_loss(yt, p_raw), Brier_after=brier_score_loss(yt, p)))
            for a in ALPHAS:
                i0, i1 = pred_sets(p, qs[a])
                cov = np.where(yt == 1, i1, i0)
                size = i0.astype(int) + i1
                rows_cp.append(dict(Model=model, fold=k, scenario=scn, alpha=a,
                                    coverage=cov.mean(), cov_PCOS=cov[yt == 1].mean(),
                                    cov_nonPCOS=cov[yt == 0].mean(), set_size=size.mean(),
                                    singleton=(size == 1).mean(), empty=(size == 0).mean()))
            # ----- three-tier decision (primary alpha 0.10; 0.05 reported as a stricter operating point) -----
            for A_T in ALPHAS[::-1]:
              i0, i1 = pred_sets(p, qs[A_T])
              size = i0.astype(int) + i1
              tier = np.full(len(yt), "Accept", dtype=object)
              tier[size == 2] = "Refer"
              if sdt is not None:
                  tier[(sdt > tau_ref) & (tier == "Accept")] = "Refer"
                  tier[sdt > tau_abs] = "Abstain"
                  tier[nsrc < MIN_SOURCES] = "Abstain"
              tier[size == 0] = "Abstain"
              yhat = np.where(size == 1, i1.astype(int), (p >= 0.5).astype(int))
              acc = tier == "Accept"
              err_all = ((p >= 0.5).astype(int) != yt).mean()
              err_acc = (yhat[acc] != yt[acc]).mean() if acc.any() else np.nan
              sens_acc = ((yhat == 1) & (yt == 1) & acc).sum() / max(((yt == 1) & acc).sum(), 1)
              spec_acc = ((yhat == 0) & (yt == 0) & acc).sum() / max(((yt == 0) & acc).sum(), 1)
              # errors that were caught (sent to clinician) vs missed
              wrong = (p >= 0.5).astype(int) != yt
              caught = (wrong & ~acc).sum() / max(wrong.sum(), 1)
              rows_tier.append(dict(Model=model, fold=k, scenario=scn, alpha=A_T,
                                    accept=acc.mean(), refer=(tier == "Refer").mean(),
                                    abstain=(tier == "Abstain").mean(),
                                    error_all=err_all, error_accepted=err_acc,
                                    sens_accepted=sens_acc, spec_accepted=spec_acc,
                                    errors_deferred=caught))
              if model == MAIN and k < N_SPLITS and A_T == ALPHA:
                  for i, idx in enumerate(f["te"]):
                      tier_records.append(dict(patient=int(idx), fold=k, scenario=scn, y=int(yt[i]),
                                               p=float(p[i]), set="{" + ",".join(
                                                   [s for s, inc in (("non-PCOS", i0[i]), ("PCOS", i1[i])) if inc]) + "}",
                                               tier=tier[i], epistemic_sd=float(sdt[i]), n_sources=int(nsrc[i])))
            # ----- risk-coverage (clean data) ---------------------------------
            if scn == "complete":
                conf = np.maximum(p, 1 - p)
                score = -conf if sdt is None else -conf + sdt / (sdt.max() + 1e-9) * 0.5
                order = np.argsort(score)
                errs = wrong[order]
                cov_grid = np.arange(1, len(yt) + 1) / len(yt)
                risk = np.cumsum(errs) / np.arange(1, len(yt) + 1)
                rc_curves.setdefault(model, []).append(np.interp(np.linspace(0.05, 1, 96), cov_grid, risk))

CAL = pd.DataFrame(rows_cal).groupby("Model")[["T", "ECE_before", "ECE_after", "Brier_before", "Brier_after"]].mean()
CP = pd.DataFrame(rows_cp)
TI = pd.DataFrame(rows_tier)
CAL.to_csv(f"{RESULTS}/table5_calibration.csv")
CPs = CP.groupby(["Model", "scenario", "alpha"]).mean(numeric_only=True).drop(columns="fold")
CPs.to_csv(f"{RESULTS}/table6_conformal_all.csv")
TI.groupby(["Model", "scenario", "alpha"]).mean(numeric_only=True).drop(columns="fold").to_csv(f"{RESULTS}/table7b_three_tier_both_alphas.csv")
TI.to_csv(f"{RESULTS}/table7_three_tier_per_fold.csv", index=False)
CP.to_csv(f"{RESULTS}/table6_conformal_per_fold.csv", index=False)
TI = TI[TI.alpha == ALPHA]
TIs = TI.groupby(["Model", "scenario"]).mean(numeric_only=True).drop(columns=["fold", "alpha"])
TIs.to_csv(f"{RESULTS}/table7_three_tier_all.csv")
pd.DataFrame(tier_records).to_csv(f"{RESULTS}/patient_tiers_repeat0.csv", index=False)
print(CAL.round(4).to_string())
print(CPs.xs("complete", level="scenario").round(3).to_string())
print(TIs.xs("complete", level="scenario").round(3).to_string())
print(TIs.loc[MAIN].round(3).to_string())

# AURC
aurc = {m: float(np.mean([np.trapezoid(c, np.linspace(0.05, 1, 96)) for c in v])) for m, v in rc_curves.items()}
risk80 = {m: float(np.mean([c[np.argmin(abs(np.linspace(0.05, 1, 96) - 0.8))] for c in v])) for m, v in rc_curves.items()}
json.dump(dict(AURC=aurc, error_at_80pct_coverage=risk80), open(f"{RESULTS}/summary_selective.json", "w"), indent=1)
print("AURC", aurc); print("risk@80%", risk80)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {MAIN: "#C2410C", "Logistic regression": "#1D4ED8", "XGBoost": "#047857", "CatBoost": "#7C3AED", "Random forest": "#0E7490", "FT-Transformer": "#DB2777", "TabNet": "#94A3B8"}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cg = np.linspace(0.05, 1, 96)
for m, v in rc_curves.items():
    ax[0].plot(cg, np.mean(v, 0), color=COL[m], lw=2.4 if m == MAIN else 1.2, label=f"{m} (AURC {aurc[m]:.3f})")
ax[0].set_xlabel("Coverage (fraction of patients the model decides on)"); ax[0].set_ylabel("Error rate among accepted")
ax[0].set_title("Risk–coverage (clean data)"); ax[0].legend(fontsize=7, frameon=False); ax[0].grid(alpha=.3)
sel = [s for s in ["complete", "MCAR 30%", "no S3", "no S5", "no S3+S5 (first visit)", "clinic-driven missingness", "per-patient unreliable source", "noisy S5 (2 SD)"] if s in SCN]
d = TIs.loc[MAIN].loc[sel]
ax[1].barh(sel, d.accept, color="#047857", label="Accept")
ax[1].barh(sel, d.refer, left=d.accept, color="#D97706", label="Refer")
ax[1].barh(sel, d.abstain, left=d.accept + d.refer, color="#B91C1C", label="Abstain")
for i, s in enumerate(sel):
    ax[1].text(1.01, i, f"err acc. {d.loc[s,'error_accepted']*100:.1f}%", va="center", fontsize=7)
ax[1].invert_yaxis(); ax[1].set_xlim(0, 1.25); ax[1].set_xlabel("Share of patients")
ax[1].set_title("RASG-Net three-tier decisions (α = 0.10)", pad=22); ax[1].legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig3_uncertainty.png", dpi=200); plt.close(fig)

# Fig 6: conformal coverage under test-time source degradation (calibrated on clean data)
c = CP[CP.alpha == ALPHA].groupby(["Model", "scenario"]).coverage.mean().unstack(0)
order = list(SCN)
c = c.loc[order]
fig, ax = plt.subplots(figsize=(10, 3.9))
xs = np.arange(len(order))
for m in [MAIN] + CMP:
    ax.plot(xs, c[m], marker="o", ms=3.5, lw=2.4 if m == MAIN else 1.1, color=COL[m], label=m, zorder=5 if m == MAIN else 2)
ax.axhline(1 - ALPHA, color="#111", ls="--", lw=.8); ax.text(-0.3, 1 - ALPHA + .012, "target 0.90", fontsize=7, ha="left")
ax.set_xticks(xs); ax.set_xticklabels(order, rotation=35, ha="right"); ax.set_ylim(0.3, 1.0)
ax.set_ylabel("Empirical coverage"); ax.set_title("Conformal coverage when sources are missing or noisy (calibrated on complete data, α = 0.10)")
ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig6_coverage_under_shift.png", dpi=200); plt.close(fig)
