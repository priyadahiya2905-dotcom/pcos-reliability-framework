"""Gap 2 ablations on saved predictions (no retraining).

A. Calibration on/off: are conformal prediction sets and tier decisions changed by temperature scaling?
   (Binary, class-conditional split conformal with score 1 - p_y: temperature scaling is a monotone
   transform of the logit, so the sets should be identical; only probability calibration (ECE) changes.)
B. Tier definitions: pure conformal tiers (single label = Accept, two labels = Refer, empty = Abstain)
   versus the extensions used in the thesis (ensemble-disagreement rule; source-availability rule for
   clinical data; out-of-distribution rule for ultrasound).
"""
import pickle, sys, json
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar

sig = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
ALPHA = 0.10


def fit_T(z, y):
    nll = lambda T: -np.mean(y * np.log(sig(z / T) + 1e-9) + (1 - y) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def ece(y, p, b=10):
    e, ed = 0.0, np.linspace(0, 1, b + 1)
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else p <= hi
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def conformal_q(p, y, w=None):
    """Mondrian split conformal, exactly as in the main analyses.
    Clinical (w=None): numpy 'higher' quantile at level ceil((n+1)(1-alpha))/n  (cp_utils.conformal_q).
    Ultrasound (w = clip weights): clip-aware weighted quantile at (1-alpha)(1+1/n_clips) (us_eval.py)."""
    q = {}
    for c in (0, 1):
        m = y == c
        s = (1 - p[m]) if c == 1 else p[m]
        if w is None:
            n = len(s); lev = np.ceil((n + 1) * (1 - ALPHA)) / n
            q[c] = 1.0 if lev > 1 else np.quantile(np.sort(s), lev, method="higher")
        else:
            ww = w[m]; o = np.argsort(s, kind="stable"); s, ww = s[o], ww[o]; n = ww.sum()
            lev = min(1.0, (1 - ALPHA) * (1 + 1 / max(n, 1)))
            q[c] = 1.0 if lev >= 1 else s[min(np.searchsorted(np.cumsum(ww) / n, lev), len(s) - 1)]
    return q


def sets(p, q):
    return p <= q[0], (1 - p) <= q[1]          # includes non-PCOS, includes PCOS


def tiers(i0, i1, sd=None, t_ref=None, t_abs=None, extra_abstain=None, use_dis=False, use_extra=False):
    size = i0.astype(int) + i1
    t = np.where(size == 2, "Refer", "Accept").astype(object)
    if use_dis and sd is not None:
        t[(sd > t_ref) & (t == "Accept")] = "Refer"
        t[sd > t_abs] = "Abstain"
    if use_extra and extra_abstain is not None:
        t[extra_abstain] = "Abstain"
    t[size == 0] = "Abstain"
    return t


def summarise(t, i0, i1, p, y, w=None):
    w = np.ones(len(y)) if w is None else w
    size = i0.astype(int) + i1
    yhat = np.where(size == 1, i1.astype(int), (p >= 0.5).astype(int))
    acc = t == "Accept"; wrong = (p >= 0.5).astype(int) != y
    return dict(accept=acc.mean(), refer=(t == "Refer").mean(), abstain=(t == "Abstain").mean(),
                empty_sets=(size == 0).mean(),
                error_accepted=(yhat[acc] != y[acc]).mean() if acc.any() else np.nan,
                errors_deferred=(wrong & ~acc).sum() / max(wrong.sum(), 1))


VARIANTS = {"Pure conformal": (False, False), "+ disagreement rule": (True, False),
            "+ availability / OOD rule": (False, True), "Full (thesis)": (True, True)}


def run(track, items):
    """items: list of dicts with model, fold, scenario, y_cal, y_te, z_cal, z_te, sd_cal, sd_te,
    extra_cal, extra_te (bool abstain flags or None), w_cal, w_te."""
    calib, abl = [], []
    for it in items:
        T = fit_T(it["z_cal"], it["y_cal"])
        pc_cal, pr_cal = sig(it["z_cal"] / T), sig(it["z_cal"])
        q_cal, q_raw = conformal_q(pc_cal, it["y_cal"], it["w_cal"]), conformal_q(pr_cal, it["y_cal"], it["w_cal"])
        p_cal, p_raw = sig(it["z_te"] / T), sig(it["z_te"])
        a0, a1 = sets(p_cal, q_cal); b0, b1 = sets(p_raw, q_raw)
        yt = it["y_te"]
        cov = lambda s0, s1: np.where(yt == 1, s1, s0).mean()
        rec = dict(track=track, model=it["model"], fold=it["fold"], scenario=it["scenario"], T=T,
                   sets_identical=float(((a0 == b0) & (a1 == b1)).mean()),
                   coverage_calibrated=cov(a0, a1), coverage_uncalibrated=cov(b0, b1),
                   set_size_calibrated=(a0.astype(int) + a1).mean(), set_size_uncalibrated=(b0.astype(int) + b1).mean(),
                   ECE_uncalibrated=ece(yt, p_raw), ECE_calibrated=ece(yt, p_cal))
        if it["sd_te"] is not None:
            t_ref, t_abs = np.quantile(it["sd_cal"], .90), np.quantile(it["sd_cal"], .99)
            ta = tiers(a0, a1, it["sd_te"], t_ref, t_abs, it["extra_te"], True, True)
            tb = tiers(b0, b1, it["sd_te"], t_ref, t_abs, it["extra_te"], True, True)
            rec["tiers_identical"] = float((ta == tb).mean())
            for vn, (ud, ue) in VARIANTS.items():
                t = tiers(a0, a1, it["sd_te"], t_ref, t_abs, it["extra_te"], ud, ue)
                abl.append(dict(track=track, model=it["model"], fold=it["fold"], scenario=it["scenario"],
                                variant=vn, **summarise(t, a0, a1, p_cal, yt)))
        calib.append(rec)
    return pd.DataFrame(calib), pd.DataFrame(abl)


# ------------------------------------------------------------------ clinical track (v2)
def clinical(setting):
    R = pickle.load(open(f"results_{setting}/preds.pkl", "rb"))
    y, P = R["y"], R["preds"]
    models = sorted({k[0] for k in P if (k[0], 0, "cal") in P})
    scen = [s for s in ["complete", "MCAR 30%", "MCAR 50%", "clinic-driven missingness", "no S3+S5 (first visit)",
                        "per-patient unreliable source", "noisy S5 (2 SD)"] if s in R["scenarios"]]
    items = []
    for m in models:
        for f in R["folds"]:
            oc = P[(m, f["k"], "cal")]
            ens = isinstance(oc, dict)
            zc = lg(sig(oc["logit"]).mean(0)) if ens else lg(oc)
            for s in scen:
                o = P[(m, f["k"], s)]
                items.append(dict(model=m, fold=f["k"], scenario=s, y_cal=y[f["cal"]], y_te=y[f["te"]], z_cal=zc,
                                  z_te=lg(sig(o["logit"]).mean(0)) if ens else lg(o),
                                  sd_cal=sig(oc["logit"]).std(0) if ens else None, sd_te=sig(o["logit"]).std(0) if ens else None,
                                  extra_te=(o["m"].sum(1) < 3) if ens else None, w_cal=None, w_te=None))
    return run(f"clinical-{setting}", items)




if __name__ == "__main__":
    C, Ab = [], []
    for fn, arg in [(clinical, "full"), (clinical, "screening")]:
        c, a = fn(arg); C.append(c); Ab.append(a); print("done", arg, flush=True)
    C, Ab = pd.concat(C), pd.concat(Ab)
    C.to_csv("gap2_calibration_ablation_per_fold.csv", index=False); Ab.to_csv("gap2_tier_ablation_per_fold.csv", index=False)
    cs = C.groupby(["track", "model", "scenario"]).mean(numeric_only=True).drop(columns="fold")
    ab = Ab.groupby(["track", "model", "scenario", "variant"]).mean(numeric_only=True).drop(columns="fold")
    cs.to_csv("gap2_calibration_ablation.csv"); ab.to_csv("gap2_tier_ablation.csv")
    pd.set_option("display.width", 250)
    print(cs[["T", "sets_identical", "tiers_identical", "coverage_calibrated", "coverage_uncalibrated",
              "set_size_calibrated", "set_size_uncalibrated", "ECE_uncalibrated", "ECE_calibrated"]].round(3).to_string())
    print(ab.round(3).to_string())
    print("MIN sets_identical over all items:", C.sets_identical.min(), " MIN tiers_identical:", C.tiers_identical.min())
