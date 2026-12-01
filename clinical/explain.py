"""Gap 3: unified explainability for RASG-Net (+ next-best-test for referred cases).

Uses the five repeat-0 RASG-Net ensembles, so every patient is explained exactly once,
by a model that never saw them.
 - Source level : exact group Shapley values over S1-S5 (32 coalitions; a source is
                  removed by masking it, which the network handles natively) + gate weights
 - Feature level: within-source Shapley (64 permutations) made hierarchically consistent
                  (feature attributions inside a source sum to that source's Shapley value)
 - Evaluation   : deletion faithfulness, randomisation sanity check, stability, gate-Shapley agreement
"""
import pickle, json, itertools
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from scipy.stats import spearmanr
from common import *
import rasg
from cp_utils import fit_T, conformal_q, pred_sets, ALPHA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X, imp, y, _ = data()
R = pickle.load(open(f"{RESULTS}/preds.pkl", "rb"))
F = R["folds"][:N_SPLITS]
P = R["preds"]
SRC = [s.split()[0] for s in SOURCES]
SRCN = list(SOURCES)
sig = lambda z: 1 / (1 + np.exp(-z))
FMASK = np.zeros((NSRC, len(FEATURES)), np.float32)
for s, idx in enumerate(SRC_IDX):
    FMASK[s, idx] = 1
rng = np.random.default_rng(7)


def recompute_R(M, R):
    R = R.copy()
    for s, idx in enumerate(SRC_IDX):
        a = M[:, idx].sum(1) / len(idx)
        R[:, s, 0] = a
        R[:, s, 1] *= (a > 0)
        R[:, s, 2] *= (a > 0)
    return R


def make_f(members, c):
    ps = [{k: jnp.asarray(v) for k, v in m.items()} for m in members]

    @jax.jit
    def f(V, M, R):
        return jnp.mean(jnp.stack([rasg.forward(p, V, M, R, c["gate"], tuple(c["signals"]), c["fusion"], c["depth"])[0] for p in ps]), 0)

    @jax.jit
    def fw(V, M, R):
        return jnp.mean(jnp.stack([rasg.forward(p, V, M, R, c["gate"], tuple(c["signals"]), c["fusion"], c["depth"])[2] for p in ps]), 0)
    g = jax.jit(jax.grad(lambda V, M, R: f(V, M, R).sum()))
    return f, fw, g


def batched(fn, V, M, R, bs=20000):
    return np.concatenate([np.asarray(fn(V[i:i + bs], M[i:i + bs], R[i:i + bs])) for i in range(0, len(V), bs)])


def source_shapley(f, V, M, R):
    n = len(V)
    coal = list(itertools.product([0, 1], repeat=NSRC))
    vals = {}
    for cm in coal:
        keep = np.array(cm, np.float32) @ FMASK
        Mc = M * keep
        vals[cm] = batched(f, V, Mc, recompute_R(Mc, R))
    phi = np.zeros((n, NSRC))
    from math import factorial
    for s in range(NSRC):
        for cm in coal:
            if cm[s] == 1:
                continue
            k = sum(cm)
            wgt = factorial(k) * factorial(NSRC - k - 1) / factorial(NSRC)
            on = list(cm); on[s] = 1
            phi[:, s] += wgt * (vals[tuple(on)] - vals[cm])
    return phi, vals[tuple([1] * NSRC)], vals[tuple([0] * NSRC)]


def feature_owen(f, V, M, R, phi_src, n_perm=64):
    n = len(V)
    out = np.zeros((n, len(FEATURES)))
    for s, idx in enumerate(SRC_IDX):
        idx = np.array(idx)
        raw = np.zeros((n, len(idx)))
        for _ in range(n_perm):
            perm = rng.permutation(len(idx))
            # start with source s fully masked, add features in perm order
            Mcur = M.copy(); Mcur[:, idx] = 0
            prev = batched(f, V, Mcur, recompute_R(Mcur, R))
            for j in perm:
                Mcur[:, idx[j]] = M[:, idx[j]]
                cur = batched(f, V, Mcur, recompute_R(Mcur, R))
                raw[:, j] += cur - prev
                prev = cur
        raw /= n_perm
        resid = phi_src[:, s] - raw.sum(1)
        share = np.abs(raw) / np.maximum(np.abs(raw).sum(1, keepdims=True), 1e-9)
        out[:, idx] = raw + resid[:, None] * share
    return out


def deletion_auc(f, V, M, R, order_feats, steps):
    """order_feats: [n, L] list of feature-index groups removed first. Returns mean AUC of
    confidence in the originally predicted class while deleting (lower = more faithful)."""
    base = batched(f, V, M, R)
    pred = (base >= 0).astype(float)
    conf = lambda z: np.where(pred == 1, sig(z), 1 - sig(z))
    curve = [conf(base)]
    Mcur = M.copy()
    for t in range(steps):
        for i in range(len(V)):
            Mcur[i, order_feats[i][t]] = 0
        curve.append(conf(batched(f, V, Mcur, recompute_R(Mcur, R))))
    curve = np.array(curve)
    return np.trapezoid(curve, dx=1 / steps, axis=0).mean(), curve.mean(1)


rows, PHI, OWEN, W, GXI, LOGIT, BASE, IDX, SANITY, STAB = [], [], [], [], [], [], [], [], [], []
DEL = {"src": {}, "feat": {}}
del_src_curves, del_feat_curves = {}, {}
for f_ in F:
    k = f_["k"]
    S = pickle.load(open(f"{RESULTS}/rasg_fold{k}.pkl", "rb"))
    sc = Scaler(); sc.med, sc.scale = S["med"], S["scale"]
    te = f_["te"]
    V, M, Rr = encode(X.iloc[te], imp.iloc[te], sc)
    f, fw, g = make_f(S["members"], S["cfg"])
    phi, full, empty = source_shapley(f, V, M, Rr)
    ow = feature_owen(f, V, M, Rr, phi)
    w = np.asarray(fw(V, M, Rr))
    gxi = np.asarray(g(V, M, Rr)) * V * M
    PHI.append(phi); OWEN.append(ow); W.append(w); GXI.append(gxi); LOGIT.append(full); BASE.append(empty); IDX.append(te)
    # ---- source-level deletion faithfulness ----
    orders = {
        "Group Shapley (proposed)": np.argsort(-np.abs(phi), 1),
        "Gate weight": np.argsort(-w, 1),
        "Gradient × input (saliency)": np.argsort(-np.abs(np.stack([gxi[:, i].sum(1) for i in SRC_IDX], 1)), 1),
        "Random": np.array([rng.permutation(NSRC) for _ in te]),
    }
    for nm, o in orders.items():
        groups = [[SRC_IDX[s] for s in row] for row in o]
        a, cv = deletion_auc(f, V, M, Rr, groups, 3)
        DEL["src"].setdefault(nm, []).append(a); del_src_curves.setdefault(nm, []).append(cv)
    # ---- feature-level deletion (top-10 features) ----
    glob = np.argsort(-np.abs(ow).mean(0))
    forders = {
        "Hierarchical Shapley (proposed)": np.argsort(-np.abs(ow), 1),
        "Gradient × input (saliency)": np.argsort(-np.abs(gxi), 1),
        "Global importance (same for all)": np.tile(glob, (len(te), 1)),
        "Random": np.array([rng.permutation(len(FEATURES)) for _ in te]),
    }
    for nm, o in forders.items():
        groups = [[[j] for j in row] for row in o]
        a, cv = deletion_auc(f, V, M, Rr, groups, 10)
        DEL["feat"].setdefault(nm, []).append(a); del_feat_curves.setdefault(nm, []).append(cv)
    # ---- sanity check: randomised parameters ----
    rnd = [{kk: np.asarray(vv) for kk, vv in rasg.init(jax.random.PRNGKey(999 + k + i)).items()} for i in range(len(S["members"]))]
    fr, _, _ = make_f(rnd, S["cfg"])
    phr, _, _ = source_shapley(fr, V, M, Rr)
    SANITY += [spearmanr(np.abs(a), np.abs(b))[0] for a, b in zip(phi, phr)]
    # ---- stability under small perturbation (0.05 robust-SD on continuous features) ----
    Vn = V + (rng.normal(0, 0.05, V.shape) * (~IS_BIN) * M).astype(np.float32)
    phn, _, _ = source_shapley(f, Vn, M, Rr)
    own = feature_owen(f, Vn, M, Rr, phn, n_perm=16)
    STAB += [spearmanr(np.abs(a), np.abs(b))[0] for a, b in zip(ow, own)]
    print("fold", k, "explained", flush=True)

PHI, OWEN, W, GXI = map(np.concatenate, (PHI, OWEN, W, GXI))
LOGIT, BASE, IDX = map(np.concatenate, (LOGIT, BASE, IDX))
order = np.argsort(IDX)
PHI, OWEN, W, GXI, LOGIT, BASE, IDX = PHI[order], OWEN[order], W[order], GXI[order], LOGIT[order], BASE[order], IDX[order]
np.savez(f"{RESULTS}/attributions_repeat0.npz", phi=PHI, owen=OWEN, w=W, logit=LOGIT, base=BASE, idx=IDX)

# additivity check: base + sum(phi) == full logit; sum(owen) == sum(phi)
add_err = float(np.abs(BASE + PHI.sum(1) - LOGIT).max())
hier_err = float(np.abs(OWEN.sum(1) - PHI.sum(1)).max())
agree = [spearmanr(a, np.abs(b))[0] for a, b in zip(W, PHI)]
summary = dict(
    additivity_max_abs_error=add_err, hierarchy_max_abs_error=hier_err,
    gate_vs_shapley_spearman_mean=float(np.nanmean(agree)),
    gate_vs_shapley_share_rho_ge_0_5=float(np.nanmean(np.array(agree) >= 0.5)),
    sanity_randomised_spearman_mean=float(np.nanmean(SANITY)),
    stability_spearman_mean=float(np.nanmean(STAB)),
    deletion_auc_source={k: [float(np.mean(v)), float(np.std(v))] for k, v in DEL["src"].items()},
    deletion_auc_feature={k: [float(np.mean(v)), float(np.std(v))] for k, v in DEL["feat"].items()},
)
glob_src = pd.DataFrame({"Source": SRCN, "Mean |Shapley| (logit)": np.abs(PHI).mean(0),
                         "Mean Shapley PCOS": PHI[y[IDX] == 1].mean(0), "Mean Shapley non-PCOS": PHI[y[IDX] == 0].mean(0),
                         "Mean gate weight": W.mean(0)})
glob_src.to_csv(f"{RESULTS}/table8_source_attribution.csv", index=False)
gf = pd.DataFrame({"Feature": FEATURES, "Source": [SRC[SRC_OF[f]] for f in FEATURES],
                   "Mean |attribution|": np.abs(OWEN).mean(0)}).sort_values("Mean |attribution|", ascending=False)
gf.to_csv(f"{RESULTS}/table9_feature_attribution.csv", index=False)
print(json.dumps(summary, indent=1)); print(glob_src.round(3).to_string()); print(gf.head(15).round(3).to_string())

nbt = []
if "S5" in SRC:
    nbt = []
    for f_ in F:
        k = f_["k"]
        S = pickle.load(open(f"{RESULTS}/rasg_fold{k}.pkl", "rb"))
        sc = Scaler(); sc.med, sc.scale = S["med"], S["scale"]
        f, _, _ = make_f(S["members"], S["cfg"])
        zc = np.log(np.clip(sig(P[("RASG-Net (ensemble)", k, "cal")]["logit"]).mean(0), 1e-6, 1 - 1e-6))
        pcal = sig(P[("RASG-Net (ensemble)", k, "cal")]["logit"]).mean(0)
        zc = np.log(pcal / (1 - pcal)); T = fit_T(zc, y[f_["cal"]]); q = conformal_q(sig(zc / T), y[f_["cal"]], ALPHA)
        te, fit = f_["te"], f_["fit"]
        Vt, Mt, Rt = encode(X.iloc[te], imp.iloc[te], sc)
        Vf, Mf, Rf = encode(X.iloc[fit], imp.iloc[fit], sc)
        first = np.array([1, 1, 0, 1, 0], np.float32) @ FMASK          # S1, S2, S4 only
        M0 = Mt * first; R0 = recompute_R(M0, Rt)
        p0 = sig(batched(f, Vt, M0, R0) / T)
        i0, i1 = pred_sets(p0, q)
        referred = np.where((i0 & i1))[0]
        avail_cols = np.where(first > 0)[0]
        exp_single = {}
        for s in (2, 4):     # candidate tests: S3 hormone panel, S5 ultrasound
            cols = SRC_IDX[s]
            es = np.zeros(len(referred))
            for r, i in enumerate(referred):
                both = (Mf[:, avail_cols] * M0[i, avail_cols]) > 0
                d = (((Vf[:, avail_cols] - Vt[i, avail_cols]) ** 2) * both).sum(1) / np.maximum(both.sum(1), 1)
                nn = np.argsort(d)[:20]
                Vs = np.repeat(Vt[i:i + 1], 20, 0); Ms = np.repeat(M0[i:i + 1], 20, 0); Rs = np.repeat(R0[i:i + 1], 20, 0)
                Vs[:, cols] = Vf[nn][:, cols]; Ms[:, cols] = Mf[nn][:, cols]
                Rs[:, s] = Rf[nn][:, s]
                ps = sig(batched(f, Vs, Ms, recompute_R(Ms, Rs)) / T)
                a0, a1 = pred_sets(ps, q)
                es[r] = ((a0.astype(int) + a1) == 1).mean()
            exp_single[s] = es
        rec = np.where(exp_single[2] >= exp_single[4], 2, 4)
        # reveal the true values of a source and check whether the case resolves correctly
        outcome = {}
        for s in (2, 4):
            Ms = M0.copy(); Ms[:, SRC_IDX[s]] = Mt[:, SRC_IDX[s]]
            Rs = recompute_R(Ms, Rt)
            ps = sig(batched(f, Vt, Ms, Rs) / T)
            a0, a1 = pred_sets(ps, q)
            single = (a0.astype(int) + a1) == 1
            correct = single & (a1.astype(int) == y[te])
            outcome[s] = (single[referred], correct[referred])
        for r, i in enumerate(referred):
            nbt.append(dict(fold=k, patient=int(te[i]), y=int(y[te[i]]), recommended=SRC[rec[r]],
                            exp_singleton_S3=exp_single[2][r], exp_singleton_S5=exp_single[4][r],
                            resolved_S3=bool(outcome[2][1][r]), resolved_S5=bool(outcome[4][1][r]),
                            resolved_rec=bool(outcome[rec[r]][1][r])))
NB = pd.DataFrame(nbt)
if len(NB):
    NB.to_csv(f"{RESULTS}/next_best_test_cases.csv", index=False)
    nbs = dict(n_referred_first_visit=len(NB), share_of_patients=len(NB) / len(X),
               recommended_S3_share=float((NB.recommended == "S3").mean()),
               resolved_if_recommended=float(NB.resolved_rec.mean()),
               resolved_if_always_S3=float(NB.resolved_S3.mean()),
               resolved_if_always_S5=float(NB.resolved_S5.mean()),
               resolved_if_random=float((NB.resolved_S3.mean() + NB.resolved_S5.mean()) / 2),
               resolved_oracle=float((NB.resolved_S3 | NB.resolved_S5).mean()))
    summary["next_best_test"] = nbs
    print(json.dumps(nbs, indent=1))
json.dump(summary, open(f"{RESULTS}/summary_explain.json", "w"), indent=1)

# ---------------- figures --------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COLS = ["#1D4ED8", "#0E7490", "#047857", "#A16207", "#C2410C"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1, 1.4, 1]))
ax[0].barh(SRC, glob_src["Mean |Shapley| (logit)"], color=COLS); ax[0].invert_yaxis()
ax[0].set_title("Source-level importance\n(mean |group Shapley|, logit)")
top = gf.head(12)
ax[1].barh(top.Feature, top["Mean |attribution|"], color=[COLS[SRC.index(s)] for s in top.Source]); ax[1].invert_yaxis()
ax[1].set_title("Feature-level importance (top 12)\ncolour = source")
for nm, c in [("Hierarchical Shapley (proposed)", "#C2410C"), ("Gradient × input (saliency)", "#64748B"),
              ("Global importance (same for all)", "#1D4ED8"), ("Random", "#A3A3A3")]:
    ax[2].plot(range(11), np.mean(del_feat_curves[nm], 0), color=c, lw=2.2 if "proposed" in nm else 1.2,
               label=f"{nm} ({np.mean(DEL['feat'][nm]):.3f})")
ax[2].set_xlabel("Top-k features removed"); ax[2].set_ylabel("Confidence in predicted class")
ax[2].set_title("Deletion faithfulness (lower area = better)"); ax[2].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig4_explainability.png", dpi=200); plt.close(fig)

# patient report cards
tiers = pd.read_csv(f"{RESULTS}/patient_tiers_repeat0.csv")
tc = tiers[tiers.scenario == "complete"].set_index("patient")
picks = []
for cond in [(tc.tier == "Accept") & (tc.y == 1), (tc.tier == "Accept") & (tc.y == 0), (tc.tier == "Refer")]:
    cand = tc[cond]
    if len(cand):
        picks.append(int(cand.index[len(cand) // 2]))
pos = {p: i for i, p in enumerate(IDX)}
fig, axs = plt.subplots(len(picks), 2, figsize=(11, 3.1 * len(picks)), gridspec_kw=dict(width_ratios=[1, 1.5]))
for r, pid in enumerate(picks):
    i = pos[pid]; t = tc.loc[pid]
    a0 = axs[r, 0]
    a0.barh(SRC, PHI[i], color=[COLS[j] if PHI[i, j] > 0 else "#94A3B8" for j in range(NSRC)])
    for j in range(NSRC):
        a0.text(0, j, f"  w={W[i, j]:.2f}", va="center", fontsize=7, color="#111")
    a0.axvline(0, color="#333", lw=.6); a0.invert_yaxis()
    a0.set_title(f"Patient {pid + 1} | true: {'PCOS' if t.y else 'non-PCOS'} | P(PCOS)={t.p:.2f} | set {t.set} | {t.tier.upper()}", fontsize=8.5, loc="left")
    a0.set_xlabel("Source contribution (logit; + toward PCOS)  ·  w = gate weight")
    a1 = axs[r, 1]
    top = np.argsort(-np.abs(OWEN[i]))[:8]
    vals_raw = X.iloc[pid]
    labels = [f"{FEATURES[j]} = {np.expm1(vals_raw[FEATURES[j]]) if FEATURES[j] in __import__('prep').LOG_FEATS else vals_raw[FEATURES[j]]:.3g}" for j in top]
    a1.barh(labels, OWEN[i, top], color=[COLS[SRC_OF[FEATURES[j]]] for j in top]); a1.invert_yaxis()
    a1.axvline(0, color="#333", lw=.6); a1.set_xlabel("Feature contribution (logit)"); a1.set_title("Top features (colour = source)", fontsize=8.5, loc="left")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig5_report_cards.png", dpi=200); plt.close(fig)
