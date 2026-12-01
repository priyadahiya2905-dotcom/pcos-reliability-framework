"""Clinical track v2: nested tuning for every model, deep tabular baselines (TabNet, FT-Transformer),
full (S1-S5) or screening (S1-S4) setting via PCOS_SETTING, realistic reliability scenarios.

Outer loop : 5-fold x 3 repeated stratified CV (15 test folds).
Inner loop : each outer-training fold is split into fit (70%) / calibration (30%); hyper-parameters
             are chosen by 3-fold stratified CV *inside the fit rows only* (deep tabular models:
             one inner 80/20 hold-out with early stopping). Test and calibration rows are never
             used for any choice.
"""
import pickle, time, warnings, json, itertools, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from common import *
import rasg
warnings.filterwarnings("ignore")
try:
    import torch
    torch.set_num_threads(1)
    from pytorch_tabnet.tab_model import TabNetClassifier
    from rtdl_revisiting_models import FTTransformer
    HAVE_TORCH = True
except Exception as e:          # noqa
    print("PyTorch not available, skipping TabNet / FT-Transformer:", e)
    HAVE_TORCH = False


def imp_scale():
    return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]


# ---------------- grids ---------------------------------------------------------------
GRIDS = {
    "Logistic regression": (lambda C: make_pipeline(*imp_scale(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")), dict(C=[0.01, 0.1, 1.0])),
    "SVM (RBF)": (lambda C: make_pipeline(*imp_scale(), SVC(C=C, probability=True, class_weight="balanced", random_state=0)), dict(C=[0.3, 1.0, 3.0])),
    "Random forest": (lambda leaf: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), RandomForestClassifier(300, min_samples_leaf=leaf, class_weight="balanced", n_jobs=1, random_state=0)), dict(leaf=[1, 3, 5])),
    "XGBoost": (lambda depth, lr, pw=1.0: XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pw, verbosity=0, n_jobs=1, random_state=0), dict(depth=[2, 3, 4], lr=[0.03, 0.1])),
    "CatBoost": (lambda depth: CatBoostClassifier(iterations=400, depth=depth, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=0, thread_count=1), dict(depth=[4, 6])),
    "MLP (early fusion)": (lambda alpha: make_pipeline(*imp_scale(), MLPClassifier((64, 32), alpha=alpha, max_iter=2000, early_stopping=True, random_state=0)), dict(alpha=[1e-3, 1e-2, 1e-1])),
}


def grid_iter(g):
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def tune_sklearn(make, grid, X, y, seed, extra=None):
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    best, best_auc = None, -1
    for p in grid_iter(grid):
        aucs = []
        for a, b in skf.split(X, y):
            m = make(**p, **(extra or {})).fit(X.iloc[a], y[a])
            aucs.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = p, np.mean(aucs)
    return make(**best, **(extra or {})).fit(X, y), best


class LateFusion:
    def __init__(self, C=0.1): self.C = C
    def fit(self, X, y):
        self.m = [make_pipeline(*imp_scale(), LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced")).fit(X[c], y) for c in SOURCES.values()]
        return self
    def predict_proba(self, X):
        L, A = [], []
        for c, m in zip(SOURCES.values(), self.m):
            p = np.clip(m.predict_proba(X[c])[:, 1], 1e-6, 1 - 1e-6)
            L.append(np.log(p / (1 - p))); A.append(X[c].notna().any(axis=1).to_numpy())
        L, A = np.array(L), np.array(A)
        p = 1 / (1 + np.exp(-(L * A).sum(0) / np.maximum(A.sum(0), 1)))
        return np.c_[1 - p, p]


GRIDS["Late fusion (per-source LR)"] = (lambda C: LateFusion(C), dict(C=[0.01, 0.1, 1.0]))


def stacked():
    return StackingClassifier(
        [("lr", make_pipeline(*imp_scale(), LogisticRegression(C=0.1, max_iter=5000))),
         ("svm", make_pipeline(*imp_scale(), SVC(probability=True, random_state=0))),
         ("rf", make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, random_state=0, n_jobs=1))),
         ("xgb", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, verbosity=0, n_jobs=1))],
        final_estimator=LogisticRegression(), cv=5)


# ---------------- deep tabular baselines (PyTorch) --------------------------------------
class TorchTabular:
    """Median imputation + missing indicators + scaling, then TabNet or FT-Transformer.
    Early stopping on an inner 20% hold-out of the fit rows; grid chosen on that hold-out."""
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    def _prep_fit(self, X):
        self.pre = make_pipeline(*imp_scale()).fit(X)
        return self.pre.transform(X).astype(np.float32)

    def _train_ftt(self, Xa, ya, Xb, yb, n_blocks):
        torch.manual_seed(self.seed)
        kw = FTTransformer.get_default_kwargs(n_blocks=n_blocks)
        m = FTTransformer(n_cont_features=Xa.shape[1], cat_cardinalities=[], d_out=1, **kw)
        opt = torch.optim.AdamW(m.make_parameter_groups(), lr=1e-4, weight_decay=1e-5)
        pw = torch.tensor((ya == 0).sum() / max((ya == 1).sum(), 1), dtype=torch.float32)
        Xa_t, ya_t, Xb_t = map(torch.tensor, (Xa, ya.astype(np.float32), Xb))
        best, best_state, bad = -1, None, 0
        for ep in range(300):
            m.train()
            perm = torch.randperm(len(Xa_t))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Xa_t[idx], None).squeeze(1), ya_t[idx], pos_weight=pw)
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                auc = roc_auc_score(yb, m(Xb_t, None).squeeze(1).numpy())
            if auc > best + 1e-4:
                best, bad, best_state = auc, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 25: break
        m.load_state_dict(best_state)
        return m, best

    def fit(self, X, y):
        Xp = self._prep_fit(X)
        a, b = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=self.seed)
        if self.kind == "FT-Transformer":
            res = [(nb, *self._train_ftt(Xp[a], y[a], Xp[b], y[b], nb)) for nb in (1, 3)]
            self.best = max(res, key=lambda r: r[2])
            self.model = self.best[1]; self.params = dict(n_blocks=self.best[0])
        else:
            res = []
            for nd in (8, 16):
                m = TabNetClassifier(n_d=nd, n_a=nd, n_steps=3, seed=self.seed, verbose=0,
                                     optimizer_params=dict(lr=2e-2))
                w = np.where(y[a] == 1, (y[a] == 0).sum() / (y[a] == 1).sum(), 1.0)
                m.fit(Xp[a], y[a], eval_set=[(Xp[b], y[b])], eval_metric=["auc"], max_epochs=200,
                      patience=25, batch_size=64, virtual_batch_size=32, weights=0)
                res.append((nd, m, m.best_cost))
            self.best = max(res, key=lambda r: r[2])
            self.model = self.best[1]; self.params = dict(n_d=self.best[0])
        return self

    def predict_proba(self, X):
        Xp = self.pre.transform(X).astype(np.float32)
        if self.kind == "FT-Transformer":
            self.model.eval()
            with torch.no_grad():
                z = self.model(torch.tensor(Xp), None).squeeze(1).numpy()
            p = 1 / (1 + np.exp(-z))
            return np.c_[1 - p, p]
        return self.model.predict_proba(Xp)


# ---------------- RASG-Net tuning --------------------------------------------------------
RASG_GRID = dict(epochs=[100, 150, 250], wd=[1e-3, 1e-2])


def tune_rasg(X, imp, y, idx, seed, pad):
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    best, best_auc = None, -1
    for p in grid_iter(RASG_GRID):
        aucs = []
        for a, b in skf.split(idx, y[idx]):
            ia, ib = idx[a], idx[b]
            sc = Scaler().fit(X.iloc[ia])
            m, c = rasg.fit_ensemble(seed, *encode(X.iloc[ia], imp.iloc[ia], sc), y[ia], n_members=1, pad_to=pad, **p)
            o = rasg.predict_ensemble(m, c, *encode(X.iloc[ib], imp.iloc[ib], sc))
            aucs.append(roc_auc_score(y[ib], o["logit"].mean(0)))
        if np.mean(aucs) > best_auc:
            best, best_auc = p, np.mean(aucs)
    return best


ABLATIONS = {
    "RASG (single model)": {},
    "w/o gate (uniform weights)": dict(gate=False),
    "w/o reliability signals": dict(signals=(0, 0, 0, 0, 0)),
    "w/o cross-source consistency": dict(signals=(1, 1, 1, 1, 0)),
    "w/o source dropout": dict(src_dropout=0.0),
    "w/o corruption augmentation": dict(corrupt=0.0),
    "embedding fusion": dict(fusion="embed"),
}


def main():
    X, imp, y, audit = data()
    F = folds(y)
    pad = max(len(f["fit"]) for f in F)
    pad_inner = pad
    SC = scenario_list()
    out = dict(y=y, folds=F, scenarios=[s[0] for s in SC], audit=audit, preds={}, params={})
    P = out["preds"]
    t0 = time.time()
    for f in F:
        k = f["k"]
        Xf, Xc, Xt = X.iloc[f["fit"]], X.iloc[f["cal"]], X.iloc[f["te"]]
        If, Ic, It = imp.iloc[f["fit"]], imp.iloc[f["cal"]], imp.iloc[f["te"]]
        yf = y[f["fit"]]
        pw = float((yf == 0).sum() / (yf == 1).sum())
        sc = Scaler().fit(Xf)
        enc_fit, enc_cal = encode(Xf, If, sc), encode(Xc, Ic, sc)
        tests = []
        for si, (name, cfg) in enumerate(SC):
            rng = np.random.default_rng(10_000 * k + si)
            Xs, Is, noise = apply_scenario(Xt, It, cfg, rng)
            Xs_raw = Xs if noise is None else Xs + np.nan_to_num(noise) * sc.scale
            tests.append((name, Xs_raw, encode(Xs, Is, sc, extra_noise=noise)))
        # --- RASG-Net: nested tuning then 5-member ensemble ---------------------------
        best = tune_rasg(X, imp, y, f["fit"], k, pad_inner)
        out["params"][("RASG-Net", k)] = best
        mem, c = rasg.fit_ensemble(k, *enc_fit, yf, n_members=5, pad_to=pad, **best)
        P[("RASG-Net (ensemble)", k, "cal")] = rasg.predict_ensemble(mem, c, *enc_cal)
        for name, _, enc in tests:
            P[("RASG-Net (ensemble)", k, name)] = rasg.predict_ensemble(mem, c, *enc)
        if k < N_SPLITS:
            with open(f"{RESULTS}/rasg_fold{k}.pkl", "wb") as fh:
                pickle.dump(dict(members=[{a: np.asarray(b) for a, b in m.items()} for m in mem],
                                 cfg=c, med=sc.med, scale=sc.scale), fh)
        for an, cfg in ABLATIONS.items():
            m1, c1 = rasg.fit_ensemble(k + 7, *enc_fit, yf, n_members=1, pad_to=pad, **{**best, **cfg})
            for name, _, enc in tests:
                o = rasg.predict_ensemble(m1, c1, *enc)
                P[(an, k, name)] = dict(logit=o["logit"], w=o["w"], m=o["m"])
        # --- existing techniques, each tuned inside the fit rows -------------------------
        models = {}
        for bn, (make, grid) in GRIDS.items():
            extra = dict(pw=pw) if bn == "XGBoost" else None
            mdl, bp = tune_sklearn(make, grid, Xf, yf, k, extra)
            models[bn] = mdl; out["params"][(bn, k)] = bp
        models["Stacked ensemble"] = stacked().fit(Xf, yf)
        if HAVE_TORCH:
            for kind in ("TabNet", "FT-Transformer"):
                m = TorchTabular(kind, k).fit(Xf, yf)
                models[kind] = m; out["params"][(kind, k)] = m.params
        for bn, mdl in models.items():
            P[(bn, k, "cal")] = mdl.predict_proba(Xc)[:, 1]
            for name, Xs_raw, _ in tests:
                P[(bn, k, name)] = mdl.predict_proba(Xs_raw)[:, 1]
        print(f"fold {k+1}/{len(F)} done  {time.time()-t0:.0f}s  RASG {best}", flush=True)
    with open(f"{RESULTS}/preds.pkl", "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    main()
