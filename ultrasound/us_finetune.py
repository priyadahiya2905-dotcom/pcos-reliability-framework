"""
PCOS ultrasound track — complete pipeline with END-TO-END FINE-TUNING (run on a GPU).

What it does (one command, resumable):
  1. Builds the same clip-aware folds as the frozen-feature analysis (official split + group-aware CV),
     using results/image_index_with_groups.csv from dedup.py.
  2. Fine-tunes existing techniques (Objective 4): ResNet-50, DenseNet-121, VGG-16-BN, Inception-v3,
     MobileNetV2, ViT-S/16 — standard transfer learning, one model each.
  3. Fine-tunes the proposed UA-PCOSNet: EfficientNet-B0, ultrasound augmentation (speckle, gain,
     rotation, crop), clip weighting (1/sqrt(clip size)) and a 5-member deep ensemble.
  4. Predicts on calibration rows, clean test images and 3 corrupted versions (speckle, blur, low gain),
     plus penultimate features for an out-of-distribution (Mahalanobis) score.
  5. Analysis: official vs group-aware AUROC, significance tests, robustness, temperature scaling,
     clip-aware Mondrian conformal prediction, three-tier accept/refer/abstain, risk-coverage.
  6. Explainability for UA-PCOSNet: Grad-CAM (pytorch-grad-cam) + occlusion, deletion faithfulness,
     parameter-randomisation sanity check, stability, report cards.

Every trained model's predictions are saved as soon as it finishes; re-running the script skips
finished work, so a Colab disconnect only loses the model in progress.

Usage
-----
    pip install torch torchvision timm grad-cam scikit-learn scipy pandas matplotlib pillow openpyxl
    python us_finetune.py --data_root "/path/to/zenodo" --label pco
    python us_finetune.py --data_root "/path/to/zenodo" --label abnormal
    python us_finetune.py --data_root ... --smoke          # 2-minute end-to-end test on a tiny subset

--data_root is the folder that contains "updated train dataset", "updated test dataset" and
"ultrasound_track/results/image_index_with_groups.csv".
"""
import argparse, json, os, pickle, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
import timm
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score, f1_score,
                             matthews_corrcoef, brier_score_loss)
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
warnings.filterwarnings("ignore")

# ============================== configuration =====================================
p = argparse.ArgumentParser()
p.add_argument("--data_root", required=True)
p.add_argument("--label", default="pco", choices=["pco", "abnormal"])
p.add_argument("--out", default=None, help="output folder (default: <data_root>/ultrasound_track/finetuned_<label>)")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--members", type=int, default=5, help="UA-PCOSNet ensemble size")
p.add_argument("--group_folds", type=int, default=5)
p.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows; images are cached in RAM)")
p.add_argument("--skip_baselines", action="store_true")
p.add_argument("--no_pretrained", action="store_true", help="only for offline testing")
p.add_argument("--smoke", action="store_true", help="tiny end-to-end test (CPU ok)")
p.add_argument("--folds_file", default=None, help="fold file (default: ultrasound_track/results/folds_<label>.json)")
p.add_argument("--protocols", default="official,group", help="which fold protocols to run, e.g. 'group'")
p.add_argument("--models", default=None, help="comma-separated subset of baselines to run, e.g. 'ResNet-50,ViT-S/16'")
p.add_argument("--seed", type=int, default=2026, help="training / augmentation seed (2026 = original run)")
p.add_argument("--severity", action="store_true",
               help="after the analysis, run the graded-severity test of the tier rules and quality gate "
                    "(uses the saved UA-PCOSNet members; no training)")
A = p.parse_args()

SEED = A.seed
PROPOSED = ("UA-PCOSNet", "efficientnet_b0")
BASELINES = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121", "VGG-16-BN": "vgg16_bn",
             "Inception-v3": "inception_v3", "MobileNetV2": "mobilenetv2_100", "ViT-S/16": "vit_small_patch16_224"}
CORRUPTIONS = ["speckle", "blur", "low_gain"]
VIEWS = ["clean"] + CORRUPTIONS
VIEW_ID = {"clean": 0, "speckle": 101, "blur": 202, "low_gain": 303, "mild_speckle": 404}
ALPHA = 0.10
# graded severity levels (mild, moderate, severe); 'severe' equals the main-analysis corruption
SEVERITY = {"blur": [1.0, 2.0, 4.0], "speckle": [0.10, 0.25, 0.50], "low_gain": [(.75, .85), (.55, .70), (.35, .50)]}
LEVEL_NAMES = ["mild", "moderate", "severe"]
for _i, (_k, _lv) in enumerate(SEVERITY.items()):
    for _j in range(3): VIEW_ID[f"{_k}@{_j}"] = 500 + 10 * _i + _j
if A.models is not None:
    BASELINES = {k: v for k, v in BASELINES.items() if k in [m.strip() for m in A.models.split(",") if m.strip()]}
if A.smoke:
    A.epochs, A.members, A.group_folds, A.batch = 1, 2, 2, 8
    BASELINES = {"ResNet-50": "resnet18"}

ROOT = Path(A.data_root)
OUT = Path(A.out) if A.out else ROOT / "ultrasound_track" / f"finetuned_{A.label}{'_smoke' if A.smoke else ''}"
(OUT / "preds").mkdir(parents=True, exist_ok=True); (OUT / "models").mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
AMP = DEV == "cuda"
print(f"device={DEV}  label={A.label}  out={OUT}", flush=True)

# ============================== data & folds ======================================
df = pd.read_csv(ROOT / "ultrasound_track" / "results" / "image_index_with_groups.csv")
df["path"] = df.path.str.replace(r"^data/", "", regex=True).map(lambda s: str(ROOT / s))
if A.smoke:
    keep = df.groupby("group").head(1)
    df = pd.concat([keep[keep[A.label] == 1].head(40), keep[keep[A.label] == 0].head(60)]).reset_index(drop=True)
y = df[A.label].to_numpy().astype(int)
G = df.group.to_numpy()


def make_folds():
    """Use the fixed fold file (identical to the frozen-feature analysis on every machine and every
    scikit-learn version). Only the smoke test, which uses a subset, computes folds on the fly."""
    ff = Path(A.folds_file) if A.folds_file else ROOT / "ultrasound_track" / "results" / f"folds_{A.label}.json"
    protos = [x.strip() for x in A.protocols.split(",")]
    if not A.smoke:
        if not ff.exists():
            raise SystemExit(f"Missing {ff}. Copy folds_pco.json / folds_abnormal.json into ultrasound_track/results/.")
        J = json.load(open(ff))
        assert J["n_images"] == len(df), "fold file does not match image_index_with_groups.csv"
        F = [dict(proto=f["proto"], k=f["k"], fit=np.array(f["fit"]), cal=np.array(f["cal"]), te=np.array(f["te"]))
             for f in J["folds"] if f["proto"] in protos and (f["proto"] != "group" or f["k"] < A.group_folds)]
        print(f"folds from {ff.name}: {[(f['proto'], f['k']) for f in F]}", flush=True)
        for f in F:   # safety: no clip may appear in two parts of a fold
            assert not (set(G[f["fit"]]) & set(G[f["te"]])) or f["proto"] == "official"
        return F
    F = []
    tr = np.where(df.split == "train")[0]; te = np.where(df.split == "test")[0]
    if len(te) and len(np.unique(y[te])) == 2:
        fi, ci = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(tr, y[tr], G[tr]))
        F.append(dict(proto="official", k=0, fit=tr[fi], cal=tr[ci], te=te))
    sg = StratifiedGroupKFold(A.group_folds, shuffle=True, random_state=SEED)
    for k, (a, b) in enumerate(sg.split(np.zeros(len(y)), y, G)):
        fi, ci = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + k).split(a, y[a], G[a]))
        F.append(dict(proto="group", k=k, fit=a[fi], cal=a[ci], te=b))
    return F


FOLDS = make_folds()


def clip_weights(idx):
    gs = pd.Series(G).map(pd.Series(G).value_counts()).to_numpy()[idx]
    w = 1 / np.sqrt(gs); return w / w.mean()


# ============================== image pipeline ====================================
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


CACHE_SIZE = 299


def build_cache():
    """Load every image once (grayscale, 299x299, uint8) into RAM and save it as .npy, so training never
    waits for the disk. ~420 MB for all 4,668 images; reused by every later run."""
    name = f"image_cache_{CACHE_SIZE}_{len(df)}{'_smoke' if A.smoke else ''}.npy"
    f = ROOT / "ultrasound_track" / name
    if f.exists():
        arr = np.load(f)
        if len(arr) == len(df): return arr
    print(f"building image cache ({len(df)} images) -> {f}", flush=True)
    arr = np.stack([np.asarray(Image.open(p).convert("L").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)) for p in df.path])
    np.save(f, arr)
    return arr


CACHE = build_cache()


def load_gray(j, size):
    im = Image.fromarray(CACHE[int(j)])
    return im if size == CACHE_SIZE else im.resize((size, size), Image.BILINEAR)


def us_augment(im, rng, strong):
    """strong = UA-PCOSNet ultrasound augmentation; weak = flip/rotate (standard transfer learning)."""
    im = im.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR)
    if rng.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if strong:
        s = im.size[0]; w = int(s * rng.uniform(.85, 1.0)); x0, y0 = rng.integers(0, s - w + 1, 2)
        im = im.crop((x0, y0, x0 + w, y0 + w)).resize((s, s), Image.BILINEAR)
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(.7, 1.3))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(.8, 1.2))
        a = np.asarray(im, np.float32) * (1 + rng.normal(0, rng.uniform(0, .15), (s, s)))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im


def corrupt(im, kind, rng):
    a = np.asarray(im, np.float32)
    if "@" in kind:                                    # graded severity, e.g. "blur@0" = mild blur
        base, j = kind.split("@"); lv = SEVERITY[base][int(j)]
        if base == "speckle": a = a * (1 + rng.normal(0, lv, a.shape))
        elif base == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(lv)), np.float32)
        else: a = (a - a.mean()) * lv[0] + a.mean() * lv[1]
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "speckle": a = a * (1 + rng.normal(0, .5, a.shape))
    elif kind == "mild_speckle": a = a * (1 + rng.normal(0, .05, a.shape))   # used only for the stability check
    elif kind == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(4)), np.float32)
    elif kind == "low_gain": a = (a - a.mean()) * .35 + a.mean() * .5
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def to_tensor(im):
    a = np.asarray(im, np.float32)[..., None].repeat(3, -1) / 255.0
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


class DS(Dataset):
    def __init__(s, idx, size, train=False, strong=False, view="clean", w=None):
        s.idx, s.size, s.train, s.strong, s.view = np.asarray(idx), size, train, strong, view
        s.w = np.ones(len(s.idx), np.float32) if w is None else w.astype(np.float32)
    def __len__(s): return len(s.idx)
    def __getitem__(s, i):
        j = int(s.idx[i]); im = load_gray(j, s.size)
        rng = np.random.default_rng((SEED * 7919 + j * 31 + VIEW_ID.get(s.view, 0)) if not s.train else None)
        if s.train: im = us_augment(im, rng, s.strong)
        elif s.view != "clean": im = corrupt(im, s.view, rng)
        return to_tensor(im), float(y[j]), float(s.w[i])


def input_size(arch):
    return 299 if arch.startswith("inception") else 224


# ============================== training / prediction =============================
def build(arch):
    return timm.create_model(arch, pretrained=not A.no_pretrained, num_classes=1, drop_rate=.2)


def train(arch, fit, seed, strong, weighted):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(arch).to(DEV)
    size = input_size(arch)
    w = clip_weights(fit) if weighted else None
    dl = DataLoader(DS(fit, size, train=True, strong=strong, w=w), A.batch, shuffle=True,
                    num_workers=A.workers, drop_last=len(fit) > A.batch, pin_memory=AMP)
    lr = 1e-4 if arch.startswith(("vit", "vgg")) else 3e-4
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=A.epochs * len(dl))
    pw = torch.tensor(float((y[fit] == 0).sum() / max((y[fit] == 1).sum(), 1)), device=DEV)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    for ep in range(A.epochs):
        m.train()
        for x, t, wt in dl:
            x, t, wt = x.to(DEV), t.float().to(DEV), wt.float().to(DEV)
            with torch.autocast("cuda", enabled=AMP):
                out = m(x)
                out = out[0] if isinstance(out, tuple) else out
                loss = (nn.functional.binary_cross_entropy_with_logits(out.squeeze(1).float(), t, pos_weight=pw,
                                                                       reduction="none") * wt).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, idx, arch, view="clean", feats=False):
    dl = DataLoader(DS(idx, input_size(arch), view=view), 64, num_workers=A.workers)
    L, Fe = [], []
    for x, _, _ in dl:
        x = x.to(DEV)
        with torch.autocast("cuda", enabled=AMP):
            f = m.forward_head(m.forward_features(x), pre_logits=True)
            z = m.get_classifier()(f) if not isinstance(m.get_classifier(), nn.Identity) else f
        L.append(z.squeeze(1).float().cpu().numpy())
        if feats: Fe.append(f.float().cpu().numpy())
    return (np.concatenate(L), np.concatenate(Fe)) if feats else np.concatenate(L)


def ood_fit(F):
    """PCA (<=32 components) + Ledoit-Wolf shrinkage Gaussian fitted on features F; returns a Mahalanobis scorer."""
    k = int(max(1, min(32, F.shape[0] // 10, F.shape[1])))
    pca = PCA(k, random_state=SEED).fit(F); lw = LedoitWolf().fit(pca.transform(F))
    return lambda X: np.sqrt(np.maximum(lw.mahalanobis(pca.transform(X)), 0))


def ood_scores(fcal, cal_idx, ftest):
    """Out-of-distribution scores with out-of-sample calibration.
    v1 fitted the Gaussian on all calibration features (1,280-D, ~900 images) and took the 99th percentile of the
    same, in-sample, distances: test distances are then systematically larger and most test images were flagged.
    v2 cross-fits: the calibration images are split into two clip-disjoint halves, each half is scored by the model
    fitted on the other half, and test images get the average of the two half-model scores, so calibration and test
    scores are both out-of-sample and the 99th-percentile threshold flags about 1% of in-distribution images."""
    g = G[cal_idx]; ug = np.unique(g)
    half = set(np.random.default_rng(SEED).permutation(ug)[: len(ug) // 2]); a = np.array([x in half for x in g])
    fa, fb = ood_fit(fcal[a]), ood_fit(fcal[~a])
    oc = np.empty(len(g)); oc[~a] = fa(fcal[~a]); oc[a] = fb(fcal[a])
    return oc, {v: (fa(X) + fb(X)) / 2 for v, X in ftest.items()}


def run_model(name, arch, f, n_members, strong, weighted, keep_models=False):
    tag = f"{f['proto']}_{f['k']}_{name.replace('/', '-')}"
    out = OUT / "preds" / f"{tag}.npz"
    if out.exists():
        return
    t0 = time.time()
    R = {f"{v}": [] for v in ["cal"] + VIEWS}; Fc, Ft = [], {v: [] for v in VIEWS}
    for i in range(n_members):
        m = train(arch, f["fit"], SEED + 100 * f["k"] + i, strong, weighted)
        z, fc = predict(m, f["cal"], arch, feats=True); R["cal"].append(z); Fc.append(fc)
        for v in VIEWS:
            z, ft = predict(m, f["te"], arch, v, feats=True); R[v].append(z); Ft[v].append(ft)
        if keep_models and f["proto"] == "group":
            torch.save(m.state_dict(), OUT / "models" / f"{tag}_m{i}.pt")
        del m
        if DEV == "cuda": torch.cuda.empty_cache()
    # out-of-distribution score (v2): Mahalanobis distance of the member-averaged penultimate features
    oc, ot = ood_scores(np.mean(Fc, 0), f["cal"], {v: np.mean(Ft[v], 0) for v in VIEWS})
    np.savez_compressed(out, **{f"logit_{k}": np.stack(v) for k, v in R.items()},
                        ood_cal=oc, **{f"ood_{v}": ot[v] for v in VIEWS}, ood_version=2)
    print(f"  {tag}: {time.time() - t0:.0f}s", flush=True)


print(f"{len(FOLDS)} folds; training...", flush=True)
for f in FOLDS:
    print(f"[{f['proto']} fold {f['k']}] fit={len(f['fit'])} cal={len(f['cal'])} test={len(f['te'])}", flush=True)
    run_model(PROPOSED[0], PROPOSED[1], f, A.members, strong=True, weighted=True, keep_models=True)
    if not A.skip_baselines:
        for name, arch in BASELINES.items():
            run_model(name, arch, f, 1, strong=False, weighted=False)

# ---- upgrade OOD scores of runs made with v1 (no retraining: re-uses the saved UA-PCOSNet members) ----
for f in [f for f in FOLDS if f["proto"] == "group"]:
    pf = OUT / "preds" / f"group_{f['k']}_UA-PCOSNet.npz"
    d = dict(np.load(pf))
    if int(d.get("ood_version", 1)) >= 2: continue
    paths = [OUT / "models" / f"group_{f['k']}_UA-PCOSNet_m{i}.pt" for i in range(A.members)]
    if not all(p.exists() for p in paths):
        print(f"  WARNING: saved models missing for group fold {f['k']}; OOD scores not upgraded"); continue
    t0 = time.time(); Fc, Ft, zc = [], {v: [] for v in VIEWS}, []
    for p in paths:
        m = build(PROPOSED[1]); m.load_state_dict(torch.load(p, map_location="cpu")); m = m.to(DEV).eval()
        z, fc = predict(m, f["cal"], PROPOSED[1], feats=True); Fc.append(fc); zc.append(z)
        for v in VIEWS: Ft[v].append(predict(m, f["te"], PROPOSED[1], v, feats=True)[1])
        del m
    oc, ot = ood_scores(np.mean(Fc, 0), f["cal"], {v: np.mean(Ft[v], 0) for v in VIEWS})
    d.update(ood_cal=oc, **{f"ood_{v}": ot[v] for v in VIEWS}, ood_version=2)
    np.savez_compressed(pf, **d)
    print(f"  OOD scores upgraded for group fold {f['k']} ({time.time() - t0:.0f}s; logit check max diff "
          f"{np.abs(np.stack(zc) - d['logit_cal']).max():.3f})", flush=True)

# ============================== analysis ==========================================
sig = lambda z: 1 / (1 + np.exp(-z))
MODELS = [PROPOSED[0]] + ([] if A.skip_baselines else list(BASELINES))


def load(f, name):
    return np.load(OUT / "preds" / f"{f['proto']}_{f['k']}_{name.replace('/', '-')}.npz")


def ece(yy, pp, b=10):
    e, ed = 0., np.linspace(0, 1, b + 1)
    for lo, hi in zip(ed[:-1], ed[1:]):
        mk = (pp > lo) & (pp <= hi) if lo > 0 else pp <= hi
        if mk.any(): e += mk.mean() * abs(pp[mk].mean() - yy[mk].mean())
    return e


def metrics(yy, pp):
    yh = (pp >= .5).astype(int)
    return dict(AUROC=roc_auc_score(yy, pp), AUPRC=average_precision_score(yy, pp), Sens=recall_score(yy, yh),
                Spec=recall_score(1 - yy, 1 - yh), F1=f1_score(yy, yh), MCC=matthews_corrcoef(yy, yh),
                Brier=brier_score_loss(yy, pp), ECE=ece(yy, pp))


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(.05, 20), method="bounded").x


def cw(idx):
    g = G[idx]; _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True); return 1. / cnt[inv]


def conformal_q(pc, yc, w):
    """Clip-aware Mondrian split conformal (each video clip has total weight 1)."""
    q = {}
    for c in (0, 1):
        mk = yc == c; s = (1 - pc[mk]) if c == 1 else pc[mk]; ww = w[mk]
        o = np.argsort(s); s, ww = s[o], ww[o]
        lev = min(1., (1 - ALPHA) * (1 + 1 / max(ww.sum(), 1)))
        q[c] = 1. if lev >= 1 else s[min(np.searchsorted(np.cumsum(ww) / ww.sum(), lev), len(s) - 1)]
    return q


def nb_test(a, b, f0):
    d = a - b; J = len(d)
    if J < 2 or d.std() == 0: return float(d.mean()), float("nan")
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / J + len(f0["te"]) / len(f0["fit"])))
    return float(d.mean()), float(2 * stats.t.sf(abs(t), J - 1))


GF = [f for f in FOLDS if f["proto"] == "group"]
OFF = [f for f in FOLDS if f["proto"] == "official"]
rows, per = [], {}
for name in MODELS:
    r = {"Model": name}
    if OFF:
        d = load(OFF[0], name); r["Official AUROC (leaky)"] = roc_auc_score(y[OFF[0]["te"]], sig(d["logit_clean"]).mean(0))
    M = pd.DataFrame([metrics(y[f["te"]], sig(load(f, name)["logit_clean"]).mean(0)) for f in GF])
    per[name] = M
    for c in M: r[f"Group {c}"] = M[c].mean()
    r["Group AUROC SD"] = M.AUROC.std()
    for v in CORRUPTIONS:
        r[f"AUROC {v}"] = np.mean([roc_auc_score(y[f["te"]], sig(load(f, name)[f"logit_{v}"]).mean(0)) for f in GF])
    rows.append(r)
T1 = pd.DataFrame(rows); T1.to_csv(OUT / "table_performance.csv", index=False)
sigt = pd.DataFrame([dict(Comparison=f"UA-PCOSNet vs {b}", **dict(zip(["dAUROC", "p"], nb_test(per[MODELS[0]].AUROC.values, per[b].AUROC.values, GF[0]))))
                     for b in MODELS[1:]])
sigt.to_csv(OUT / "table_significance.csv", index=False)
print(T1.round(3).to_string(index=False)); print(sigt.round(4).to_string(index=False))

# ---- image-quality gate: sharpness, noise, contrast, brightness; acceptable range = central 99% of the CLEAN
#      calibration images of the fold (no degraded image is used to set any threshold) ----
from scipy import ndimage


def quality(idx, view):
    out = []
    for j in idx:
        im = load_gray(j, 224)
        if view != "clean": im = corrupt(im, view, np.random.default_rng(SEED * 7919 + int(j) * 31 + VIEW_ID[view]))
        a = np.asarray(im, np.float32)
        out.append((np.log(ndimage.laplace(a).var() + 1e-6), np.log((a - ndimage.gaussian_filter(a, 1)).std() + 1e-6),
                    np.log(a.std() + 1e-6), a.mean()))
    return np.array(out)


QFLAG, QLIM = {}, {}
for f in GF:
    qc = quality(f["cal"], "clean"); lo, hi = np.percentile(qc, .5, axis=0), np.percentile(qc, 99.5, axis=0)
    QLIM[f["k"]] = (lo, hi)
    for v in VIEWS:
        qt = quality(f["te"], v); QFLAG[(f["k"], v)] = ((qt < lo) | (qt > hi)).any(1)

# ---- three-tier decisions. Ensemble disagreement = SD of the member PROBABILITIES (v3; v2 used logits, whose SD is
#      largest for the most confident - and almost always correct - images). Variants: main (alpha 0.10 + quality
#      gate), no quality gate, alpha 0.05 (stricter error tolerance). ----
VARIANTS = {"main": (0.10, True), "no_quality_gate": (0.10, False), "alpha_0.05": (0.05, True)}
cp_rows, tier_rows, tier_recs, rc = [], [], [], {}
for name in MODELS:
    for f in GF:
        d = load(f, name); yc, yt = y[f["cal"]], y[f["te"]]
        zc = np.log(np.clip(sig(d["logit_cal"]).mean(0), 1e-6, 1 - 1e-6) / np.clip(1 - sig(d["logit_cal"]).mean(0), 1e-6, 1))
        T = fit_T(zc, yc); wt = cw(f["te"])
        ens = d["logit_cal"].shape[0] > 1
        if ens:
            sdc = sig(d["logit_cal"]).std(0); t_ref, t_abs = np.quantile(sdc, .9), np.quantile(sdc, .99)
        ood_thr = np.quantile(d["ood_cal"], .99)
        for vname, (alpha, gate) in VARIANTS.items():
            ALPHA = alpha; q = conformal_q(sig(zc / T), yc, cw(f["cal"]))
            for v in VIEWS:
                pm = sig(d[f"logit_{v}"]).mean(0); z = np.log(np.clip(pm, 1e-6, 1 - 1e-6) / np.clip(1 - pm, 1e-6, 1)); pc = sig(z / T)
                i1 = (1 - pc) <= q[1]; i0 = pc <= q[0]; size = i0.astype(int) + i1
                cov = np.where(yt == 1, i1, i0)
                tier = np.where(size == 2, "Refer", "Accept").astype(object)
                if ens:
                    sd = sig(d[f"logit_{v}"]).std(0)
                    tier[(sd > t_ref) & (tier == "Accept")] = "Refer"; tier[sd > t_abs] = "Abstain"
                    tier[d[f"ood_{v}"] > ood_thr] = "Abstain"
                if gate: tier[QFLAG[(f["k"], v)]] = "Abstain"
                tier[size == 0] = "Abstain"
                yhat = np.where(size == 1, i1.astype(int), (pc >= .5).astype(int)); acc = tier == "Accept"; wrong = (pc >= .5).astype(int) != yt
                tier_rows.append(dict(variant=vname, Model=name, fold=f["k"], view=v, accept=acc.mean(), refer=(tier == "Refer").mean(),
                                      abstain=(tier == "Abstain").mean(), error_all=wrong.mean(),
                                      error_accepted=(yhat[acc] != yt[acc]).mean() if acc.any() else np.nan,
                                      errors_deferred=(wrong & ~acc).sum() / max(wrong.sum(), 1)))
                if vname != "main": continue
                cp_rows.append(dict(Model=name, fold=f["k"], view=v, T=T, ECE_before=ece(yt, pm), ECE_after=ece(yt, pc),
                                    coverage=cov.mean(), coverage_clip=(cov * wt).sum() / wt.sum(), set_size=size.mean()))
                if name == MODELS[0]:
                    for i, j in enumerate(f["te"]):
                        tier_recs.append(dict(image=int(j), file=df.file[j], fold=f["k"], view=v, y=int(yt[i]), p=float(pc[i]), tier=tier[i],
                                              quality_flag=bool(QFLAG[(f["k"], v)][i]),
                                              set="{" + ",".join(s for s, inc in (("negative", i0[i]), ("positive", i1[i])) if inc) + "}"))
                if v == "clean":
                    o = np.argsort(-np.maximum(pc, 1 - pc)); risk = np.cumsum(wrong[o]) / np.arange(1, len(yt) + 1)
                    rc.setdefault(name, []).append(np.interp(np.linspace(.05, 1, 96), np.arange(1, len(yt) + 1) / len(yt), risk))
ALPHA = 0.10
TV = pd.DataFrame(tier_rows).groupby(["variant", "Model", "view"], sort=False).mean(numeric_only=True).drop(columns="fold")
TV.to_csv(OUT / "table_three_tier_variants.csv")
CP = pd.DataFrame(cp_rows).groupby(["Model", "view"]).mean(numeric_only=True).drop(columns="fold")
TI = TV.loc["main"]
CP.to_csv(OUT / "table_calibration_conformal.csv"); TI.to_csv(OUT / "table_three_tier.csv")
pd.DataFrame(tier_recs).to_csv(OUT / "image_tiers_UA-PCOSNet.csv", index=False)
aurc = {m: float(np.mean([np.trapezoid(c, np.linspace(.05, 1, 96)) for c in v])) for m, v in rc.items()}
json.dump(dict(AURC=aurc), open(OUT / "summary_selective.json", "w"), indent=1)
print(CP.round(3).to_string()); print(TI.round(3).to_string()); print("AURC", aurc)
print(TV.xs(MODELS[0], level="Model").round(3).to_string())

# ============================== explainability (UA-PCOSNet) ========================
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt


def last_conv(m):
    convs = [mod for mod in m.modules() if isinstance(mod, nn.Conv2d)]
    return convs[-1]


class Ens(nn.Module):
    def __init__(s, ms): super().__init__(); s.ms = nn.ModuleList(ms)
    def forward(s, x): return torch.stack([m(x) for m in s.ms]).mean(0)


def load_members(f):
    ms = []
    for i in range(A.members):
        pth = OUT / "models" / f"group_{f['k']}_UA-PCOSNet_m{i}.pt"
        if pth.exists():
            m = build(PROPOSED[1]); m.load_state_dict(torch.load(pth, map_location="cpu")); ms.append(m.to(DEV).eval())
    return ms


def batch_tensor(idx, view="clean", rng=None):
    ims = [load_gray(j, 224) for j in idx]
    if view != "clean": ims = [corrupt(im, view, rng) for im in ims]
    return torch.stack([to_tensor(im) for im in ims]), np.stack([np.asarray(im) for im in ims])


@torch.no_grad()
def score(model, X, sign):
    return sign * model(X.to(DEV)).squeeze(1).float().cpu().numpy()


def cams(ms, X, sign):
    out = []
    for m in ms:
        with GradCAM(model=m, target_layers=[last_conv(m)]) as cam:
            tg = [BinaryClassifierOutputTarget(int(s > 0)) for s in sign]
            out.append(cam(input_tensor=X.to(DEV), targets=tg))
    return np.mean(out, 0)


def deletion(model, X, raw, maps, sign, steps=(0, .05, .1, .2, .3, .4, .5)):
    blurred = [np.asarray(Image.fromarray(r).filter(ImageFilter.GaussianBlur(8))) for r in raw]
    curve = []
    for fr in steps:
        Xs = []
        for n in range(len(raw)):
            a = raw[n].copy()
            if fr > 0:
                mk = maps[n] >= np.quantile(maps[n], 1 - fr); a[mk] = blurred[n][mk]
            Xs.append(to_tensor(Image.fromarray(a)))
        curve.append(sig(score(model, torch.stack(Xs), sign)))
    curve = np.array(curve); return np.trapezoid(curve, x=np.array(steps) / .5, axis=0), curve.mean(1)


def occlusion(model, raw, sign, P=32):
    base = score(model, torch.stack([to_tensor(Image.fromarray(r)) for r in raw]), sign)
    blurred = [np.asarray(Image.fromarray(r).filter(ImageFilter.GaussianBlur(8))) for r in raw]
    M = np.zeros((len(raw), 224 // P, 224 // P))
    for i in range(224 // P):
        for j in range(224 // P):
            Xs = []
            for n, r in enumerate(raw):
                a = r.copy(); a[i * P:(i + 1) * P, j * P:(j + 1) * P] = blurred[n][i * P:(i + 1) * P, j * P:(j + 1) * P]
                Xs.append(to_tensor(Image.fromarray(a)))
            M[:, i, j] = base - score(model, torch.stack(Xs), sign)
    return np.stack([np.asarray(Image.fromarray(m.astype(np.float32)).resize((224, 224), Image.BILINEAR)) for m in M])


print("explainability...", flush=True)
rng = np.random.default_rng(3)
dels, san, stab, agree, store = {}, [], [], [], []
n_per = 4 if A.smoke else 20
for f in GF:
    ms = load_members(f)
    if not ms: continue
    ens = Ens(ms).eval()
    t = pd.DataFrame(dict(i=f["te"], g=G[f["te"]], y=y[f["te"]])).drop_duplicates("g")
    pick = np.concatenate([t[t.y == c].sample(min(n_per, (t.y == c).sum()), random_state=f["k"]).i.to_numpy() for c in (1, 0)])
    for b0 in range(0, len(pick), 8):
        idx = pick[b0:b0 + 8]; X, raw = batch_tensor(idx)
        with torch.no_grad(): z = ens(X.to(DEV)).squeeze(1).float().cpu().numpy()
        sign = np.where(z >= 0, 1., -1.)
        gc = cams(ms, X, sign); oc = occlusion(ens, raw, sign)
        yy, xx = np.mgrid[:224, :224]; cen = np.repeat(np.exp(-((yy - 112) ** 2 + (xx - 112) ** 2) / 5000.)[None], len(idx), 0)
        rnd = np.stack([np.asarray(Image.fromarray(rng.random((7, 7)).astype(np.float32)).resize((224, 224))) for _ in idx])
        for nm, mp in [("Grad-CAM (proposed)", gc), ("Occlusion", oc), ("Centre prior", cen), ("Random", rnd)]:
            a_, cv = deletion(ens, X, raw, mp, sign); dels.setdefault(nm, []).append((a_, cv))
        # sanity: re-initialise the classifier head and the last block (cascading randomisation)
        rnd_ms = []
        for m in ms[:1]:
            mr = build(PROPOSED[1]); mr.load_state_dict(m.state_dict())
            for mod in list(mr.modules())[-12:]:
                if hasattr(mod, "reset_parameters"): mod.reset_parameters()
            rnd_ms.append(mr.to(DEV).eval())
        gr = cams(rnd_ms, X, sign)
        san += [stats.spearmanr(a.ravel()[::16], b.ravel()[::16])[0] for a, b in zip(gc, gr)]
        Xn, _ = batch_tensor(idx, "mild_speckle", np.random.default_rng(1))
        gn = cams(ms, Xn, sign)
        stab += [stats.spearmanr(a.ravel()[::16], b.ravel()[::16])[0] for a, b in zip(gc, gn)]
        agree += [stats.spearmanr(a.ravel()[::16], b.ravel()[::16])[0] for a, b in zip(gc, oc)]
        for n, j in enumerate(idx): store.append((int(j), gc[n], oc[n], float(sig(z[n]))))
summary = dict(n_images=len(store),
               deletion_auc={k: float(np.mean(np.concatenate([a for a, _ in v]))) for k, v in dels.items()},
               sanity_randomised_spearman=float(np.nanmean(san)) if san else None,
               stability_spearman=float(np.nanmean(stab)) if stab else None,
               gradcam_vs_occlusion_spearman=float(np.nanmean(agree)) if agree else None)
json.dump(summary, open(OUT / "summary_explain.json", "w"), indent=1); print(json.dumps(summary, indent=1))
if dels:
    np.savez(OUT / "explain_deletion_per_image.npz", **{k: np.concatenate([a for a, _ in v]) for k, v in dels.items()},
             sanity=np.array(san), stability=np.array(stab))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# leakage + robustness figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
yy_ = np.arange(len(T1))
if "Official AUROC (leaky)" in T1:
    ax[0].hlines(yy_, T1["Group AUROC"], T1["Official AUROC (leaky)"], color="#CBD5E1", lw=3)
    ax[0].scatter(T1["Official AUROC (leaky)"], yy_, color="#B91C1C", label="Official split", zorder=3)
ax[0].scatter(T1["Group AUROC"], yy_, color="#1D4ED8", label="Group-aware", zorder=3)
ax[0].set_yticks(yy_); ax[0].set_yticklabels(T1.Model); ax[0].invert_yaxis(); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_xlabel("AUROC"); ax[0].set_title("Fine-tuned models: official vs group-aware")
for n_, r in T1.iterrows():
    ax[1].plot(VIEWS, [r["Group AUROC"]] + [r[f"AUROC {v}"] for v in CORRUPTIONS], marker="o",
               lw=2.4 if r.Model == MODELS[0] else 1.1, color="#C2410C" if r.Model == MODELS[0] else None, label=r.Model)
ax[1].set_ylabel("AUROC (group-aware)"); ax[1].set_title("Robustness to image degradation"); ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_performance.png", dpi=200); plt.close(fig)
# report cards
tc = pd.DataFrame(tier_recs); tc = tc[tc.view == "clean"].set_index("image")
S = {j: (g, o, pp) for j, g, o, pp in store}
picks = []
for cond in [(tc.tier == "Accept") & (tc.y == 1), (tc.tier == "Accept") & (tc.y == 0), (tc.tier != "Accept")]:
    c = tc[cond & tc.index.isin(list(S))]
    if len(c): picks.append(int(c.index[0]))
if picks:
    fig, axs = plt.subplots(len(picks), 3, figsize=(7.6, 2.95 * len(picks)), squeeze=False)
    for r_, j in enumerate(picks):
        g_, o_, _ = S[j]; t_ = tc.loc[j]; im = np.asarray(load_gray(j, 224))
        for a in axs[r_]: a.imshow(im, cmap="gray"); a.axis("off")
        axs[r_, 1].imshow(g_, cmap="inferno", alpha=.45); axs[r_, 2].imshow(o_, cmap="viridis", alpha=.45)
        axs[r_, 0].set_title(f"{df.file[j]} — true {'positive' if t_.y else 'negative'}", fontsize=8)
        axs[r_, 1].set_title("Grad-CAM", fontsize=8); axs[r_, 2].set_title("Occlusion", fontsize=8)
        axs[r_, 1].text(112, 240, f"P = {t_.p:.2f} · set {t_.set} · {t_.tier.upper()}", ha="center", va="top", fontsize=8)
    fig.savefig(OUT / "fig_report_cards.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ============================== graded-severity test (--severity) ===================
if A.severity:
    print("graded-severity test (frozen v3 rules, saved UA-PCOSNet members)...", flush=True)
    SV = ["clean"] + [f"{k}@{j}" for k in SEVERITY for j in range(3)]
    lg_ = lambda pp: np.log(np.clip(pp, 1e-6, 1 - 1e-6) / np.clip(1 - pp, 1e-6, 1))

    def tiers_v3(pc, q, sd, t_ref, t_abs, ood, ood_thr, flag):
        i1 = (1 - pc) <= q[1]; i0 = pc <= q[0]; size = i0.astype(int) + i1
        t = np.where(size == 2, "Refer", "Accept").astype(object)
        t[(sd > t_ref) & (t == "Accept")] = "Refer"; t[sd > t_abs] = "Abstain"; t[ood > ood_thr] = "Abstain"
        if flag is not None: t[flag] = "Abstain"
        t[size == 0] = "Abstain"
        return t, np.where(size == 1, i1.astype(int), (pc >= .5).astype(int))

    srows = []
    for f in GF:
        paths = [OUT / "models" / f"group_{f['k']}_UA-PCOSNet_m{i}.pt" for i in range(A.members)]
        if not all(p_.exists() for p_ in paths):
            print(f"  WARNING: saved members missing for group fold {f['k']}; skipped", flush=True); continue
        t0 = time.time(); yc, yt = y[f["cal"]], y[f["te"]]
        Fc, Lc, L, Ft = [], [], {v: [] for v in SV}, {v: [] for v in SV}
        for p_ in paths:
            m = build(PROPOSED[1]); m.load_state_dict(torch.load(p_, map_location="cpu")); m = m.to(DEV).eval()
            z, fc = predict(m, f["cal"], PROPOSED[1], feats=True); Lc.append(z); Fc.append(fc)
            for v in SV:
                z, ft = predict(m, f["te"], PROPOSED[1], v, feats=True); L[v].append(z); Ft[v].append(ft)
            del m
            if DEV == "cuda": torch.cuda.empty_cache()
        Lc = np.stack(Lc); zc = lg_(sig(Lc).mean(0)); T = fit_T(zc, yc)
        sdc = sig(Lc).std(0); t_ref, t_abs = np.quantile(sdc, .9), np.quantile(sdc, .99)
        oc, ot = ood_scores(np.mean(Fc, 0), f["cal"], {v: np.mean(Ft[v], 0) for v in SV}); ood_thr = np.quantile(oc, .99)
        lo, hi = QLIM[f["k"]]
        for alpha in (0.10, 0.05):
            ALPHA = alpha; q = conformal_q(sig(zc / T), yc, cw(f["cal"]))
            for v in SV:
                Lv = np.stack(L[v]); pm = sig(Lv).mean(0); pc = sig(lg_(pm) / T); sd = sig(Lv).std(0)
                qt = quality(f["te"], v); flag = ((qt < lo) | (qt > hi)).any(1)
                wrong = (pc >= .5).astype(int) != yt
                for gate in (False, True):
                    t, yhat = tiers_v3(pc, q, sd, t_ref, t_abs, ot[v], ood_thr, flag if gate else None)
                    acc = t == "Accept"
                    srows.append(dict(fold=f["k"], view=v, corruption=v.split("@")[0],
                                      level="none" if v == "clean" else LEVEL_NAMES[int(v.split("@")[1])],
                                      alpha=alpha, gate=gate, AUROC=roc_auc_score(yt, pm), error_all=wrong.mean(),
                                      gate_flagged=flag.mean(), ood_flagged=(ot[v] > ood_thr).mean(),
                                      accept=acc.mean(), refer=(t == "Refer").mean(), abstain=(t == "Abstain").mean(),
                                      error_accepted=(yhat[acc] != yt[acc]).mean() if acc.any() else np.nan,
                                      errors_caught=(wrong & ~acc).sum() / max(wrong.sum(), 1)))
        ALPHA = 0.10
        print(f"  severity fold {f['k']}: {time.time() - t0:.0f}s", flush=True)
    if srows:
        SR = pd.DataFrame(srows); SR.to_csv(OUT / "table_severity_per_fold.csv", index=False)
        SA = SR.groupby(["corruption", "level", "alpha", "gate"], sort=False).mean(numeric_only=True).drop(columns="fold")
        SA.to_csv(OUT / "table_severity.csv")
        pd.set_option("display.width", 250)
        print(SA.xs(0.10, level="alpha").round(3).to_string())

print("done ->", OUT)
