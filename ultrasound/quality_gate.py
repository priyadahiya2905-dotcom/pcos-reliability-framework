"""Image-quality gate for the ultrasound three-tier system (post hoc, no retraining).

Every test image (clean and the three synthetic degradations, regenerated with exactly the seeds used by
us_finetune.py) gets four standard acquisition-quality measures:
    sharpness  = log variance of the Laplacian          (falls with blur)
    noise      = log std of the high-pass residual      (rises with speckle, falls with blur)
    contrast   = log std of the grey levels             (falls with low gain)
    brightness = mean grey level                        (falls with low gain)
For each fold the acceptable range of each measure is the central 99% (0.5th-99.5th percentile) of the
CLEAN calibration images of that fold only - no degraded image is used to set any threshold.
An image outside the range on any measure is moved to Abstain ("image quality insufficient - rescan").

usage: python quality_gate.py <label> <finetuned_results_dir>
"""
import os
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageFilter
from scipy import ndimage

LABEL, RES = sys.argv[1], Path(sys.argv[2])
ROOT = Path(os.environ.get("PCOS_US_WORK", "work/ultrasound"))
SEED = 2026
VIEW_ID = {"clean": 0, "speckle": 101, "blur": 202, "low_gain": 303}
VIEWS = list(VIEW_ID)

df = pd.read_csv(ROOT / "results" / "image_index_with_groups.csv")
folds = [f for f in json.load(open(ROOT / "results" / f"folds_{LABEL}.json"))["folds"] if f["proto"] == "group"]


def corrupt(im, kind, rng):                       # identical to us_finetune.py
    a = np.asarray(im, np.float32)
    if kind == "speckle": a = a * (1 + rng.normal(0, .5, a.shape))
    elif kind == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(4)), np.float32)
    elif kind == "low_gain": a = (a - a.mean()) * .35 + a.mean() * .5
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def measures(im):
    a = np.asarray(im, np.float32)
    return (np.log(ndimage.laplace(a).var() + 1e-6), np.log((a - ndimage.gaussian_filter(a, 1)).std() + 1e-6),
            np.log(a.std() + 1e-6), a.mean())


cache = ROOT / "gap2/quality_measures.npy"
if cache.exists():
    Q = np.load(cache)
else:
    Q = np.zeros((len(VIEWS), len(df), 4))
    for j, p in enumerate(df.path):
        base = Image.open(ROOT / p).convert("L").resize((299, 299), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
        for vi, v in enumerate(VIEWS):
            im = base if v == "clean" else corrupt(base, v, np.random.default_rng(SEED * 7919 + j * 31 + VIEW_ID[v]))
            Q[vi, j] = measures(im)
    np.save(cache, Q)

T = pd.read_csv(RES / "image_tiers_UA-PCOSNet.csv")
T["wrong"] = (T.p >= .5).astype(int) != T.y
rows = []
for f in folds:
    cal = np.asarray(f["cal"]); lo = np.percentile(Q[0, cal], .5, axis=0); hi = np.percentile(Q[0, cal], 99.5, axis=0)
    for vi, v in enumerate(VIEWS):
        g = T[(T.fold == f["k"]) & (T.view == v)].copy()
        q = Q[vi, g.image.to_numpy()]
        flag = ((q < lo) | (q > hi)).any(1)
        for name, tier in [("without quality gate", g.tier.to_numpy()),
                           ("with quality gate", np.where(flag, "Abstain", g.tier.to_numpy()))]:
            acc = tier == "Accept"; w = g.wrong.to_numpy()
            rows.append(dict(variant=name, fold=f["k"], view=v, accept=acc.mean(), refer=(tier == "Refer").mean(),
                             abstain=(tier == "Abstain").mean(), flagged_by_gate=flag.mean(), error_all=w.mean(),
                             error_accepted=w[acc].mean() if acc.any() else np.nan,
                             errors_deferred=(w & ~acc).sum() / max(w.sum(), 1)))
R = pd.DataFrame(rows).groupby(["view", "variant"], sort=False).mean(numeric_only=True).drop(columns="fold")
R.to_csv(RES / "table_three_tier_quality_gate.csv")
pd.set_option("display.width", 200)
print(LABEL); print(R.round(3).to_string())
