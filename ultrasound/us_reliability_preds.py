"""Reliability-conditional conformal prediction, ultrasound: member predictions at graded image quality.

For every group-aware fold, each of the 5 saved UA-PCOSNet members predicts every calibration AND test image in
10 versions: clean, and blur / speckle / low gain at mild, moderate and severe level (the same corruptions and random
seeds as us_finetune.py --severity). Only logits are saved; image-quality measures, level estimation, calibration and
all analysis are done offline. No training.
usage: python us_reliability_preds.py --data_root D --label pco --models_dir <.../finetuned_pco/models> --out out.npz
"""
import argparse, json, time
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageFilter
import torch, timm

p = argparse.ArgumentParser()
p.add_argument("--data_root", required=True); p.add_argument("--label", required=True)
p.add_argument("--models_dir", required=True); p.add_argument("--out", required=True)
p.add_argument("--members", type=int, default=5); p.add_argument("--folds", type=int, default=5)
p.add_argument("--batch", type=int, default=128); p.add_argument("--limit", type=int, default=0)
p.add_argument("--seed", type=int, default=2026)
A = p.parse_args()
ROOT = Path(A.data_root); DEV = "cuda" if torch.cuda.is_available() else "cpu"; AMP = DEV == "cuda"
df = pd.read_csv(ROOT / "ultrasound_track/results/image_index_with_groups.csv")
paths = df.path.str.replace(r"^data/", "", regex=True).map(lambda q: str(ROOT / q)).tolist()
F = [f for f in json.load(open(ROOT / f"ultrasound_track/results/folds_{A.label}.json"))["folds"] if f["proto"] == "group"][:A.folds]
SEVERITY = {"blur": [1.0, 2.0, 4.0], "speckle": [0.10, 0.25, 0.50], "low_gain": [(.75, .85), (.55, .70), (.35, .50)]}
VIEW_ID = {"clean": 0}
for i, k in enumerate(SEVERITY):
    for j in range(3): VIEW_ID[f"{k}@{j}"] = 500 + 10 * i + j          # identical to us_finetune.py
VIEWS = list(VIEW_ID)
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
CACHE = {}


def gray(j):
    if j not in CACHE:
        CACHE[j] = Image.open(paths[j]).convert("L").resize((299, 299), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    return CACHE[j]


def corrupt(im, view, rng):
    if view == "clean": return im
    a = np.asarray(im, np.float32); base, j = view.split("@"); lv = SEVERITY[base][int(j)]
    if base == "speckle": a = a * (1 + rng.normal(0, lv, a.shape))
    elif base == "blur": a = np.asarray(im.filter(ImageFilter.GaussianBlur(lv)), np.float32)
    else: a = (a - a.mean()) * lv[0] + a.mean() * lv[1]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tensor(im):
    a = np.asarray(im, np.float32)[..., None].repeat(3, -1) / 255.0
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


out, t0 = {}, time.time()
for f in F:
    ms = []
    for i in range(A.members):
        m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1, drop_rate=.2)
        m.load_state_dict(torch.load(Path(A.models_dir) / f"group_{f['k']}_UA-PCOSNet_m{i}.pt", map_location="cpu"))
        ms.append(m.to(DEV).eval())
    for part in ("cal", "te"):
        idx = np.array(f[part])[: A.limit or None]; out[f"f{f['k']}_{part}_idx"] = idx
        for v in VIEWS:
            L = []
            for b in range(0, len(idx), A.batch):
                X = torch.stack([tensor(corrupt(gray(int(j)), v, np.random.default_rng(A.seed * 7919 + int(j) * 31 + VIEW_ID[v])))
                                 for j in idx[b:b + A.batch]]).to(DEV)
                with torch.no_grad(), torch.autocast("cuda", enabled=AMP):
                    L.append(torch.stack([m(X).squeeze(1).float() for m in ms]).cpu().numpy())
            out[f"f{f['k']}_{part}_{v}"] = np.concatenate(L, 1).astype(np.float32)      # [members, n]
        print(f"fold {f['k']} {part}: {len(idx)} images x {len(VIEWS)} views, {time.time() - t0:.0f}s", flush=True)
    del ms
    if DEV == "cuda": torch.cuda.empty_cache()
np.savez_compressed(A.out, views=np.array(VIEWS), **out)
print("saved", A.out)
