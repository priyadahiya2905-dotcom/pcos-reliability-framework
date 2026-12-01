"""Duplicate audit of PCOSGen (train + test): exact (MD5) and near-duplicates (pHash + dHash)."""
import hashlib, os, json
import numpy as np, pandas as pd
from PIL import Image
import imagehash
D = "data"
tr = pd.read_excel(f"{D}/updated train dataset/class_label.xlsx")
te = pd.read_csv(f"{D}/updated test dataset/class label.csv")
for d in (tr, te):
    d.columns = ["file", "abnormal", "pco"]
    d["abnormal"] = d.abnormal.astype(str).str.strip().map({"Appears abnormal": 1, "Appears normal": 0})
    d["pco"] = d.pco.astype(str).str.strip().map({"Visible": 1, "Not-visible": 0})
tr = tr.dropna(subset=["file"]); te = te.dropna(subset=["file"])
tr["split"], te["split"] = "train", "test"
tr["path"] = f"{D}/updated train dataset/images/" + tr.file
te["path"] = f"{D}/updated test dataset/images/" + te.file
df = pd.concat([tr, te], ignore_index=True)
df["exists"] = df.path.map(os.path.exists)
print("rows", len(df), "missing files", (~df.exists).sum(), df[~df.exists].file.tolist()[:5])
df = df[df.exists].reset_index(drop=True)
md5, ph, dh, size = [], [], [], []
for p in df.path:
    b = open(p, "rb").read(); md5.append(hashlib.md5(b).hexdigest())
    im = Image.open(p); size.append(im.size); g = im.convert("L")
    ph.append(imagehash.phash(g, hash_size=8)); dh.append(imagehash.dhash(g, hash_size=8))
df["md5"] = md5; df["w"] = [s[0] for s in size]; df["h"] = [s[1] for s in size]
P = np.array([h.hash.flatten() for h in ph]); Dd = np.array([h.hash.flatten() for h in dh])
n = len(df)
# union-find over near-duplicate pairs: pHash and dHash Hamming distance both <= threshold
par = list(range(n))
def find(i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i
def union(i, j):
    a, b = find(i), find(j)
    if a != b: par[b] = a
TH = 6
Pi, Di = P.astype(np.int8), Dd.astype(np.int8)
pairs = 0
for i in range(n):
    hp = (Pi[i + 1:] != Pi[i]).sum(1); hd = (Di[i + 1:] != Di[i]).sum(1)
    for j in np.where((hp <= TH) & (hd <= TH))[0] + i + 1:
        union(i, j); pairs += 1
for g in df.groupby("md5").groups.values():
    g = list(g)
    for j in g[1:]: union(g[0], j)
df["group"] = [find(i) for i in range(n)]
gs = df.groupby("group")
res = dict(
    images=n, train=int((df.split == "train").sum()), test=int((df.split == "test").sum()),
    exact_unique=int(df.md5.nunique()), near_dup_pairs=int(pairs), groups=int(df.group.nunique()),
    groups_size1=int((gs.size() == 1).sum()), largest_group=int(gs.size().max()),
    images_in_dup_groups=int((df.group.map(gs.size()) > 1).sum()),
    test_images_with_train_duplicate=int(df[df.split == "test"].group.isin(df[df.split == "train"].group).sum()),
    groups_with_conflicting_pco_label=int((gs.pco.nunique() > 1).sum()),
    groups_with_conflicting_abnormal_label=int((gs.abnormal.nunique() > 1).sum()),
    pco_visible=int(df.pco.sum()), abnormal=int(df.abnormal.sum()),
    pco_by_abnormal=pd.crosstab(df.abnormal, df.pco).to_dict(),
    group_size_hist=gs.size().value_counts().sort_index().head(15).to_dict(),
)
print(json.dumps(res, indent=1, default=int))
os.makedirs("results", exist_ok=True)
df.drop(columns=["exists"]).to_csv("results/image_index_with_groups.csv", index=False)
json.dump(res, open("results/dedup_audit.json", "w"), indent=1, default=int)
