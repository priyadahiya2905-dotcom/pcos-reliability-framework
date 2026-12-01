"""E3 ultrasound (confirmation run, the run whose per-image deletion file is saved): per-image explanation faithfulness margin and its relation to the reliability tier (ADDENDUM 3).
Image identities are reconstructed with exactly the selection code of us_finetune.py (explainability block)."""
import os
import json
import numpy as np, pandas as pd

ROOT = os.environ.get("PCOS_US_WORK", "work/ultrasound"); out = []
os.makedirs("outputs", exist_ok=True)
df = pd.read_csv(f"{ROOT}/results/image_index_with_groups.csv"); G = df.group.to_numpy()
for lab, d in [("pco", "step2/pco/confirm_pco"), ("abnormal", "step2/abnormal/confirm_abnormal")]:
    y = df[lab].to_numpy().astype(int)
    GF = [f for f in json.load(open(f"{ROOT}/results/folds_{lab}_confirm.json"))["folds"] if f["proto"] == "group"]
    pick = []
    for f in GF:
        t = pd.DataFrame(dict(i=f["te"], g=G[f["te"]], y=y[f["te"]])).drop_duplicates("g")
        pick += list(np.concatenate([t[t.y == c].sample(min(20, (t.y == c).sum()), random_state=f["k"]).i.to_numpy() for c in (1, 0)]))
    Z = np.load(f"{ROOT}/{d}/explain_deletion_per_image.npz"); assert len(pick) == len(Z["Random"]), (len(pick), len(Z["Random"]))
    T = pd.read_csv(f"{ROOT}/{d}/image_tiers_UA-PCOSNet.csv"); T = T[T.view == "clean"].set_index("image")
    E = pd.DataFrame(dict(image=pick, margin=Z["Random"] - Z["Grad-CAM (proposed)"]))
    E["tier"] = T.tier.reindex(E.image).to_numpy(); E["deferred"] = E.tier != "Accept"
    acc, dfr = E[~E.deferred].margin, E[E.deferred].margin
    r = dict(track="ultrasound", label=lab, n=len(E), share_margin_pos=(E.margin > 0).mean(), median_margin=E.margin.median(),
             n_accept=len(acc), median_accept=acc.median(), n_deferred=len(dfr), median_deferred=dfr.median(),
             share_pos_accept=(acc > 0).mean(), share_pos_deferred=(dfr > 0).mean())
    r["C1"] = r["share_margin_pos"] >= .6; r["C2"] = r["median_accept"] >= r["median_deferred"]; out.append(r)
    E.to_csv(f"outputs/ext_e3_faithfulness_{lab}_per_image.csv", index=False)
O = pd.DataFrame(out); print(O.round(4).T.to_string()); O.to_csv("outputs/ext_e3_faithfulness_us.csv", index=False)
