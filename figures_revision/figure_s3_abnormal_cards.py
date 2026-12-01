"""Figure S3: abnormal-label report cards (Accept / Refer / Abstain) from saved predictions and saved member Grad-CAM maps.
usage: python figures_revision/figure_s3_abnormal_cards.py   (PCOS_US_WORK = ultrasound working folder)"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
W = os.environ.get("PCOS_US_WORK", "work/ultrasound"); os.makedirs("outputs", exist_ok=True)
idx = pd.read_csv(f"{W}/results/image_index_with_groups.csv")
Z = np.load(f"{W}/gap_ext/step3_abnormal/gradcam_members_abnormal.npz"); maps, ids = Z["maps"], Z["image"]
D = pd.read_csv(f"{W}/gap_ext/original_abnormal/ext_ultrasound_per_image.csv.gz"); D = D[(D.view == "clean") & (D.Model == "UA-PCOSNet")]
pos = {int(i): k for k, i in enumerate(ids)}; D = D[D.image.isin(pos)]
picks = [D[(D.tier == "Accept") & (~D.wrong) & (D.y == 1) & (D.p > .9)].sample(1, random_state=1).iloc[0],
         D[(D.tier == "Refer") & (D.y == 1)].sample(1, random_state=2).iloc[0], D[D.tier == "Abstain"].sample(1, random_state=3).iloc[0]]
fig, ax = plt.subplots(3, 3, figsize=(8.5, 8.4), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
for r, row in enumerate(picks):
    im = Image.open(f"{W}/" + idx.path[int(row.image)]).convert("L").resize((224, 224))
    m = maps[pos[int(row.image)]].mean(0); m = (m - m.min()) / (m.max() - m.min() + 1e-9)
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
    ax[r, 0].imshow(im, cmap="gray"); ax[r, 0].set_title("Scan", fontsize=9)
    ax[r, 1].imshow(im, cmap="gray"); ax[r, 1].imshow(m, cmap="jet", alpha=.4); ax[r, 1].set_title("Ensemble Grad-CAM", fontsize=9)
    reason = row.reasons if isinstance(row.reasons, str) else "—"
    ax[r, 2].text(0.02, 0.5, f"Label: {'abnormal' if row.y == 1 else 'normal'}\nP(abnormal) = {row.p:.2f}\nTier: {row.tier}\nReason: {reason}\n"
                  f"Missed-case rule: {'cleared' if row.crc == 'neg' else 'not cleared'}", fontsize=9, va="center")
    for a in ax[r]: a.axis("off")
fig.tight_layout(); fig.savefig("outputs/FigureS3_abnormal_report_cards.png", dpi=200)
