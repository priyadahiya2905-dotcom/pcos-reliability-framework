import os
os.makedirs("outputs", exist_ok=True)
import numpy as np, pandas as pd, time, torch, timm
from PIL import Image, ImageFilter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=pd.read_csv(os.environ.get('PCOS_US_WORK','work/ultrasound')+'/results/image_index_with_groups.csv')
row=df[(df.pco==1)&(df.split=='train')].iloc[40]
im=Image.open(os.environ.get('PCOS_US_WORK','work/ultrasound')+'/'+row.path).convert("L").resize((299,299),Image.BILINEAR).resize((224,224),Image.BILINEAR)
SEV={"blur":[1.0,2.0,4.0],"speckle":[0.10,0.25,0.50],"low_gain":[(.75,.85),(.55,.70),(.35,.50)]}
def corrupt(im,base,lv,rng):
    a=np.asarray(im,np.float32)
    if base=="speckle": a=a*(1+rng.normal(0,lv,a.shape))
    elif base=="blur": a=np.asarray(im.filter(ImageFilter.GaussianBlur(lv)),np.float32)
    else: a=(a-a.mean())*lv[0]+a.mean()*lv[1]
    return np.clip(a,0,255).astype(np.uint8)
fig,ax=plt.subplots(3,4,figsize=(9,7))
names={"blur":"Blur (Gaussian radius {})","speckle":"Speckle (multiplicative SD {})","low_gain":"Low gain (contrast ×{}, brightness ×{})"}
for r,(b,levels) in enumerate(SEV.items()):
    ax[r,0].imshow(np.asarray(im),cmap='gray',vmin=0,vmax=255); ax[r,0].set_title("Clean",fontsize=8)
    for c,lv in enumerate(levels):
        ax[r,c+1].imshow(corrupt(im,b,lv,np.random.default_rng(1)),cmap='gray',vmin=0,vmax=255)
        lab=["Mild","Moderate","Severe"][c]
        t=names[b].format(*lv) if b=="low_gain" else names[b].format(lv)
        ax[r,c+1].set_title(f"{lab}: {t}",fontsize=7)
for a in ax.ravel(): a.axis('off')
fig.tight_layout(); fig.savefig('outputs/FigureS1_degradations.png',dpi=200)
# inference time on CPU (5 x EfficientNet-B0, one image)
ms=[timm.create_model("efficientnet_b0",pretrained=False,num_classes=1).eval() for _ in range(5)]
x=torch.randn(1,3,224,224); torch.set_num_threads(2)
with torch.no_grad():
    for m in ms: m(x)
    t=time.time()
    for _ in range(20):
        for m in ms: m(x)
print("US ensemble CPU s/image", (time.time()-t)/20)
