# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import sys, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, ".")
from src.baseline import segment, BaselineParams
df = pd.read_csv("data/synthetic/labels.csv"); df = df[df.split == "train"].head(200)
data = [(np.array(Image.open(f"data/synthetic/images/train/{i}.jpg").convert("RGB")),
         np.array(Image.open(f"data/synthetic/masks/train/{i}.png"))) for i in df.id]
for rmb in [10, 5, -10]:
    p = BaselineParams(red_minus_blue=rmb)
    merged = missed = extra = 0
    for rgb, gt in data:
        pr = segment(rgb, p)
        for k in range(1, pr.max() + 1):
            g = np.unique(gt[pr == k]); g = g[g > 0]
            # gt pieces that own >=20% of their own area inside this region
            own = [j for j in g if (pr[gt == j] == k).mean() >= 0.2]
            if len(own) >= 2: merged += len(own) - 1
            if len(own) == 0: extra += 1
        for j in range(1, gt.max() + 1):
            if (gt == j).any() and (pr[gt == j] > 0).mean() < 0.2: missed += 1
    print(f"R-B>{rmb:>4}: pieces lost to merging {merged:3d} | missed entirely {missed:3d} | false regions {extra:3d}", flush=True)
