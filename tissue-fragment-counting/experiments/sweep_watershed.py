# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import sys, itertools, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, ".")
from src.baseline import BaselineParams
from src.watershed import WatershedParams, count_pieces
from src.evaluate import metrics
df = pd.read_csv("data/synthetic/labels.csv"); df = df[df.split == "train"].head(200)
imgs = [np.asarray(Image.open(f"data/synthetic/images/train/{i}.jpg").convert("RGB")) for i in df.id]
y = df["count"].to_numpy(); res = []
for rmb, md, mh in itertools.product([5, 10], [10, 15, 20, 25], [5, 8, 12]):
    m = metrics(y, np.array([count_pieces(im, BaselineParams(red_minus_blue=rmb), WatershedParams(md, mh)) for im in imgs]))
    res.append((m["exact_acc"], rmb, md, mh, m["under_rate"], m["over_rate"]))
    print(f"R-B>{rmb:>2} dist {md:>2} height {mh:>2}: exact {m['exact_acc']:.3f} under {m['under_rate']:.2f} over {m['over_rate']:.2f}", flush=True)
print("best:", sorted(res, reverse=True)[:3])
