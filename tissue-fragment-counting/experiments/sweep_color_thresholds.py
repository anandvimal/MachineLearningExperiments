# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import sys, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, ".")
from src.baseline import count_pieces, BaselineParams
from src.evaluate import metrics
df = pd.read_csv("data/synthetic/labels.csv"); df = df[df.split == "train"].head(200)
imgs = [np.array(Image.open(f"data/synthetic/images/train/{i}.jpg").convert("RGB")) for i in df.id]
y = df["count"].to_numpy()
for rmb in [10, 5, 0, -5, -10, -20]:
    for mr in [100, 80, 60]:
        p = BaselineParams(red_minus_blue=rmb, min_red=mr)
        m = metrics(y, np.array([count_pieces(im, p) for im in imgs]))
        print(f"R-B>{rmb:>4}  R>{mr:>3}   exact {m['exact_acc']:.3f}  under {m['under_rate']:.2f}  over {m['over_rate']:.2f}  bias {m['bias']:+.2f}", flush=True)
