# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import sys, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, ".")
from src.baseline import BaselineParams, count_pieces as cb
from src.watershed import WatershedParams, count_pieces as cw
from src.evaluate import metrics
df = pd.read_csv("data/synthetic/labels.csv"); df = df[df.split == "val"].reset_index(drop=True)
imgs = [np.asarray(Image.open(f"data/synthetic/images/val/{i}.jpg").convert("RGB")) for i in df.id]
y = df["count"].to_numpy(); t = df.n_touching.to_numpy() > 0; pale = df.pale_present.to_numpy() > 0
runs = {
 "baseline (R-B>5)": lambda im: cb(im),
 "baseline tuned (R-B>10)": lambda im: cb(im, BaselineParams(red_minus_blue=10)),
 "watershed eager (R-B>5, d10, h5)": lambda im: cw(im, BaselineParams(), WatershedParams(10, 5)),
 "watershed tuned (R-B>10, d25, h12)": lambda im: cw(im, BaselineParams(red_minus_blue=10), WatershedParams(25, 12)),
}
for name, f in runs.items():
    p = np.array([f(im) for im in imgs]); m = metrics(y, p)
    print(f"{name:36s} exact {m['exact_acc']:.3f} | ±1 {m['within1_acc']:.2f} | MAE {m['mae']:.2f} | under {m['under_rate']:.2f} over {m['over_rate']:.2f} | touching {np.mean(p[t]==y[t]):.2f} pale {np.mean(p[pale]==y[pale]):.2f}", flush=True)
