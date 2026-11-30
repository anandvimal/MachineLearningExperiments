# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import sys, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, ".")
from src.baseline import segment, sponge_region, BaselineParams
P = BaselineParams()
df = pd.read_csv("data/synthetic/labels.csv"); df = df[df.split == "val"]
rows = []
for _, r in df.iterrows():
    rgb = np.array(Image.open(f"data/synthetic/images/val/{r.id}.jpg").convert("RGB"))
    gt = np.array(Image.open(f"data/synthetic/masks/val/{r.id}.png"))
    pred = segment(rgb); sp = sponge_region(rgb)
    R, B = rgb[..., 0].astype(float), rgb[..., 2].astype(float)
    fams = r.families.split("|") if isinstance(r.families, str) else []
    for k in range(1, gt.max() + 1):
        m = gt == k
        if not m.any(): continue
        ids = np.unique(pred[m]); ids = ids[ids > 0]
        cov = (pred[m] > 0).mean()
        colour_ok = ((R - B > P.red_minus_blue) & (R > P.min_red))[m].mean()
        rows.append(dict(id=r.id, piece=k, fam=fams[k-1] if k-1 < len(fams) else "?",
            area=int(m.sum()), covered=round(cov, 2), colour_pass=round(colour_ok, 2),
            in_sponge=round(sp[m].mean(), 2), R=int(R[m].mean()), RminusB=int((R - B)[m].mean()),
            pred_ids=len(ids)))
t = pd.DataFrame(rows)
# a piece is "missed" if <20% of it is predicted; "merged" if its pred region also covers another gt piece
t["missed"] = t.covered < 0.2
print("pieces:", len(t), " missed:", t.missed.sum())
print("\nmissed rate by family:\n", t.groupby("fam").missed.agg(["mean", "sum", "count"]).round(2))
miss = t[t.missed]
def reason(x):
    if x.in_sponge < 0.5: return "outside sponge mask (edge)"
    if x.colour_pass < 0.5:
        return "too dark (R<100)" if x.R < P.min_red + 5 else "too blue/pale (R-B<=5)"
    return "colour ok but removed (size/opening)"
miss = miss.assign(reason=miss.apply(reason, axis=1))
print("\nwhy missed:\n", miss.reason.value_counts())
print("\nbiggest missed pieces:\n", miss.sort_values("area", ascending=False).head(8)[["id","fam","area","R","RminusB","colour_pass","in_sponge","reason"]].to_string(index=False))
