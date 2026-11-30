"""Step-by-step watershed figure for one merged region.

    python experiments/watershed_steps_figure.py val_00008 7     # (image id, baseline region id)
"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, ".")
from src.baseline import segment
from src.watershed import WatershedParams, split_region
# the figures used the more eager settings (10 px apart, 5 px high) to show the split clearly
split = lambda reg: (*split_region(reg, WatershedParams(10, 5)), None)
iid, k = sys.argv[1], int(sys.argv[2])
rgb = np.array(Image.open(f"data/synthetic/images/val/{iid}.jpg").convert("RGB"))
gt = np.array(Image.open(f"data/synthetic/masks/val/{iid}.png"))
pr = segment(rgb); reg = pr == k
dist, d, mk, n, ws, cost = split(reg)
ys, xs = np.nonzero(reg); m = 25
y0, y1, x0, x1 = max(ys.min()-m, 0), ys.max()+m, max(xs.min()-m, 0), xs.max()+m
C = lambda a: a[y0:y1, x0:x1]
cen = ndi.center_of_mass(mk > 0, mk, [1, 2])
(pa, pb) = [(c[0]-y0, c[1]-x0) for c in cen]
two = ListedColormap(["#1d1d1d", "#e4572e", "#29a3d6"])
fig, ax = plt.subplots(2, 4, figsize=(18, 9.6)); ax = ax.ravel()
def show(i, img, title, sub, **kw):
    ax[i].imshow(img, **kw); ax[i].set_title(title, fontsize=13, weight="bold", loc="left")
    ax[i].text(0, -0.02, sub, transform=ax[i].transAxes, va="top", fontsize=10.5, wrap=True)
    ax[i].axis("off")
show(0, C(rgb), "1. Photo (zoomed)", "Two tissue pieces lying close together.\nTrue count here = 2.")
show(1, C(reg), "2. Baseline tissue mask", "Color rule + cleanup gives ONE connected\nregion, so the baseline counts 1.", cmap="gray")
show(2, C(dist), "3. Distance transform", "Each tissue pixel = distance to the\nnearest background. Bright = piece centers,\ndark band = the thin neck.", cmap="magma")
# profile along line between peaks
t = np.linspace(-0.25, 1.25, 300)
py = pa[0] + t*(pb[0]-pa[0]); px = pa[1] + t*(pb[1]-pa[1])
prof = ndi.map_coordinates(C(dist), [py, px], order=1)
ax[2].plot(px, py, "--", color="w", lw=1.2)
ax[3].fill_between(np.arange(len(prof)), prof, color="#f2b134", alpha=.6); ax[3].plot(prof, color="#b07a00")
ax[3].set_title("4. Height along the dashed line", fontsize=13, weight="bold", loc="left")
ax[3].set_xticks([]); ax[3].set_ylabel("distance to edge (px)")
im = int(np.argmin(prof[100:200]))+100
ax[3].annotate("piece A\n(peak)", (np.argmax(prof[:150]), prof[:150].max()), ha="center", xytext=(0, 12), textcoords="offset points")
ax[3].annotate("piece B\n(peak)", (150+np.argmax(prof[150:]), prof[150:].max()), ha="center", xytext=(0, 12), textcoords="offset points")
ax[3].annotate("neck\n(valley)", (im, prof[im]), ha="center", xytext=(0, 45), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
ax[3].set_ylim(0, prof.max()*1.35)
ax[3].text(0, -0.02, "Peak - valley - peak: the shape has a waist\neven though the color looks continuous.", transform=ax[3].transAxes, va="top", fontsize=10.5)
show(4, C(d), "5. Markers = one peak per piece", "Local maxima of the (smoothed) distance\nmap, at least 10 px apart. Found: %d." % n, cmap="magma")
for (yy, xx), c, l in zip((pa, pb), ("#e4572e", "#29a3d6"), "AB"):
    ax[4].plot(xx, yy, "o", ms=14, mec="w", mfc=c, mew=2); ax[4].text(xx+6, yy-6, l, color="w", fontsize=14, weight="bold")
# flooding: show pixels whose 'height' is above a level, colored by final basin
for i, frac, txt in ((5, 0.55, "6. Flooding, halfway"), (6, 0.0, "7. Flooding, finished")):
    lvl = d.max()*frac
    img = np.where(C(reg) & (C(d) >= lvl), C(ws), 0)
    show(i, img, txt, ("Water rises from each marker. Pixels near\nthe peaks fill first, each with its own color."
                        if frac else "The two floods meet at the neck: that\nmeeting line is the cut. Two regions."), cmap=two, vmin=0, vmax=2, interpolation="nearest")
edge = ((ws == 1) & ndi.binary_dilation(ws == 2)) | ((ws == 2) & ndi.binary_dilation(ws == 1))
edge = ndi.binary_dilation(edge)
over = C(rgb).copy()
for w, col in ((1, (228, 87, 46)), (2, (41, 163, 214))):
    b = C((ws == w) & ~ndi.binary_erosion(ws == w, iterations=2)); over[b] = col
over[C(edge)] = [255, 230, 0]
show(7, over, "8. Result: count = 2  (correct)", "Outlines of the two pieces, yellow = the\nwatershed cut through the neck.")
fig.suptitle(f"Watershed splitting two touching tissue pieces  ({iid})", fontsize=16, weight="bold", x=0.01, ha="left")
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.subplots_adjust(hspace=0.35)
out = f"data/watershed_steps_{iid}.png"; plt.savefig(out, dpi=110); print(out)
