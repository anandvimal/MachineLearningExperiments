"""Synthetic top-down photos of histology tissue cassettes with a known number of tissue pieces.

Each image looks like a phone/bench-camera photo of a cassette: dark bench, light-blue plastic
frame, blue foam sponge with glittery highlights, a printed label strip with a 2D barcode, and
0..MAX_PIECES cream/tan/pink tissue pieces lying on the sponge.

Outputs (under --out):
    images/<split>/<id>.jpg      the photo
    masks/<split>/<id>.png       instance mask: 0 = background, k = k-th tissue piece
    labels.csv                   id, split, count, plus per-image generation metadata

Run:  python -m src.generate --out data/synthetic --n-train 600 --n-val 150 --n-test 150
"""

from __future__ import annotations

import argparse
import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ndi

W, H = 600, 840                      # same portrait shape as a real cassette photo (~597x843)
FRAME = (38, 28, 582, 822)           # plastic cassette outline (x0, y0, x1, y1)
SPONGE = (54, 44, 562, 648)          # foam area where tissue lies
SLOT = (250, 662, 356, 682)          # dark slot in the plastic
LABEL = (46, 700, 556, 814)          # printed label strip
MAX_PIECES = 8

# Tissue appearance families: (base RGB, jitter). "pale" is the hard case (low contrast vs glare).
# Calibrated on a real cassette photo: sponge median RGB (97,149,173), glitter (152,190,201) with
# median speck size 4 px / ~7 % of sponge, tissue median (174,165,135), frame (205,218,194),
# bench (89,87,72), label (249,238,177). Real photos are muted and slightly warm.
TISSUE_COLORS = {
    "cream": ((196, 180, 142), 10),
    "tan": ((184, 152, 112), 12),
    "pink": ((196, 158, 146), 12),
    "pale": ((206, 200, 180), 6),
    "dark": ((140, 102, 86), 12),
}
COLOR_WEIGHTS = {"cream": 0.4, "tan": 0.2, "pink": 0.2, "pale": 0.12, "dark": 0.08}


@dataclass
class Config:
    max_pieces: int = MAX_PIECES
    p_touching: float = 0.25      # chance that a piece is placed touching an existing one
    p_lint: float = 0.5           # chance of small non-tissue debris (must NOT be counted)
    min_area: int = 250           # smallest tissue piece (px); lint is kept below 80 px
    max_area: int = 6000


# ----------------------------------------------------------------------------- shapes

def random_blob(rng: np.random.Generator, area: int) -> np.ndarray:
    """Irregular, smooth-edged boolean blob with roughly `area` pixels."""
    r = int(np.sqrt(area / np.pi) * 1.9) + 6
    size = 2 * r + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    # anisotropic + rotated radial field -> elongated pieces (biopsy cores) as well as round chunks
    ang = rng.uniform(0, np.pi)
    elong = rng.uniform(1.0, 3.0) if rng.random() < 0.4 else rng.uniform(1.0, 1.5)
    u = (xx * np.cos(ang) + yy * np.sin(ang)) / elong
    v = -xx * np.sin(ang) + yy * np.cos(ang)
    radial = np.sqrt(u ** 2 + v ** 2) / (r / 1.9)
    noise = ndi.gaussian_filter(rng.standard_normal((size, size)), sigma=r / 4)
    noise /= noise.std() + 1e-8
    field = radial + 0.28 * noise
    # pick the threshold that gives the requested area
    thr = np.quantile(field, min(area / field.size, 0.95))
    blob = field <= thr
    lab, n = ndi.label(blob)
    if n > 1:                                   # keep one connected piece
        sizes = ndi.sum(blob, lab, range(1, n + 1))
        blob = lab == (1 + int(np.argmax(sizes)))
    opened = ndi.binary_opening(blob, iterations=1)
    blob = ndi.binary_fill_holes(opened if opened.sum() >= 0.5 * blob.sum() else blob)  # tiny blobs: skip opening
    if not blob.any():                                    # degenerate draw -> small disc
        blob = np.hypot(xx, yy) <= max(np.sqrt(area / np.pi), 1.5)
    ys, xs = np.nonzero(blob)
    return blob[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place_pieces(rng, n, cfg: Config):
    """Return list of (blob, y, x) placements inside the sponge; may include touching pairs."""
    occupied = np.zeros((H, W), bool)
    placements = []
    x0, y0, x1, y1 = SPONGE
    for _ in range(n):
        for _attempt in range(200):
            area = int(np.exp(rng.uniform(np.log(cfg.min_area), np.log(cfg.max_area))))
            blob = random_blob(rng, area)
            bh, bw = blob.shape
            if bh >= (y1 - y0) - 20 or bw >= (x1 - x0) - 20:
                continue
            touch = bool(placements) and rng.random() < cfg.p_touching
            # required gap to existing pieces: 1 px when "touching" (still separable by a human),
            # ~12 px otherwise. The sponge sits >40 px inside the image, so windows never clip.
            g = 1 if touch else 12
            pad = np.zeros((bh + 2 * g, bw + 2 * g), bool)
            pad[g:g + bh, g:g + bw] = blob
            pad = ndi.binary_dilation(pad, iterations=g)

            def clear(yy, xx):
                inside = y0 + 8 <= yy and yy + bh <= y1 - 8 and x0 + 8 <= xx and xx + bw <= x1 - 8
                return inside and not (occupied[yy - g:yy + bh + g, xx - g:xx + bw + g] & pad).any()

            if touch:
                # start well away from a previous piece and slide toward it until the next step
                # would collide -> the two pieces end up 1-2 px apart (touching in the photo)
                tb, ty, tx = placements[rng.integers(len(placements))]
                cy, cx = ty + tb.shape[0] / 2, tx + tb.shape[1] / 2
                ang = rng.uniform(0, 2 * np.pi)
                dist = (bh + bw + tb.shape[0] + tb.shape[1]) / 2 + 10
                pos = None
                while dist > 0:
                    yy = int(cy + dist * np.sin(ang) - bh / 2)
                    xx = int(cx + dist * np.cos(ang) - bw / 2)
                    if not clear(yy, xx):
                        break
                    pos, dist = (yy, xx), dist - 1
                if pos is None:
                    continue
                y, x = pos
            else:
                y = int(rng.integers(y0 + 10, y1 - bh - 10))
                x = int(rng.integers(x0 + 10, x1 - bw - 10))
                if not clear(y, x):
                    continue                           # too close / overlapping -> resample
            occupied[y:y + bh, x:x + bw] |= blob
            placements.append((blob, y, x))
            break
    return placements


# ----------------------------------------------------------------------------- scene

def smooth_noise(rng, shape, sigma):
    z = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return z / (np.abs(z).max() + 1e-8)


def draw_background(rng) -> np.ndarray:
    img = np.zeros((H, W, 3), float)
    img[:] = np.array([89, 87, 72]) + rng.normal(0, 10, 3)          # warm grey bench
    img += 12 * smooth_noise(rng, (H, W), 40)[..., None]

    def rounded(box, radius):
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).rounded_rectangle(box, radius=radius, fill=1)
        return np.asarray(m).astype(bool)

    plastic = np.array([205, 218, 194]) + rng.normal(0, 8, 3)        # pale cassette plastic
    frame = rounded(FRAME, 26)
    img[frame] = plastic
    img[frame] += 8 * smooth_noise(rng, (H, W), 20)[frame][:, None]
    # sponge: muted cyan foam, coarse 3D-looking texture, glitter specks of mixed size
    sx0, sy0, sx1, sy1 = SPONGE
    sh, sw = sy1 - sy0, sx1 - sx0
    base = np.array([97, 149, 173]) + rng.normal(0, 4, 3)
    sponge = np.ones((sh, sw, 3)) * base
    pores = smooth_noise(rng, (sh, sw), 1.5)                         # foam pores: light/dark cells
    sponge += 22 * pores[..., None]
    sponge += 15 * smooth_noise(rng, (sh, sw), 35)[..., None]
    glitter = np.zeros((sh, sw))
    for radius, density in [(0.6, rng.uniform(0.03, 0.05)), (1.0, rng.uniform(0.008, 0.014)),
                            (2.0, rng.uniform(0.0003, 0.0008))]:      # many tiny, some medium, few large
        seeds = (rng.random((sh, sw)) < density).astype(float)
        glitter = np.maximum(glitter, ndi.gaussian_filter(seeds, radius) * (2 * np.pi * radius ** 2))
    glitter = np.clip(glitter * rng.uniform(0.75, 1.0), 0, 1)
    sparkle = np.array([185, 215, 222]) + rng.normal(0, 6, 3)
    sponge = sponge * (1 - glitter[..., None]) + sparkle * glitter[..., None]
    specks = ndi.gaussian_filter((rng.random((sh, sw)) < 0.0015).astype(float), 0.6) * 3
    sponge -= np.clip(specks, 0, 1)[..., None] * 70
    img[sy0:sy1, sx0:sx1] = sponge
    qx0, qy0, qx1, qy1 = SLOT
    img[qy0:qy1, qx0:qx1] = (35, 33, 30)
    label = rounded(LABEL, 10)
    img[label] = np.array([249, 238, 177]) + rng.normal(0, 6, 3)
    return img


def draw_label(rng, pil: Image.Image) -> None:
    d = ImageDraw.Draw(pil)
    font = ImageFont.load_default(size=int(rng.integers(26, 34)))
    lx0, ly0, lx1, ly1 = LABEL
    case = f"S{rng.integers(20, 27)}-{rng.integers(1000, 99999):05d}"
    block = f"{rng.choice(list(string.ascii_uppercase[:6]))}{rng.integers(1, 12)}"
    d.text((lx0 + 12, ly0 + 10), f"Case {case}", fill=(20, 20, 20), font=font)
    d.text((lx0 + 12, ly0 + 58), f"Block {block}", fill=(20, 20, 20), font=font)
    cell = 6                                           # fake 2D barcode
    grid = rng.random((16, 16)) < 0.5
    bx, by = lx1 - 16 * cell - 14, ly0 + 8
    for i in range(16):
        for j in range(16):
            if grid[i, j]:
                d.rectangle([bx + j * cell, by + i * cell, bx + j * cell + cell - 1,
                             by + i * cell + cell - 1], fill=(15, 15, 15))


def paint_tissue(rng, img, inst, placements):
    """Composite pieces onto img, writing instance ids into inst. Returns color family per piece."""
    families = []
    names, w = zip(*COLOR_WEIGHTS.items())
    for k, (blob, y, x) in enumerate(placements, start=1):
        fam = str(rng.choice(names, p=np.array(w) / sum(w)))
        base, jit = TISSUE_COLORS[fam]
        color = np.array(base) + rng.normal(0, jit, 3)
        bh, bw = blob.shape
        dist = ndi.distance_transform_edt(blob)
        edge = np.clip(dist / max(dist.max(), 1) * 3, 0, 1)            # 0 at rim -> 1 inside
        # 3D look: treat a smoothed distance map as a height field, light it from the top-left
        height = ndi.gaussian_filter(np.sqrt(dist), 1.5) + 0.4 * smooth_noise(rng, blob.shape, 2)
        gy, gx = np.gradient(height)
        normal_z = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
        light = np.array([-0.5, -0.5, 0.7]) / np.linalg.norm([-0.5, -0.5, 0.7])
        lambert = (-gx * light[1] - gy * light[0] + light[2]) * normal_z
        shade = 0.70 + 0.40 * np.clip(lambert, 0, 1)
        shade *= 0.94 + 0.06 * smooth_noise(rng, blob.shape, 3)
        tex = color * shade[..., None]
        spec = np.clip(lambert - 0.92, 0, None) / 0.08                  # wet specular highlight
        tex += (spec ** 2)[..., None] * rng.uniform(30, 70)
        # soft shadow down-right, then the piece; rim slightly translucent (shows sponge blue)
        sy, sx = y + 3, x + 3
        shadow = ndi.gaussian_filter(blob.astype(float), 2.0)
        reg = img[sy:sy + bh, sx:sx + bw]
        reg *= (1 - 0.35 * shadow[:reg.shape[0], :reg.shape[1]])[..., None]
        # thin translucent rim only; pale tissue stays opaque (otherwise it turns grey-purple)
        alpha = np.clip((0.85 if fam == "pale" else 0.7) + 0.3 * edge, 0, 1) * blob
        region = img[y:y + bh, x:x + bw]
        region[:] = region * (1 - alpha[..., None]) + tex * alpha[..., None]
        # specular glints on wet tissue
        glints = (rng.random(blob.shape) < 0.01) & (dist > 3)
        region += np.clip(ndi.gaussian_filter(glints.astype(float), 0.8) * 2, 0, 1)[..., None] * 60
        inst[y:y + bh, x:x + bw][blob] = k
        families.append(fam)
    return families


def add_lint(rng, img, cfg: Config) -> int:
    """Small non-tissue debris: fibres / crumbs. Not counted; tests the size filter."""
    if rng.random() > cfg.p_lint:
        return 0
    n = int(rng.integers(1, 4))
    sx0, sy0, sx1, sy1 = SPONGE
    for _ in range(n):
        blob = random_blob(rng, int(rng.integers(15, 70)))
        bh, bw = blob.shape
        y = int(rng.integers(sy0 + 5, sy1 - bh - 5))
        x = int(rng.integers(sx0 + 5, sx1 - bw - 5))
        col = np.array(TISSUE_COLORS["cream"][0]) * rng.uniform(0.8, 1.0)
        img[y:y + bh, x:x + bw][blob] = col
    return n


def camera(rng, img: np.ndarray, inst: np.ndarray):
    """Lighting gradient, colour cast, small rotation/shift, blur, sensor noise."""
    yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
    a, b = rng.uniform(-0.25, 0.25, 2)
    img = img * (1 + a * (xx - 0.5) + b * (yy - 0.5))[..., None]
    img = img * rng.uniform(0.85, 1.15) * (1 + rng.normal(0, 0.012, 3))
    r2 = ((xx * max(H, W) - W / 2) / W) ** 2 + ((yy * max(H, W) - H / 2) / H) ** 2
    img = img * (1 - rng.uniform(0.05, 0.2) * r2)[..., None]       # lens vignetting
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    pil = Image.fromarray(img)
    m = Image.fromarray(inst.astype(np.uint8))
    angle = rng.uniform(-4, 4)
    dx, dy = rng.integers(-12, 13, 2)
    fill = tuple(int(v) for v in img[2, 2])
    pil = pil.rotate(angle, resample=Image.BILINEAR, translate=(int(dx), int(dy)), fillcolor=fill)
    m = m.rotate(angle, resample=Image.NEAREST, translate=(int(dx), int(dy)), fillcolor=0)
    if rng.random() < 0.5:
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    return pil, m


def make_image(seed: int, n_pieces: int, cfg: Config):
    rng = np.random.default_rng(seed)
    img = draw_background(rng)
    inst = np.zeros((H, W), np.int32)
    placements = place_pieces(rng, n_pieces, cfg)
    families = paint_tissue(rng, img, inst, placements)
    n_lint = add_lint(rng, img, cfg)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    draw_label(rng, pil)
    pil, mask = camera(rng, np.asarray(pil).astype(float), inst)
    count = len(np.unique(np.asarray(mask))) - 1      # pieces still visible after the camera step
    touching = 0
    if count > 1:  # pieces whose 3-px dilation reaches another piece
        mm = np.asarray(mask)
        for k in range(1, mm.max() + 1):
            ring = ndi.binary_dilation(mm == k, iterations=3) & (mm > 0) & (mm != k)
            touching += bool(ring.any())
    meta = dict(count=count, n_lint=n_lint, n_touching=touching,
                families="|".join(families), pale_present=int("pale" in families))
    return pil, mask, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--max-pieces", type=int, default=MAX_PIECES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = Config(max_pieces=args.max_pieces)
    out = Path(args.out)
    rows = []
    offsets = {"train": 0, "val": 1_000_000, "test": 2_000_000}   # disjoint seeds per split
    for split, n in [("train", args.n_train), ("val", args.n_val), ("test", args.n_test)]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(args.seed + offsets[split])
        for i in range(n):
            n_pieces = int(rng.integers(0, cfg.max_pieces + 1))
            seed = args.seed + offsets[split] + i
            pil, mask, meta = make_image(seed, n_pieces, cfg)
            iid = f"{split}_{i:05d}"
            pil.save(out / "images" / split / f"{iid}.jpg", quality=int(rng.integers(80, 95)))
            mask.save(out / "masks" / split / f"{iid}.png")
            rows.append(dict(id=iid, split=split, seed=seed, **meta))
        print(f"{split}: {n} images")
    df = pd.DataFrame(rows)
    df.to_csv(out / "labels.csv", index=False)
    print(f"wrote {out/'labels.csv'}")
    print(df.groupby("split")["count"].describe()[["mean", "min", "max"]])


if __name__ == "__main__":
    main()
