# Run from tissue-fragment-counting/:  ../.venv/bin/python experiments/<script>.py
import numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
sys.path.insert(0, ".")
from src.baseline import segment
im = Image.open("third_party/tissue-segmentation-2022/raw.jpeg").convert("RGB")
rgb = np.array(im)
lab = segment(rgb)
W, H = im.size
S = 2  # upscale for readable text
big = im.resize((W*S, H*S), Image.LANCZOS)
canvas = Image.new("RGB", (W*S + 560, H*S), (250, 250, 247))
canvas.paste(big, (0, 0))
d = ImageDraw.Draw(canvas)
try:
    F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
except Exception:
    F = f = ImageFont.load_default()
# tissue outlines
edge = lab > 0
outline = edge & ~ndi.binary_erosion(edge, iterations=2)
ys, xs = np.nonzero(outline)
for y, x in zip(ys, xs):
    d.rectangle([x*S, y*S, x*S+S, y*S+S], fill=(255, 40, 40))
X0 = W*S + 20
def callout(ty, title, body, pt, color):
    d.text((X0, ty), title, font=F, fill=color)
    yy = ty + 38
    for line in body:
        d.text((X0, yy), line, font=f, fill=(40, 40, 40)); yy += 28
    d.line([(X0 - 8, ty + 16), (pt[0]*S, pt[1]*S)], fill=color, width=4)
    d.ellipse([pt[0]*S-9, pt[1]*S-9, pt[0]*S+9, pt[1]*S+9], outline=color, width=4)
# tissue piece centers
cents = ndi.center_of_mass(edge, lab, range(1, lab.max()+1))
callout(330, "TISSUE (count = %d)" % lab.max(),
        ["Patient biopsy pieces,", "beige. R-B about +39.", "Outlined in red.", "These are counted."],
        (int(cents[0][1]) + 25, int(cents[0][0])), (220, 30, 30))
callout(40, "SPONGE (foam pad)",
        ["Blue background the tissue", "sits on. R-B about -76.", "Not counted."],
        (150, 120), (20, 90, 200))
# glitter: zoom inset of a speckled patch
gx, gy, gs = 420, 470, 60
crop = im.crop((gx, gy, gx+gs, gy+gs)).resize((240, 240), Image.NEAREST)
callout(640, "GLITTER (my nickname)",
        ["Bright pale-blue specks:", "light glinting off foam", "pores. R-B about -49.", "Zoomed below. Not counted."],
        (gx + gs//2, gy + gs//2), (0, 150, 150))
canvas.paste(crop, (X0, 820))
d.rectangle([X0, 820, X0+240, 1060], outline=(0,150,150), width=3)
d.rectangle([gx*S, gy*S, (gx+gs)*S, (gy+gs)*S], outline=(0,150,150), width=3)
callout(1250, "PLASTIC FRAME",
        ["Cassette body.", "Ignored."], (575, 300), (110, 110, 110))
callout(1440, "LABEL",
        ["Case / block ID.", "Warm color, so it must", "be masked out."], (200, 760), (150, 110, 0))
hx, hy, rx, ry = 350, 368, 62, 50
d.ellipse([(hx-rx)*S, (hy-ry)*S, (hx+rx)*S, (hy+ry)*S], outline=(255, 150, 0), width=4)
callout(1085, "DARKER HALO (wet foam)",
        ["Fluid from the tissue soaking", "into the sponge. Still blue,", "so not counted."], (hx+rx, hy+20), (230, 120, 0))
canvas.save("data/real_photo_labeled.jpg", quality=92)
print("pieces:", lab.max(), "->", "data/real_photo_labeled.jpg")
