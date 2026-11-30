"""Classical baseline: colour threshold -> morphology -> connected components -> size filter.

No learning, no layout constants: the sponge is found as the largest blue region, so the label
strip, plastic frame and bench are ignored automatically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


@dataclass
class BaselineParams:
    red_minus_blue: float = 5.0    # tissue: R-B ~ +40 (p10 +13); sponge ~ -76; glitter ~ -49
    min_red: float = 100.0         # drops dark specks / shadows
    min_area: int = 150            # smaller blobs = lint / glitter clusters, not tissue
    open_iter: int = 1


def sponge_region(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of the foam area: largest strongly blue component, holes filled."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    blue = (b - r > 35) & (b > 100)         # foam B-R ~ 76 (glitter ~49); plastic ~ -11
    blue = ndi.binary_closing(blue, iterations=3)
    lab, n = ndi.label(blue)
    if n == 0:
        return np.ones(rgb.shape[:2], bool)
    sizes = ndi.sum(blue, lab, range(1, n + 1))
    region = lab == (1 + int(np.argmax(sizes)))
    region = ndi.binary_fill_holes(region)             # tissue on the sponge becomes a "hole" -> filled
    return ndi.binary_erosion(region, iterations=4)


def segment(rgb: np.ndarray, p: BaselineParams = BaselineParams()) -> np.ndarray:
    """Instance labels (0 = background) of predicted tissue pieces."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    fg = (r - b > p.red_minus_blue) & (r > p.min_red) & sponge_region(rgb)
    if p.open_iter:
        fg = ndi.binary_opening(fg, iterations=p.open_iter)
    fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg)
    if n == 0:
        return lab
    sizes = ndi.sum(fg, lab, range(1, n + 1))
    keep = np.flatnonzero(sizes >= p.min_area) + 1
    out = np.zeros_like(lab)
    for new, old in enumerate(keep, start=1):
        out[lab == old] = new
    return out


def count_pieces(path_or_rgb, p: BaselineParams = BaselineParams()) -> int:
    rgb = np.asarray(Image.open(path_or_rgb).convert("RGB")) if not isinstance(path_or_rgb, np.ndarray) else path_or_rgb
    return int(segment(rgb, p).max())
