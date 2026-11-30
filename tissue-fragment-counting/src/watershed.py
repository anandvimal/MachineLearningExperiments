"""Baseline mask + watershed split of touching pieces.

Pipeline: baseline.segment() -> for each region: distance transform -> peaks (one per piece)
-> priority flood from the peaks -> the floods meet at the narrow neck between pieces.

Note: scipy.ndimage.watershed_ift put the cut in the wrong place in our tests (a straight line
through one piece), so this uses a small explicit priority flood instead.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from src.baseline import BaselineParams, segment

# stricter colour rule than the baseline default (R-B > 10): fewer bridges between pieces
TUNED_MASK = BaselineParams(red_minus_blue=10.0)


@dataclass
class WatershedParams:
    # defaults tuned on 200 train images (see EXPERIMENTS.md); 10 / 5 splits more but over-counts
    min_peak_distance: int = 25   # peaks closer than this merge -> larger = fewer splits
    min_peak_height: float = 12.0 # a peak must be this far (px) from the edge -> ignores thin bits
    smooth_sigma: float = 1.5     # smooth the distance map so bumpy outlines don't make extra peaks


def find_peaks(dist: np.ndarray, w: WatershedParams):
    """Markers: local maxima of the smoothed distance map. Returns (smoothed map, labels, n)."""
    d = ndi.gaussian_filter(dist, w.smooth_sigma)
    pk = (d == ndi.maximum_filter(d, size=2 * w.min_peak_distance + 1)) & (d >= w.min_peak_height)
    markers, n = ndi.label(ndi.binary_dilation(pk, iterations=2))  # join plateau pixels
    return d, markers, n


def flood(height: np.ndarray, markers: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Marker-based watershed: always grow into the highest unlabeled neighbour first,
    so each basin descends from its own peak and two basins meet at the lowest point (the neck)."""
    lab = markers.copy()
    H, W = lab.shape
    heap, c = [], 0
    for y, x in zip(*np.nonzero(lab)):
        heapq.heappush(heap, (-height[y, x], c, y, x)); c += 1
    while heap:
        _, _, y, x = heapq.heappop(heap)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < H and 0 <= u < W and region[v, u] and lab[v, u] == 0:
                lab[v, u] = lab[y, x]; c += 1
                heapq.heappush(heap, (-height[v, u], c, v, u))
    return lab


def split_region(region: np.ndarray, w: WatershedParams = WatershedParams()):
    """Split one binary region. Returns (distance, smoothed, markers, n_peaks, labels)."""
    dist = ndi.distance_transform_edt(region)
    d, markers, n = find_peaks(dist, w)
    markers[~region] = 0
    if n <= 1:
        return dist, d, markers, n, region.astype(np.int32)
    return dist, d, markers, n, flood(d, markers, region)


def segment_ws(rgb: np.ndarray, p: BaselineParams = TUNED_MASK,
               w: WatershedParams = WatershedParams()) -> np.ndarray:
    lab = segment(rgb, p)
    out = np.zeros_like(lab, dtype=np.int32); nxt = 1
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)  # pad so edges get distance
        reg = lab[sl] == k
        parts = split_region(reg, w)[-1]
        for j in range(1, parts.max() + 1):
            m = parts == j
            if m.any():
                out[sl][m] = nxt; nxt += 1
    return out


def count_pieces(path_or_rgb, p: BaselineParams = TUNED_MASK,
                 w: WatershedParams = WatershedParams()) -> int:
    rgb = path_or_rgb if isinstance(path_or_rgb, np.ndarray) else \
        np.asarray(Image.open(path_or_rgb).convert("RGB"))
    return int(segment_ws(rgb, p, w).max())
