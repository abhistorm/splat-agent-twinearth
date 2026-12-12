"""Semantic layers: classify scene pixels/points into queryable classes.

Colour+geometry heuristics today; the same label space
(building/vegetation/water/road/ground) is what a learned 3D segmenter
would output, so queries like 'count buildings' keep working.
"""
from __future__ import annotations

import numpy as np

from .masking import heuristic_masks

CLASSES = ["building", "vegetation", "water", "road", "ground", "sky"]


def classify(rgb: np.ndarray) -> dict:
    img = rgb.astype(np.float64)
    if img.max() > 1.5:
        img /= 255.0
    masks = heuristic_masks(rgb)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    grey = (np.abs(r - g) < 0.06) & (np.abs(g - b) < 0.06)
    road = grey & (r > 0.25) & (r < 0.55)
    building = grey & (r >= 0.55)
    labels = np.full(r.shape, "ground", dtype=object)
    for name, mask in [("sky", masks["sky"]), ("water", masks["water"]),
                       ("vegetation", masks["vegetation"]),
                       ("road", road), ("building", building)]:
        labels[mask] = name
    total = labels.size
    fractions = {c: round(float((labels == c).sum()) / total, 4)
                 for c in CLASSES}
    return {"fractions": fractions, "labels": labels}


def count_objects(labels: np.ndarray, cls: str = "building",
                  min_pixels: int = 20) -> int:
    """Connected-component count (4-connectivity BFS) for one class."""
    mask = labels == cls
    seen = np.zeros_like(mask)
    count = 0
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                stack, size = [(y, x)], 0
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop(); size += 1
                    for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] \
                                and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                if size >= min_pixels:
                    count += 1
    return count
