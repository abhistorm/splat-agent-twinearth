"""Auto-masking: sky / water / vegetation heuristics + mask statistics.

Masks stop the optimiser wasting Gaussians on sky and moving water.
Colour heuristics run anywhere; a learned segmenter (SAM/SegFormer)
plugs into the same interface when a GPU is available.
"""
from __future__ import annotations

import numpy as np


def heuristic_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """rgb: HxWx3 uint8 or 0-1 float. Returns boolean masks per class."""
    img = rgb.astype(np.float64)
    if img.max() > 1.5:
        img /= 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    sky = (b > 0.55) & (b > r + 0.08) & (g > r)
    water = (b > 0.35) & (b > r + 0.15) & (g > r + 0.05) & ~sky
    vegetation = (g > r + 0.05) & (g > b + 0.02) & (g > 0.25)
    return {"sky": sky, "water": water, "vegetation": vegetation}


def mask_stats(rgb: np.ndarray) -> dict:
    masks = heuristic_masks(rgb)
    total = rgb.shape[0] * rgb.shape[1]
    stats = {name: round(float(mask.sum()) / total, 4)
             for name, mask in masks.items()}
    stats["trainable_fraction"] = round(
        1.0 - float((masks["sky"] | masks["water"]).sum()) / total, 4)
    return stats
