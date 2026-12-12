"""Pre-training quality prediction.

Estimates achievable PSNR from capture statistics before any GPU spend,
so the agent can ask for better capture instead of training a bad twin.
Heuristic model; coefficients are recalibrated from logged job outcomes.
"""
from __future__ import annotations

import math


def predict_psnr(image_count: int, megapixels: float, blurry_fraction: float,
                 overlap: float = 0.75, sky_fraction: float = 0.1) -> dict:
    score = 21.0
    score += 3.2 * math.log10(max(image_count, 1) / 50.0 + 1)   # more views
    score += 1.1 * math.log2(max(megapixels, 1) / 4.0 + 1)      # resolution
    score += 4.0 * (overlap - 0.6)                               # overlap
    score -= 6.0 * blurry_fraction                               # blur hurts
    score -= 2.0 * sky_fraction                                  # wasted pixels
    psnr = round(max(12.0, min(score, 34.0)), 2)
    verdict = ("train" if psnr >= 24 else
               "train_with_warning" if psnr >= 20 else "recapture")
    return {"predicted_psnr": psnr, "verdict": verdict,
            "advice": {"train": "capture looks sufficient",
                       "train_with_warning": "usable; more overlap would help",
                       "recapture": "request sharper / more overlapping frames"}[verdict]}
