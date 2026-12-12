"""Quality gates: dataset screening before SfM, result scoring after training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def blur_score(path: str | Path) -> float:
    """Variance of the Laplacian; low values mean a blurry frame."""
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    lap = (-4 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1]
           + img[1:-1, :-2] + img[1:-1, 2:])
    return float(lap.var())


def screen_dataset(folder: str | Path, blur_threshold: float = 60.0) -> dict:
    """Intake report the Data Agent uses to accept / repair a capture set."""
    files = sorted(p for p in Path(folder).rglob("*")
                   if p.suffix.lower() in IMAGE_EXTS)
    scores = {str(p): blur_score(p) for p in files}
    blurry = [p for p, s in scores.items() if s < blur_threshold]
    return {
        "image_count": len(files),
        "blurry_count": len(blurry),
        "blurry_files": blurry,
        "min_blur_score": min(scores.values()) if scores else None,
        "usable": len(files) - len(blurry) >= 20,
        "recommendation": (
            "proceed to COLMAP" if len(files) - len(blurry) >= 20
            else "request more / sharper frames before SfM"),
    }


# Acceptance thresholds for a publishable digital-twin asset.
THRESHOLDS = {"psnr_min": 24.0, "ssim_min": 0.80, "lpips_max": 0.25}


def judge_result(metrics: dict) -> dict:
    """Decide accept / refine / escalate from held-out-view metrics."""
    if not metrics:
        return {"verdict": "escalate", "reason": "no metrics produced"}
    psnr = metrics.get("psnr", 0.0)
    ssim = metrics.get("ssim", 0.0)
    lpips = metrics.get("lpips", 1.0)
    if psnr >= THRESHOLDS["psnr_min"] and ssim >= THRESHOLDS["ssim_min"] \
            and lpips <= THRESHOLDS["lpips_max"]:
        return {"verdict": "accept",
                "reason": f"PSNR {psnr:.2f}, SSIM {ssim:.3f}, LPIPS {lpips:.3f} "
                          "all pass the publish gate"}
    if psnr >= 20.0:
        return {"verdict": "refine",
                "reason": f"PSNR {psnr:.2f} is usable but below gate; "
                          "retrain longer / densify more"}
    return {"verdict": "escalate",
            "reason": f"PSNR {psnr:.2f} too low; likely SfM or capture problem, "
                      "needs human review"}
