"""Low light RGB / NIR routing and point cloud metrics for SplatAgent.

Built for the Tree GS low light question raised by Vaibhav Sir:
RGB is already strong in daylight, NIR may only help in low light,
so first test the theory before changing any architecture.

Rules honoured here, exactly as instructed in the group:
1. No brightening of images. Inputs are measured as captured.
2. No rendering metrics. Only point cloud generation metrics.
3. Three routes are compared: RGB, NIR and RGB+NIR in dark conditions.
4. LED light has almost no NIR, halogen and sunlight do, so the light
   source is part of the decision and must be recorded.

This module makes no experimental claim. It routes a capture, builds the
experiment matrix, and computes metrics once real point clouds exist.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROUTES = ("RGB", "NIR", "RGB+NIR")
LIGHT_SOURCES_WITH_NIR = {"halogen", "sunlight", "daylight", "tungsten"}
LIGHT_SOURCES_WITHOUT_NIR = {"led", "fluorescent"}


def image_light_stats(path: str | Path) -> dict:
    """Brightness and noise statistics of one frame, as captured.

    No brightening or tone mapping is applied. SNR here is a simple
    signal to noise proxy: mean divided by the standard deviation of a
    high pass residual, useful only for comparing frames of one scene.
    """
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    residual = img[1:-1, 1:-1] - 0.25 * (
        img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:])
    noise = float(residual.std()) or 1e-9
    mean = float(img.mean())
    return {
        "file": str(path),
        "mean_brightness_0_255": round(mean, 2),
        "brightness_fraction": round(mean / 255.0, 4),
        "dark_pixel_fraction": round(float((img < 16).mean()), 4),
        "snr_proxy_db": round(float(20 * np.log10(max(mean, 1e-9) / noise)), 2),
    }


def classify_light(mean_brightness_0_255: float) -> str:
    """Coarse light band from mean brightness of an unbrightened frame."""
    if mean_brightness_0_255 >= 90:
        return "normal light"
    if mean_brightness_0_255 >= 40:
        return "low light"
    return "dark"


def recommend_route(light_band: str, light_source: str,
                    has_nir_camera: bool = True) -> dict:
    """Which route to run, following the theory first instruction."""
    source = (light_source or "").strip().lower()
    if light_band == "normal light":
        return {"route": "RGB",
                "reason": "RGB is already strong in daylight, NIR is not "
                          "expected to help here"}
    if not has_nir_camera:
        return {"route": "RGB",
                "reason": "no NIR camera available, record the RGB dark "
                          "baseline only"}
    if source in LIGHT_SOURCES_WITHOUT_NIR:
        return {"route": "RGB+NIR (test, expect little NIR signal)",
                "reason": f"{source} light has almost no NIR, so a passive "
                          "NIR camera may see almost nothing. Still record "
                          "it, that negative result is part of the theory test"}
    if source in LIGHT_SOURCES_WITH_NIR:
        return {"route": "RGB+NIR",
                "reason": f"{source} light contains NIR, this is the "
                          "condition where NIR can plausibly help COLMAP "
                          "keep camera poses and dense points in the dark"}
    return {"route": "RGB+NIR (record light source first)",
            "reason": "light source unknown, the result cannot be "
                      "interpreted without it"}


def experiment_matrix(light_levels=("normal", "1/10", "1/30", "1/100"),
                      light_sources=("halogen", "LED")) -> list[dict]:
    """Full RGB vs NIR vs RGB+NIR test matrix, point cloud metrics only."""
    rows = []
    for source in light_sources:
        for level in light_levels:
            for route in ROUTES:
                rows.append({
                    "light_source": source,
                    "light_level": level,
                    "route": route,
                    "brightening": "none, images used as captured",
                    "metrics": "point cloud only: pose recovery rate, "
                               "dense point count, Chamfer, precision, "
                               "recall, F score at threshold, RMSE",
                    "rendering_metrics": "not recorded, per instruction",
                })
    return rows


def _nearest(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    dist, _ = cKDTree(reference).query(query, workers=1)
    return np.asarray(dist, dtype=np.float64)


def point_cloud_metrics(reference: np.ndarray, candidate: np.ndarray,
                        threshold: float = 0.02) -> dict:
    """Dense point cloud quality of candidate against a reference cloud.

    Units follow the input clouds, metres if the clouds are metric.
    Precision is the share of candidate points within threshold of the
    reference, recall is the share of reference surface covered, and the
    F score combines them. Chamfer is the mean of both directions.
    """
    ref = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1, 3)
    if len(ref) == 0 or len(cand) == 0:
        return {"verdict": "no 3D", "reference_points": int(len(ref)),
                "candidate_points": int(len(cand)),
                "reason": "empty cloud, COLMAP produced no dense 3D"}
    d_cand = _nearest(ref, cand)
    d_ref = _nearest(cand, ref)
    precision = float((d_cand <= threshold).mean())
    recall = float((d_ref <= threshold).mean())
    f_score = (2 * precision * recall / (precision + recall)
               if precision + recall > 0 else 0.0)
    return {
        "verdict": "measured",
        "reference_points": int(len(ref)),
        "candidate_points": int(len(cand)),
        "density_ratio": round(len(cand) / len(ref), 4),
        "chamfer": round(float(0.5 * (d_cand.mean() + d_ref.mean())), 6),
        "rmse": round(float(np.sqrt(np.mean(
            np.concatenate([d_cand, d_ref]) ** 2))), 6),
        "precision_at_threshold": round(precision, 4),
        "recall_at_threshold": round(recall, 4),
        "f_score_at_threshold": round(f_score, 4),
        "threshold": threshold,
    }


def pose_recovery_gate(registered_images: int, total_images: int) -> dict:
    """COLMAP camera pose recovery, the first thing darkness breaks."""
    if total_images <= 0:
        return {"verdict": "escalate", "reason": "no images supplied"}
    rate = registered_images / total_images
    if rate >= 0.9:
        verdict = "poses recovered"
    elif rate > 0:
        verdict = "poses partly recovered"
    else:
        verdict = "no 3D, camera poses failed"
    return {"verdict": verdict,
            "registered_images": registered_images,
            "total_images": total_images,
            "pose_recovery_rate": round(rate, 4)}
