"""Cost Estimator + GPU Router agents.

Predict GPU time and price before a job starts, and route it to the
cheapest GPU that fits — so customers see a quote, not a surprise bill.
Rates are indicative cloud prices (USD/hour), editable per deployment.
"""
from __future__ import annotations

GPU_CATALOG = [
    {"name": "T4", "vram_gb": 16, "usd_per_hour": 0.35, "speed": 1.0},
    {"name": "L4", "vram_gb": 24, "usd_per_hour": 0.60, "speed": 1.7},
    {"name": "A10G", "vram_gb": 24, "usd_per_hour": 0.75, "speed": 2.0},
    {"name": "A100", "vram_gb": 40, "usd_per_hour": 1.60, "speed": 3.6},
]


def estimate(image_count: int, megapixels: float, iterations: int = 30000,
             scene_type: str = "outdoor") -> dict:
    """Heuristic runtime model calibrated on published 3DGS timings."""
    sfm_min = 0.06 * image_count * (megapixels / 8.0) ** 0.5
    train_min_t4 = (iterations / 30000.0) * (8.0 + 0.045 * image_count) \
        * (megapixels / 8.0) ** 0.4
    if scene_type in {"aerial", "geospatial"}:
        train_min_t4 *= 1.25
    vram_needed = 6.0 + 0.55 * megapixels + (4.0 if image_count > 400 else 0.0)
    options = []
    for gpu in GPU_CATALOG:
        if gpu["vram_gb"] < vram_needed:
            continue
        minutes = sfm_min / gpu["speed"] + train_min_t4 / gpu["speed"]
        options.append({"gpu": gpu["name"], "vram_gb": gpu["vram_gb"],
                        "minutes": round(minutes, 1),
                        "usd": round(minutes / 60.0 * gpu["usd_per_hour"], 3)})
    options.sort(key=lambda o: o["usd"])
    return {"image_count": image_count, "megapixels": megapixels,
            "iterations": iterations, "vram_needed_gb": round(vram_needed, 1),
            "options": options,
            "recommended": options[0] if options else None}
