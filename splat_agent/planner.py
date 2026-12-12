"""Planner Agent: choose a training configuration from dataset + hardware."""
from __future__ import annotations


def plan_config(image_count: int, megapixels: float, vram_gb: float,
                scene_type: str = "outdoor") -> dict:
    """Heuristic policy, refined over time from logged job outcomes."""
    cfg = {
        "iterations": 30000,
        "position_lr_init": 0.00016,
        "densify_grad_threshold": 0.0002,
        "resolution": -1,               # native, downscaled if >1.6k px wide
        "data_device": "cuda",
        "matcher": "exhaustive" if image_count <= 300 else "sequential",
        "max_features": 8192,
    }
    # Large aerial / drone captures: sequential matching scales far better.
    if scene_type in {"aerial", "drone", "geospatial"}:
        cfg["matcher"] = "sequential"
        cfg["iterations"] = 40000       # wide scenes need more densification
    # Tight VRAM: trade resolution for stability instead of crashing.
    if vram_gb < 10 or megapixels > 12:
        cfg["resolution"] = 2
        cfg["data_device"] = "cpu"
    if vram_gb >= 24:
        cfg["densify_grad_threshold"] = 0.00015   # richer detail, VRAM allows
    # Very small captures overfit quickly; stop earlier.
    if image_count < 60:
        cfg["iterations"] = 15000
    cfg["rationale"] = (
        f"{image_count} images @ {megapixels}MP on {vram_gb}GB VRAM "
        f"({scene_type}) -> {cfg['matcher']} matching, "
        f"{cfg['iterations']} iterations, resolution x1/{cfg['resolution'] if cfg['resolution'] > 0 else 1}")
    return cfg
