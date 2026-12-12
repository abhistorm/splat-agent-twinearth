"""Orthomosaic + DEM products from a reconstructed point cloud.

Every serious geospatial twin (TwinEarth, Pix4D, DroneDeploy, Esri) ships
more than a 3D view: planners need a measurable top-down orthomosaic and a
digital elevation model (DEM) from the same capture.  This module derives
both from the coloured point cloud the pipeline already produces — the
highest point in each ground cell wins, which is the standard
DSM-style rasterisation for a first product.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image


def read_ply_points(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read an ASCII PLY: returns (xyz float array, rgb uint8 array or None).

    Convention in this project: x = east, y = elevation, z = south.
    """
    lines = Path(path).read_text().splitlines()
    head_end = lines.index("end_header")
    rows = [line.split() for line in lines[head_end + 1:] if line.strip()]
    data = np.array([[float(v) for v in row] for row in rows])
    xyz = data[:, :3]
    rgb = data[:, 3:6].astype(np.uint8) if data.shape[1] >= 6 else None
    return xyz, rgb


def rasterize(xyz: np.ndarray, rgb: np.ndarray | None = None,
              grid: int = 256) -> dict:
    """Rasterise points into a DEM (max elevation/cell) + orthomosaic.

    Returns dem (float, NaN where empty), ortho (uint8 RGB), coverage and
    elevation statistics.  Empty cells are filled from the nearest row
    mean so the exported images have no holes; coverage reports the true
    measured fraction.
    """
    if len(xyz) == 0:
        raise ValueError("no points to rasterize")
    x, elev, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cols = np.clip(((x - x.min()) / max(float(np.ptp(x)), 1e-9) * (grid - 1)).astype(int),
                   0, grid - 1)
    rows = np.clip(((z - z.min()) / max(float(np.ptp(z)), 1e-9) * (grid - 1)).astype(int),
                   0, grid - 1)
    dem = np.full((grid, grid), np.nan)
    ortho = np.zeros((grid, grid, 3), dtype=np.uint8)
    # Highest point per cell wins: process in ascending elevation order.
    order = np.argsort(elev)
    dem[rows[order], cols[order]] = elev[order]
    if rgb is not None:
        ortho[rows[order], cols[order]] = rgb[order]
    coverage = float(np.isfinite(dem).mean())
    filled = dem.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_means = np.nanmean(dem, axis=1)
    global_mean = float(np.nanmean(dem)) if np.isfinite(dem).any() else 0.0
    for r in range(grid):
        mask = ~np.isfinite(filled[r])
        filled[r, mask] = row_means[r] if np.isfinite(row_means[r]) else global_mean
    return {
        "dem": filled,
        "ortho": ortho,
        "coverage": round(coverage, 4),
        "elevation_min": round(float(elev.min()), 3),
        "elevation_max": round(float(elev.max()), 3),
        "elevation_mean": round(float(elev.mean()), 3),
        "points": int(len(xyz)),
        "grid": grid,
    }


def hillshade(dem: np.ndarray, azimuth_deg: float = 315.0,
              altitude_deg: float = 45.0, cell_size_m: float = 1.0,
              exaggeration: float = 2.5) -> np.ndarray:
    """Classic hillshade rendering of a DEM as a uint8 grayscale image.

    Gradient is computed per metre (cell_size_m) with vertical
    exaggeration — per-pixel gradients on a real DEM are ~0 and render
    as flat grey.
    """
    gy, gx = np.gradient(dem * exaggeration, cell_size_m)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gy, gx)
    azimuth = np.radians(360.0 - azimuth_deg + 90.0)
    altitude = np.radians(altitude_deg)
    shade = (np.sin(altitude) * np.cos(slope)
             + np.cos(altitude) * np.sin(slope) * np.cos(azimuth - aspect))
    return (np.clip(shade, 0, 1) * 255).astype(np.uint8)


def save_products(xyz: np.ndarray, rgb: np.ndarray | None,
                  out_dir: str | Path, grid: int = 256) -> dict:
    """Write orthomosaic.png, dem_hillshade.png, dem.npy and a JSON summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = rasterize(xyz, rgb, grid=grid)
    Image.fromarray(result["ortho"]).save(out / "orthomosaic.png")
    Image.fromarray(hillshade(result["dem"])).save(out / "dem_hillshade.png")
    np.save(out / "dem.npy", result["dem"])
    summary = {k: v for k, v in result.items() if k not in {"dem", "ortho"}}
    summary["files"] = ["orthomosaic.png", "dem_hillshade.png", "dem.npy"]
    (out / "products_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
