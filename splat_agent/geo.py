"""Geospatial layer: CRS metadata, 3D Tiles, measurement, change detection."""
from __future__ import annotations

import math

import numpy as np


def footprint_polygon(lat: float, lon: float, radius_m: float,
                      points: int = 16) -> list[list[float]]:
    """Approximate circular capture footprint as [lon, lat] ring (GeoJSON)."""
    ring = []
    for i in range(points + 1):
        ang = 2 * math.pi * i / points
        dlat = radius_m * math.cos(ang) / 111_320.0
        dlon = radius_m * math.sin(ang) / (111_320.0 * math.cos(math.radians(lat)))
        ring.append([round(lon + dlon, 7), round(lat + dlat, 7)])
    return ring


def tileset_json(lat: float, lon: float, height_m: float, radius_m: float,
                 content_uri: str = "scene.ply") -> dict:
    """Minimal OGC 3D Tiles 1.1 tileset with a geographic bounding region."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * math.cos(math.radians(lat)))
    return {
        "asset": {"version": "1.1", "generator": "TwinEarth.ai"},
        "geometricError": radius_m,
        "root": {
            "boundingVolume": {"region": [
                math.radians(lon - dlon), math.radians(lat - dlat),
                math.radians(lon + dlon), math.radians(lat + dlat),
                0.0, height_m]},
            "geometricError": radius_m / 2,
            "refine": "REPLACE",
            "content": {"uri": content_uri},
            "extras": {"crs": "EPSG:4979", "centre": [lon, lat, height_m]},
        },
    }


def polygon_area_m2(ring_lonlat: list[list[float]]) -> float:
    """Shoelace area on a local equirectangular projection (metres^2)."""
    if len(ring_lonlat) < 3:
        return 0.0
    lat0 = math.radians(ring_lonlat[0][1])
    pts = [(lon * 111_320.0 * math.cos(lat0), lat * 111_320.0)
           for lon, lat in ring_lonlat]
    area = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def volume_m3(area_m2: float, mean_height_m: float) -> float:
    """Rough stockpile/building volume from footprint area and mean height."""
    return area_m2 * mean_height_m


def change_detection(before: np.ndarray, after: np.ndarray,
                     threshold: float = 0.18) -> dict:
    """Pixel change map between two co-registered renders/orthomosaics.

    Returns changed-pixel fraction and a boolean mask.  In production this
    runs on orthomosaics/DEMs; the same math drives the temporal twin diff.
    """
    if before.shape != after.shape:
        raise ValueError("images must be co-registered (same shape)")
    diff = np.abs(before.astype(np.float64) - after.astype(np.float64))
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    if diff.max() > 1.5:            # 0-255 input
        diff = diff / 255.0
    mask = diff > threshold
    return {"changed_fraction": float(mask.mean()),
            "changed_pixels": int(mask.sum()),
            "mean_diff": float(diff.mean()), "mask": mask}


def merge_tilesets(tilesets: list[dict]) -> dict:
    """Merge per-scene 3D Tiles tilesets into one city-scale tileset.

    Each scene becomes a child tile under a single root whose bounding
    region is the union of the children — the multi-scene tiling step that
    lets one viewer stream a whole city twin instead of one capture.
    """
    if not tilesets:
        raise ValueError("at least one tileset is required")
    children = [t["root"] for t in tilesets]
    regions = [c["boundingVolume"]["region"] for c in children]
    union = [min(r[0] for r in regions), min(r[1] for r in regions),
             max(r[2] for r in regions), max(r[3] for r in regions),
             min(r[4] for r in regions), max(r[5] for r in regions)]
    return {
        "asset": {"version": "1.1", "generator": "TwinEarth.ai"},
        "geometricError": max(t.get("geometricError", 0) for t in tilesets),
        "root": {
            "boundingVolume": {"region": union},
            "geometricError": max(c.get("geometricError", 0) for c in children),
            "refine": "ADD",
            "children": children,
            "extras": {"scenes": len(children), "crs": "EPSG:4979"},
        },
    }


def tile_manifest(tiles: dict[str, dict]) -> dict[str, str]:
    """Content hash per tile id — the basis for incremental twin updates."""
    import hashlib
    import json as _json

    return {tile_id: hashlib.sha256(
        _json.dumps(tile, sort_keys=True).encode()).hexdigest()[:16]
        for tile_id, tile in tiles.items()}


def incremental_update(old_manifest: dict[str, str],
                       new_manifest: dict[str, str]) -> dict:
    """Diff two tile manifests: only added/changed tiles need re-streaming."""
    added = sorted(set(new_manifest) - set(old_manifest))
    removed = sorted(set(old_manifest) - set(new_manifest))
    changed = sorted(t for t in set(old_manifest) & set(new_manifest)
                     if old_manifest[t] != new_manifest[t])
    unchanged = sorted(t for t in set(old_manifest) & set(new_manifest)
                       if old_manifest[t] == new_manifest[t])
    total = max(len(new_manifest), 1)
    return {
        "added": added, "changed": changed, "removed": removed,
        "unchanged": unchanged,
        "rebuild_fraction": round((len(added) + len(changed)) / total, 4),
    }
