"""Drone flight-plan agent: lawnmower survey grid with overlap control."""
from __future__ import annotations

import math


def survey_plan(lat: float, lon: float, width_m: float, height_m: float,
                altitude_m: float = 60.0, fov_deg: float = 70.0,
                front_overlap: float = 0.8, side_overlap: float = 0.7) -> dict:
    """Waypoints + photo positions for a nadir mapping mission."""
    footprint_w = 2 * altitude_m * math.tan(math.radians(fov_deg / 2))
    footprint_h = footprint_w * 0.75
    line_spacing = footprint_w * (1 - side_overlap)
    photo_spacing = footprint_h * (1 - front_overlap)
    lines = max(1, math.ceil(width_m / line_spacing))
    per_line = max(1, math.ceil(height_m / photo_spacing))
    waypoints = []
    for i in range(lines):
        x = -width_m / 2 + i * line_spacing
        ys = [(-height_m / 2 + j * photo_spacing) for j in range(per_line)]
        if i % 2:
            ys.reverse()                      # boustrophedon path
        for y in ys:
            waypoints.append({
                "lat": round(lat + y / 111_320.0, 7),
                "lon": round(lon + x / (111_320.0 *
                                        math.cos(math.radians(lat))), 7),
                "altitude_m": altitude_m})
    return {"waypoints": waypoints, "photo_count": len(waypoints),
            "lines": lines, "footprint_m": [round(footprint_w, 1),
                                            round(footprint_h, 1)],
            "gsd_cm_per_px": round(footprint_w * 100 / 4000, 2)}
