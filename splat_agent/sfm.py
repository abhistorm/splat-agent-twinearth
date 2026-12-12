"""GPS/RTK-aware SfM planning.

The agent does not blindly run COLMAP on every capture.  It picks the
reconstruction engine and the strength of the GPS priors from the capture
size, scene type and positioning accuracy, then emits the exact commands a
worker should execute.  This mirrors how production photogrammetry stacks
(Pix4D / DroneDeploy class tools) adapt to RTK drone surveys versus
hand-held phone captures.
"""
from __future__ import annotations

import math
from pathlib import Path


def _dms_to_degrees(dms, ref: str) -> float:
    """Convert EXIF (degrees, minutes, seconds) + hemisphere ref to decimal."""
    degrees, minutes, seconds = (float(v) for v in dms)
    value = degrees + minutes / 60.0 + seconds / 3600.0
    return -value if ref in {"S", "W"} else value


def extract_gps_exif(image_path: str | Path) -> dict | None:
    """Read GPS latitude/longitude/altitude from a JPEG's EXIF, if present."""
    from PIL import Image
    from PIL.ExifTags import GPSTAGS, TAGS

    with Image.open(image_path) as img:
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825)  # GPSInfo IFD
        if not gps_ifd:
            return None
        gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
    if "GPSLatitude" not in gps or "GPSLongitude" not in gps:
        return None
    result = {
        "lat": _dms_to_degrees(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N")),
        "lon": _dms_to_degrees(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E")),
    }
    if "GPSAltitude" in gps:
        altitude = float(gps["GPSAltitude"])
        result["altitude_m"] = -altitude if gps.get("GPSAltitudeRef") == 1 else altitude
    return result


def assess_capture(gps_points: list[dict]) -> dict:
    """Coverage statistics for a set of camera GPS positions.

    Flags capture gaps (a common cause of SfM registration failure) before
    any GPU time is spent.
    """
    if len(gps_points) < 2:
        return {"points": len(gps_points), "verdict": "insufficient_gps",
                "gaps": []}
    lat0 = math.radians(gps_points[0]["lat"])
    xy = [(p["lon"] * 111_320.0 * math.cos(lat0), p["lat"] * 111_320.0)
          for p in gps_points]
    steps = [math.dist(a, b) for a, b in zip(xy, xy[1:])]
    steps_sorted = sorted(steps)
    median = steps_sorted[len(steps_sorted) // 2]
    gaps = [{"after_index": i, "distance_m": round(d, 1)}
            for i, d in enumerate(steps) if median > 0 and d > 3 * median]
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    return {
        "points": len(gps_points),
        "extent_m": [round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)],
        "median_step_m": round(median, 2),
        "max_step_m": round(max(steps), 1),
        "gaps": gaps,
        "verdict": "recapture_gap" if gaps else "coverage_ok",
    }


def plan_sfm(image_count: int, scene_type: str = "outdoor",
             gps_accuracy_m: float | None = None, has_rtk: bool = False,
             overlap: float = 0.75) -> dict:
    """Choose SfM engine, matcher, GPS-prior strength and quality gates."""
    aerial = scene_type in {"aerial", "drone", "geospatial"}
    if image_count >= 1500:
        engine, matcher = "glomap", "sequential+vocab_tree"
        reason = "large capture: GLOMAP global SfM scales far beyond incremental COLMAP"
    elif aerial and image_count >= 400:
        engine, matcher = "colmap", "sequential+vocab_tree"
        reason = "aerial strip capture: sequential matching with loop closure"
    elif image_count <= 80:
        engine, matcher = "colmap", "exhaustive"
        reason = "small capture: exhaustive matching maximises registration"
    else:
        engine, matcher = "colmap", "sequential"
        reason = "medium capture: sequential matching balances speed and robustness"

    if has_rtk or (gps_accuracy_m is not None and gps_accuracy_m <= 0.1):
        gps_mode, alignment = "strong_priors", "rtk"
        scale_note = "centimetre-level absolute scale from RTK priors"
    elif gps_accuracy_m is not None and gps_accuracy_m <= 3.0:
        gps_mode, alignment = "weak_priors", "gps"
        scale_note = "metre-level georeferencing from GPS priors"
    elif gps_accuracy_m is not None and gps_accuracy_m <= 10.0:
        gps_mode, alignment = "initial_alignment_only", "gps"
        scale_note = "GPS used only to initialise; scale from ground control advised"
    else:
        gps_mode, alignment = "none", "similarity"
        scale_note = "no usable GPS: relative scale, ground control points required"

    if engine == "glomap":
        commands = [
            "colmap feature_extractor --database_path db.db --image_path images",
            "colmap sequential_matcher --database_path db.db",
            "glomap mapper --database_path db.db --image_path images --output_path sparse",
        ]
    else:
        commands = [
            "colmap feature_extractor --database_path db.db --image_path images",
            f"colmap {matcher.split('+')[0]}_matcher --database_path db.db",
            "colmap mapper --database_path db.db --image_path images --output_path sparse",
        ]
    if gps_mode in {"strong_priors", "weak_priors"}:
        commands.append(
            "colmap model_aligner --input_path sparse/0 --output_path sparse_aligned "
            "--ref_images_path gps.txt --alignment_type enu")

    return {
        "engine": engine,
        "matcher": matcher,
        "reason": reason,
        "gps_mode": gps_mode,
        "alignment": alignment,
        "scale_note": scale_note,
        "overlap": overlap,
        "commands": commands,
        "quality_gates": {
            "min_registered_ratio": 0.85 if aerial else 0.75,
            "max_mean_reprojection_error_px": 1.0,
            "min_track_length": 3,
        },
        "fallback": ("hloc (SuperPoint+SuperGlue) if registration ratio "
                     "misses the gate, then re-plan with sequential matching"),
    }
