"""Upload Agent: data-preparation + QA for user-uploaded capture photos.

This is the first stage of the Agentic AI pipeline from the assignment:
when a user uploads drone/phone photos, the agent inspects every frame
(resolution, sharpness, exposure, EXIF GPS, duplicates), decides which
frames to keep, estimates capture coverage, and hands a clean, planned
job to the Planner / SfM / Cost / QA agents.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

from . import cost, planner, predict, sfm


def _sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian — higher means sharper."""
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    return float(lap.var())


def _exif_gps(img: Image.Image) -> tuple[float, float] | None:
    try:
        exif = img.getexif()
        gps_ifd = exif.get_ifd(0x8825) if exif else {}
    except Exception:
        return None
    if not gps_ifd:
        return None
    gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}

    def dms(values, ref):
        d, m, s = (float(v) for v in values)
        value = d + m / 60 + s / 3600
        return -value if ref in ("S", "W") else value

    try:
        return (round(dms(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N")), 6),
                round(dms(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E")), 6))
    except Exception:
        return None


def analyze_uploads(files: list[tuple[str, bytes]],
                    scene_type: str = "aerial") -> dict:
    """Run the full data-prep agent chain over uploaded photos."""
    frames = []
    seen_hashes: dict[str, str] = {}
    for name, data in files:
        digest = hashlib.sha1(data).hexdigest()[:12]
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            frames.append({"name": name, "ok": False,
                           "verdict": "reject",
                           "reason": "not a readable image"})
            continue
        gray = np.asarray(img.convert("L").resize(
            (min(img.width, 512),
             max(1, int(img.height * min(img.width, 512) / img.width)))),
            dtype=np.float64)
        sharp = _sharpness(gray)
        brightness = float(gray.mean())
        gps = _exif_gps(img)
        duplicate_of = seen_hashes.get(digest)
        seen_hashes[digest] = name
        if duplicate_of:
            verdict, reason = "reject", f"duplicate of {duplicate_of}"
        elif sharp < 25:
            verdict, reason = "reject", "too blurry for SfM feature matching"
        elif brightness < 25 or brightness > 240:
            verdict, reason = "reject", "severely under/over-exposed"
        elif sharp < 80:
            verdict, reason = "keep", "usable, slightly soft"
        else:
            verdict, reason = "keep", "sharp and well exposed"
        frames.append({
            "name": name, "ok": True,
            "width": img.width, "height": img.height,
            "megapixels": round(img.width * img.height / 1e6, 2),
            "sharpness": round(sharp, 1),
            "brightness": round(brightness, 1),
            "gps": list(gps) if gps else None,
            "verdict": verdict, "reason": reason,
        })

    kept = [f for f in frames if f.get("verdict") == "keep"]
    rejected = [f for f in frames if f.get("verdict") != "keep"]
    gps_points = [f["gps"] for f in kept if f.get("gps")]
    centre = None
    if gps_points:
        centre = {"lat": round(float(np.mean([p[0] for p in gps_points])), 6),
                  "lon": round(float(np.mean([p[1] for p in gps_points])), 6),
                  "gps_frames": len(gps_points)}
    decisions = [
        {"agent": "Upload/Data-Prep",
         "decision": f"{len(kept)}/{len(frames)} frames kept, "
                     f"{len(rejected)} rejected (blur/duplicates/exposure)"},
    ]
    plan = None
    if kept:
        megapixels = float(np.mean([f["megapixels"] for f in kept]))
        config = planner.plan_config(len(kept), megapixels, 16.0,
                                     scene_type)
        sfm_plan = sfm.plan_sfm(len(kept), scene_type,
                                gps_accuracy_m=3.0 if gps_points else None,
                                has_rtk=False)
        quote = cost.estimate(len(kept), megapixels,
                              config["iterations"], scene_type)
        blurry = len(rejected) / max(len(frames), 1)
        quality = predict.predict_psnr(len(kept), megapixels, blurry)
        plan = {"config": config, "sfm": sfm_plan, "quote": quote,
                "predicted_quality": quality,
                "mean_megapixels": round(megapixels, 2)}
        decisions += [
            {"agent": "Planner", "decision": config["rationale"]},
            {"agent": "SfM", "decision":
             f"{sfm_plan['engine']} + {sfm_plan['matcher']} matcher, "
             f"GPS prior: {sfm_plan['gps_mode']}"},
            {"agent": "Cost", "decision":
             f"cheapest fitting GPU: {quote['recommended']['gpu']} "
             f"(${quote['recommended']['usd']}, "
             f"~{quote['recommended']['minutes']} min)"},
            {"agent": "QA", "decision":
             f"predicted PSNR {quality['predicted_psnr']} dB "
             f"before training"},
        ]
        if centre:
            decisions.append(
                {"agent": "Geo", "decision":
                 f"capture centre from EXIF GPS: {centre['lat']}, "
                 f"{centre['lon']} — twin will be georeferenced there"})
    else:
        decisions.append(
            {"agent": "QA", "decision":
             "no usable frames — upload sharper, overlapping photos"})
    return {
        "frames": frames,
        "kept": len(kept), "rejected": len(rejected),
        "centre": centre, "plan": plan, "decisions": decisions,
        "next_step": ("Send kept frames to a GPU worker running COLMAP + "
                      "official 3DGS (see Colab notebook), or build the "
                      "real-world twin of the capture centre from the map "
                      "above." if kept else
                      "Re-capture with 70-80% overlap, sharp focus and "
                      "even lighting, then upload again."),
    }
