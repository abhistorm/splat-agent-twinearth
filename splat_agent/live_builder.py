"""Live 3D builder: nothing pre-made.

Every model is generated on the website, at request time, only from the
type and dimensions the user gives in that request. No sample geometry,
no cached catalogue, no default dimensions: missing or invalid input is
an error the UI turns into a question, never a silently invented model.
"""
from __future__ import annotations

import base64
import math
import tempfile
from pathlib import Path

from .models12 import Mesh, write_glb, write_ply

TYPES = ("building", "house", "tree", "plant", "terrain", "field",
         "street", "chair", "box", "cylinder", "sphere", "cone")


def _colour(hex_value):
    if not hex_value:
        return None
    h = str(hex_value).strip().lstrip("#")
    if len(h) != 6:
        raise ValueError("Colour must be a 6 digit hex value like 2dd4bf")
    try:
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        raise ValueError("Colour must be a 6 digit hex value like 2dd4bf")


def _shade(colour, factor):
    return tuple(min(1.0, max(0.0, c * factor)) for c in colour)


def build(spec: dict) -> dict:
    kind = str(spec.get("type") or "").strip().lower()
    if kind not in TYPES:
        raise ValueError("Choose what to build: " + ", ".join(TYPES))
    dims = {}
    for key in ("width", "depth", "height"):
        value = spec.get(key)
        if value is None or value == "":
            raise ValueError(f"Give the {key} in metres. Nothing is pre-filled.")
        value = float(value)
        if not (0.1 <= value <= 500):
            raise ValueError(f"{key} must be between 0.1 and 500 metres")
        dims[key] = value
    w, d, h = dims["width"], dims["depth"], dims["height"]
    floors = spec.get("floors")
    floors = int(floors) if floors not in (None, "") else None
    if floors is not None and not (1 <= floors <= 200):
        raise ValueError("Floors must be between 1 and 200")
    main = _colour(spec.get("color")) or (0.35, 0.65, 0.62)
    dark, light = _shade(main, 0.55), _shade(main, 1.35)
    ground = (0.16, 0.22, 0.18)
    m = Mesh()
    notes = []

    if kind == "building":
        fl = floors or max(1, round(h / 3.1))
        m.ground(max(w, d) * 1.8, ground)
        m.box(0, 0, h / 2, w, d, h, main)
        m.box(0, 0, h + h * 0.012, w * 1.04, d * 1.04, h * 0.025, dark)
        cols = max(2, min(12, round(w / 2.2)))
        for f in range(fl):
            z = h * (f + 0.55) / fl
            for i in range(cols):
                x = -w / 2 + w * (i + 0.5) / cols
                m.box(x, -d / 2 - 0.03, z, w / cols * 0.55, 0.06,
                      h / fl * 0.5, light)
        notes.append(f"{fl} floors from your height and floor count")
    elif kind == "house":
        wall_h, roof_h = h * 0.62, h * 0.38
        m.ground(max(w, d) * 1.9, ground)
        m.box(0, 0, wall_h / 2, w, d, wall_h, main)
        m.cone(0, 0, wall_h, math.hypot(w, d) / 2 * 1.02, roof_h, dark,
               seg=4, rot=math.pi / 4)
        m.box(0, -d / 2 - 0.03, wall_h * 0.32, w * 0.16, 0.06,
              wall_h * 0.64, dark)
        for x in (-w * 0.28, w * 0.28):
            m.box(x, -d / 2 - 0.03, wall_h * 0.6, w * 0.18, 0.06,
                  wall_h * 0.32, light)
    elif kind == "tree":
        m.ground(max(w, d) * 1.7, ground)
        m.cylinder(0, 0, 0, w * 0.07, h * 0.48, (0.42, 0.28, 0.16),
                   r2=w * 0.045)
        m.sphere(0, 0, h * 0.74, w / 2, d / 2, h * 0.27, main)
        m.sphere(-w * 0.28, d * 0.1, h * 0.6, w * 0.3, d * 0.3, h * 0.18, dark)
        m.sphere(w * 0.28, -d * 0.08, h * 0.64, w * 0.3, d * 0.3, h * 0.18, light)
    elif kind == "plant":
        m.ground(max(w, d) * 1.6, ground)
        m.cylinder(0, 0, 0, w * 0.32, h * 0.3, dark, r2=w * 0.24)
        m.cylinder(0, 0, h * 0.28, w * 0.035, h * 0.4, _shade(main, 0.7))
        for i in range(14):
            a = 2 * math.pi * i / 14
            r = w * (0.18 + 0.16 * ((i * 37) % 5) / 4)
            m.sphere(r * math.cos(a), r * math.sin(a),
                     h * (0.68 + 0.2 * ((i * 53) % 5) / 4),
                     w * 0.16, d * 0.07, h * 0.045,
                     main if i % 2 else light, seg=10, rings=6)
    elif kind == "terrain":
        seed = int(spec.get("seed") or 1)
        m.terrain(max(w, d), h, main, n=30, seed=seed, snow=(0.95, 0.97, 1.0))
        notes.append("Relief generated from your size, height and seed")
    elif kind == "field":
        m.ground(max(w, d) * 1.15, (0.42, 0.34, 0.2))
        rows = max(2, min(16, round(d / 2)))
        cols = max(2, min(20, round(w / 1.6)))
        for row in range(rows):
            for i in range(cols):
                x = -w / 2 + w * (i + 0.5) / cols
                y = -d / 2 + d * (row + 0.5) / rows
                m.cone(x, y, 0, min(w / cols, d / rows) * 0.34,
                       h * (0.75 + 0.25 * ((row * 7 + i * 13) % 5) / 4),
                       main if (row + i) % 2 else light, seg=8)
        notes.append(f"{rows} crop rows, {cols} plants per row")
    elif kind == "street":
        m.ground(max(w, d) * 1.15, (0.12, 0.13, 0.16))
        m.box(0, 0, 0.03, w, d * 0.42, 0.06, (0.2, 0.2, 0.23))
        lamps = max(2, min(10, round(w / 7)))
        for i in range(lamps):
            x = -w / 2 + w * (i + 0.5) / lamps
            m.box(x, 0, 0.09, w / lamps * 0.4, d * 0.025, 0.04,
                  (0.95, 0.85, 0.4))
            m.cylinder(x, -d * 0.3, 0, 0.09, h * 0.55, (0.35, 0.38, 0.42), seg=8)
            m.sphere(x, -d * 0.3, h * 0.58, h * 0.05, h * 0.05, h * 0.05,
                     (1.0, 0.78, 0.38), seg=12, rings=8)
        blocks = max(2, min(8, round(w / 6)))
        for i in range(blocks):
            bh = h * (0.65 + 0.35 * ((i * 29) % 5) / 4)
            x = -w / 2 + w * (i + 0.5) / blocks
            m.box(x, d * 0.34, bh / 2, w / blocks * 0.78, d * 0.3, bh, main)
    elif kind == "chair":
        m.ground(max(w, d) * 2.2, ground)
        seat = h * 0.46
        m.box(0, 0, seat, w, d, h * 0.06, main)
        for x in (-w * 0.42, w * 0.42):
            for y in (-d * 0.42, d * 0.42):
                m.cylinder(x, y, 0, w * 0.045, seat, dark, seg=8)
        m.box(0, d * 0.44, seat + (h - seat) / 2, w, d * 0.09, h - seat, main)
    elif kind == "box":
        m.box(0, 0, h / 2, w, d, h, main)
    elif kind == "cylinder":
        m.cylinder(0, 0, 0, w / 2, h, main, seg=28)
        notes.append("Diameter uses your width; depth is recorded in the spec")
    elif kind == "sphere":
        m.sphere(0, 0, h / 2, w / 2, d / 2, h / 2, main, seg=28, rings=18)
    elif kind == "cone":
        m.cone(0, 0, 0, w / 2, h, main, seg=28)
        notes.append("Base diameter uses your width; depth is recorded in the spec")

    with tempfile.TemporaryDirectory() as tmp:
        glb_path, ply_path = Path(tmp) / "model.glb", Path(tmp) / "model.ply"
        verts, faces = write_glb(m, glb_path)
        write_ply(m, ply_path)
        glb_b64 = base64.b64encode(glb_path.read_bytes()).decode()
        ply_b64 = base64.b64encode(ply_path.read_bytes()).decode()
    return {
        "generated_live": True,
        "pre_made": False,
        "type": kind,
        "input": {"type": kind, "width_m": w, "depth_m": d, "height_m": h,
                  "floors": floors, "color": spec.get("color") or "default teal"},
        "vertices": verts, "faces": faces,
        "footprint_m2": round(w * d, 2),
        "bounding_volume_m3": round(w * d * h, 2),
        "notes": notes,
        "glb_b64": glb_b64, "ply_b64": ply_b64,
        "filename": f"twinearth-{kind}-live",
        "honesty": "Generated just now on this website from your type and "
                   "dimensions. It is a parametric model, not a measured "
                   "scan. Your photo or map place models the real object.",
    }
