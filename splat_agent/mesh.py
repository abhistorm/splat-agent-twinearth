"""Mesh export + LOD: heightfield OBJ from a render, PLY downsampling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def heightfield_obj(image_path: str | Path, out_path: str | Path,
                    step: int = 2, height_scale: float = 8.0) -> dict:
    """Triangulated terrain/building mesh (OBJ) from image brightness."""
    img = np.asarray(Image.open(image_path).convert("L"), dtype=np.float64)
    h, w = img.shape
    verts, index = [], {}
    for y in range(0, h, step):
        for x in range(0, w, step):
            index[(x, y)] = len(verts) + 1
            verts.append((x / w * 100 - 50, img[y, x] / 255.0 * height_scale,
                          y / h * 100 - 50))
    faces = []
    for y in range(0, h - step, step):
        for x in range(0, w - step, step):
            a, b = index[(x, y)], index[(x + step, y)]
            c, d = index[(x, y + step)], index[(x + step, y + step)]
            faces += [(a, c, b), (b, c, d)]
    with open(out_path, "w") as f:
        f.write("# TwinEarth.ai heightfield mesh\n")
        for v in verts:
            f.write(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")
    return {"vertices": len(verts), "faces": len(faces)}


def downsample_ply(in_path: str | Path, out_path: str | Path,
                   keep_fraction: float = 0.25) -> int:
    """LOD generation: voxel-ish stride sampling of an ASCII PLY."""
    lines = Path(in_path).read_text().splitlines()
    head_end = lines.index("end_header")
    body = [l for l in lines[head_end + 1:] if l.strip()]
    stride = max(1, round(1.0 / keep_fraction))
    kept = body[::stride]
    header = [l if not l.startswith("element vertex")
              else f"element vertex {len(kept)}" for l in lines[:head_end + 1]]
    Path(out_path).write_text("\n".join(header + kept) + "\n")
    return len(kept)
