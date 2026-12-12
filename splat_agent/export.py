"""Export helpers: PLY point clouds the browser viewer can render."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def image_to_ply(image_path: str | Path, out_path: str | Path,
                 height_scale: float = 6.0) -> int:
    """Turn an aerial render into a coloured 3D point cloud (demo asset).

    Brightness becomes elevation, so buildings/roads/river get relief.
    Real jobs export the trained Gaussian PLY instead; the viewer reads
    the same format either way.  Returns the vertex count.
    """
    img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float64)
    h, w, _ = img.shape
    ys, xs = np.mgrid[0:h, 0:w]
    elevation = img.mean(axis=2) / 255.0 * height_scale
    verts = np.stack([xs.ravel() / w * 100 - 50,
                      elevation.ravel(),
                      ys.ravel() / h * 100 - 50], axis=1)
    colours = img.reshape(-1, 3).astype(np.uint8)
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(verts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    lines = [f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}"
             for (x, y, z), (r, g, b) in zip(verts, colours)]
    Path(out_path).write_text(header + "\n".join(lines))
    return len(verts)
