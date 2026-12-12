"""Photo-to-3D Agent: build a 3D relief model from an uploaded photo.

A single front photo cannot give a true 360-degree reconstruction — that
needs multi-view capture + COLMAP + 3DGS on a GPU (the pipeline plan the
Upload Agent produces). What this agent does honestly, on CPU, is a
2.5D relief model: it estimates a depth map from the photo (centre
foreground weighting, luminance and local detail, heavily smoothed) and
lifts the coloured pixels into a 3D point cloud you can orbit, download
as PLY, and use as the preview / initialisation for the full pipeline.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def estimate_depth(img: Image.Image, grid: int = 220) -> np.ndarray:
    """Smooth pseudo-depth in [0, 1]; foreground (centre) is raised."""
    small = img.convert("RGB").resize((grid, grid), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float64) / 255.0
    luminance = arr.mean(axis=2)
    saturation = arr.max(axis=2) - arr.min(axis=2)
    yy, xx = np.mgrid[0:grid, 0:grid]
    centre = np.exp(-(((xx - grid / 2) / (grid * 0.42)) ** 2
                      + ((yy - grid / 2) / (grid * 0.42)) ** 2))
    # Foreground prior: centre + saturated/detailed subject pops out,
    # bright sky/background recedes.
    depth = 0.55 * centre + 0.25 * saturation + 0.20 * (1 - luminance)
    depth_img = Image.fromarray((depth * 255).astype(np.uint8))
    depth = np.asarray(depth_img.filter(
        ImageFilter.GaussianBlur(radius=grid / 40)), dtype=np.float64) / 255
    depth = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-9)
    return depth


def photo_to_3d(data: bytes, name: str = "photo",
                grid: int = 220, depth_scale: float = 28.0) -> dict:
    """Return PLY text + preview JPEG bytes + stats for one photo."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    aspect = img.height / img.width
    rows = max(40, int(grid * min(aspect, 1.6)))
    cols = grid
    colour = np.asarray(img.resize((cols, rows), Image.BILINEAR))
    depth_full = estimate_depth(img, grid=max(cols, rows))
    depth = np.asarray(Image.fromarray(
        (depth_full * 255).astype(np.uint8)).resize(
        (cols, rows), Image.BILINEAR), dtype=np.float64) / 255.0
    points = []
    for r in range(rows):
        for c in range(cols):
            x = (c / (cols - 1) - 0.5) * 100
            y = (0.5 - r / (rows - 1)) * 100 * rows / cols
            z = float(depth[r, c]) * depth_scale
            red, green, blue = (int(v) for v in colour[r, c])
            points.append(f"{x:.2f} {y:.2f} {z:.2f} {red} {green} {blue}")
    ply = ("ply\nformat ascii 1.0\n"
           f"element vertex {len(points)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\n"
           "property uchar blue\nend_header\n" + "\n".join(points) + "\n")
    preview = _render_preview(colour, depth)
    return {"name": name, "ply": ply, "preview_jpeg": preview,
            "points": len(points), "width": img.width,
            "height": img.height,
            "model_type": "single-photo 2.5D relief (CPU preview; true "
                          "360 reconstruction uses the multi-view GPU "
                          "pipeline plan)"}


def _render_preview(colour: np.ndarray, depth: np.ndarray) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, cols = depth.shape
    step = max(1, cols // 140)
    d = depth[::step, ::step]
    c = colour[::step, ::step].astype(np.float64) / 255.0
    yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, yy, d * 28, facecolors=c, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    ax.set_title("3D model from your photo (relief preview)")
    ax.set_axis_off()
    ax.view_init(elev=32, azim=-58)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=120)
    plt.close(fig)
    return buf.getvalue()
