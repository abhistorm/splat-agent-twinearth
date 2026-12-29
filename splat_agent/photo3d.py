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


def _blur(a, r):
    img=Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=r)),dtype=np.float64)/255.0

def _guided(depth, guide, r=6, eps=0.01):
    # Edge-aware guided filter: depth follows image edges, no halo bleed.
    md=_blur(depth,r); mg=_blur(guide,r)
    cov=_blur(depth*guide,r)-md*mg; var=_blur(guide*guide,r)-mg*mg
    a=cov/(var+eps); b=md-a*mg
    return np.clip(_blur(a,r)*guide+_blur(b,r),0,1)

def estimate_depth(img: Image.Image, grid: int = 260, shape=None) -> np.ndarray:
    """Advanced single-image pseudo-depth in [0,1] (1=near).

    Multi-cue fusion: centre saliency, saturation, local sharpness/texture,
    vertical scene prior, colour-segment foreground (k-means), then
    edge-aware guided filtering at two scales. Honest preview depth,
    not measured geometry.
    """
    gw,gh=shape if shape else (grid,grid)
    small=img.convert("RGB").resize((gw,gh),Image.LANCZOS)
    grid_w,grid_h=gw,gh
    arr=np.asarray(small,dtype=np.float64)/255.0
    lum=arr.mean(axis=2); sat=arr.max(axis=2)-arr.min(axis=2)
    yy,xx=np.mgrid[0:grid_h,0:grid_w]
    centre=np.exp(-(((xx-grid_w/2)/(grid_w*0.40))**2+((yy-grid_h*0.55)/(grid_h*0.42))**2))
    # local texture/sharpness: blurred |gradient|
    gx=np.zeros_like(lum); gy=np.zeros_like(lum)
    gx[:,1:]=np.abs(np.diff(lum,axis=1)); gy[1:,:]=np.abs(np.diff(lum,axis=0))
    tex=_blur(gx+gy,3); tex/=max(tex.max(),1e-9)
    # k-means colour segmentation (6 clusters), foreground = central clusters
    px=arr.reshape(-1,3); rng=np.random.default_rng(7)
    cents=px[rng.choice(len(px),6,replace=False)]
    for _ in range(12):
        d=((px[:,None,:]-cents[None])**2).sum(axis=2); lab=d.argmin(axis=1)
        for k in range(6):
            if (lab==k).any(): cents[k]=px[lab==k].mean(axis=0)
    lab=lab.reshape(grid_h,grid_w); fg=np.zeros_like(lum)
    cw=centre>0.45
    for k in range(6):
        m=lab==k
        if m.sum()>50: fg[m]=cw[m].mean()  # how central this colour segment is
    vertical=yy/max(grid_h,1)  # lower in frame usually nearer (ground plane prior)
    depth=(0.30*centre+0.22*fg+0.16*sat+0.14*tex+0.10*vertical+0.08*(1-lum))
    depth=_guided(depth,lum,r=8,eps=0.008)
    depth=_guided(depth,lum,r=3,eps=0.004)
    depth=(depth-depth.min())/max(depth.max()-depth.min(),1e-9)
    return depth


def photo_to_3d(data: bytes, name: str = "photo",
                grid: int = 360, depth_scale: float = 22.0) -> dict:
    """Return PLY text + preview JPEG bytes + stats for one photo."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    aspect = img.height / img.width
    rows = max(40, min(460, int(grid * min(aspect, 1.6))))
    cols = grid
    colour = np.asarray(img.resize((cols, rows), Image.LANCZOS))
    depth_full = estimate_depth(img, shape=(cols, rows))
    depth = np.asarray(Image.fromarray(
        (depth_full * 255).astype(np.uint8)).resize(
        (cols, rows), Image.BILINEAR), dtype=np.float64) / 255.0
    # Perspective back-projection: near pixels spread wider, like a camera.
    # Skip flying pixels at depth discontinuities for clean splat edges.
    grad = np.zeros_like(depth)
    grad[:, 1:] += np.abs(np.diff(depth, axis=1))
    grad[1:, :] += np.abs(np.diff(depth, axis=0))
    points = []
    for r in range(rows):
        for c in range(cols):
            if grad[r, c] > 0.10:
                continue
            d = float(depth[r, c])
            spread = 0.88 + 0.24 * d
            x = (c / (cols - 1) - 0.5) * 100 * spread
            y = (0.5 - r / (rows - 1)) * 100 * rows / cols * spread
            z = d * depth_scale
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
            "depth": depth, "model_type": "single-photo advanced depth splat preview (multi-cue depth, edge-aware; true "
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


def multiview_to_3d(views, max_points: int = 170000) -> dict:
    """Fuse many overlapping views into ONE viewer-ready PLY model.

    Each view gets the same multi-cue depth relief as the single-photo
    model, then the reliefs are placed on a camera arc (view order =
    capture order, spread across ~110 degrees) and merged into a single
    point cloud. This is the model the Live 3D Studio Viewer loads, so
    the model that is built is the model that is seen.

    Honest label: arc-fusion preview from estimated depth. It is NOT a
    COLMAP reconstruction — true poses/dense MVS/3DGS run in the Colab
    pipeline on the same capture set.
    """
    import math

    imgs = []
    for name, data in views:
        try:
            imgs.append((name, Image.open(io.BytesIO(data)).convert("RGB")))
        except Exception:
            continue
    if len(imgs) < 2:
        raise ValueError("need at least 2 readable views")
    n = len(imgs)
    per_view = max(2500, max_points // n)
    points = []
    arc = math.radians(110) if n > 2 else math.radians(40)
    radius = 55.0
    for i, (name, img) in enumerate(imgs):
        aspect = img.height / img.width
        cols = max(50, min(170, int((per_view / max(aspect, 0.2)) ** 0.5)))
        rows = max(35, min(220, int(cols * aspect)))
        colour = np.asarray(img.resize((cols, rows), Image.LANCZOS))
        depth = estimate_depth(img, shape=(cols, rows))
        grad = np.zeros_like(depth)
        grad[:, 1:] += np.abs(np.diff(depth, axis=1))
        grad[1:, :] += np.abs(np.diff(depth, axis=0))
        ang = -arc / 2 + arc * (i / (n - 1))
        ca, sa = math.cos(ang), math.sin(ang)
        for r in range(rows):
            for c in range(cols):
                if grad[r, c] > 0.10:
                    continue
                d = float(depth[r, c])
                # Local relief plane facing the arc centre.
                lx = (c / (cols - 1) - 0.5) * 72
                ly = (0.5 - r / (rows - 1)) * 72 * rows / cols
                lz = d * 16.0
                # Place on arc: rotate around Y, push out to radius.
                wx = lx * ca + (radius - lz) * sa
                wz = -lx * sa + (radius - lz) * ca - radius
                red, green, blue = (int(v) for v in colour[r, c])
                points.append(f"{wx:.2f} {ly:.2f} {wz:.2f} {red} {green} {blue}")
    ply = ("ply\nformat ascii 1.0\n"
           f"comment TwinEarth.ai multi-view arc-fusion preview, {n} views, "
           "estimated depth, not COLMAP reconstruction\n"
           f"element vertex {len(points)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\n"
           "property uchar blue\nend_header\n" + "\n".join(points) + "\n")
    mid = imgs[n // 2][1]
    preview = _render_preview(
        np.asarray(mid.resize((160, max(60, int(160 * mid.height / mid.width))),
                              Image.LANCZOS)),
        estimate_depth(mid, shape=(160, max(60, int(160 * mid.height / mid.width)))))
    return {"ply": ply, "points": len(points), "views": n,
            "preview_jpeg": preview,
            "model_type": f"multi-view arc-fusion preview from {n} views "
                          "(estimated depth per view, fused on capture arc; "
                          "true COLMAP poses + 3DGS run in Colab)"}
