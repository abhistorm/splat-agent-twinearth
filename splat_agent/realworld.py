"""Real-world 2D/3D twin products from open geospatial data.

Given any latitude/longitude this builds, from real data only:
  * 2D orthomosaic   — Esri World Imagery satellite tiles, stitched
  * 2D DEM           — AWS Terrain Tiles (Terrarium) decoded to metres,
                       hillshade rendered
  * 3D model (PLY)   — terrain surface coloured by the satellite image,
                       plus OpenStreetMap building footprints extruded to
                       their tagged height (levels x 3 m when untagged)

Sources & licences (attribution kept in every summary):
  Satellite: Esri, Maxar, Earthstar Geographics (World Imagery)
  Terrain:   AWS Terrain Tiles / Mapzen Terrarium (SRTM/GMTED based)
  Buildings: © OpenStreetMap contributors, ODbL 1.0
"""
from __future__ import annotations

import io
import json
import math
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .orthomosaic import hillshade

USER_AGENT = "SplatAgent/0.3 (TwinEarth assignment; contact via GitHub abhistorm)"
SOURCES = {
    "satellite": "Esri World Imagery (Esri, Maxar, Earthstar Geographics)",
    "terrain": "AWS Terrain Tiles (Terrarium), SRTM/GMTED based",
    "buildings": "© OpenStreetMap contributors, ODbL 1.0",
}


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Fractional slippy-map tile coordinates."""
    n = 2 ** zoom
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_to_latlon(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def ground_resolution_m(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)


def _fetch(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_satellite(lat: float, lon: float, zoom: int = 17,
                    tiles: int = 3) -> tuple[Image.Image, dict]:
    """Stitch a tiles x tiles satellite orthomosaic centred on lat/lon."""
    cx, cy = latlon_to_tile(lat, lon, zoom)
    x0, y0 = int(cx) - tiles // 2, int(cy) - tiles // 2
    canvas = Image.new("RGB", (tiles * 256, tiles * 256))
    jobs = [(dx, dy) for dy in range(tiles) for dx in range(tiles)]
    def grab(job):
        dx, dy = job
        url = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
               f"World_Imagery/MapServer/tile/{zoom}/{y0 + dy}/{x0 + dx}")
        return dx, dy, Image.open(io.BytesIO(_fetch(url))).convert("RGB")
    with ThreadPoolExecutor(max_workers=9) as pool:
        for dx, dy, tile in pool.map(grab, jobs):
            canvas.paste(tile, (dx * 256, dy * 256))
    north, west = tile_to_latlon(x0, y0, zoom)
    south, east = tile_to_latlon(x0 + tiles, y0 + tiles, zoom)
    meta = {"zoom": zoom, "bbox": {"north": north, "south": south,
                                   "west": west, "east": east},
            "ground_resolution_m": round(ground_resolution_m(lat, zoom), 2),
            "size_px": list(canvas.size)}
    return canvas, meta


def decode_terrarium(rgb: np.ndarray) -> np.ndarray:
    """Terrarium PNG encoding -> elevation in metres."""
    return (rgb[:, :, 0].astype(np.float64) * 256.0
            + rgb[:, :, 1].astype(np.float64)
            + rgb[:, :, 2].astype(np.float64) / 256.0 - 32768.0)


def fetch_dem(bbox: dict, zoom: int = 15, size: int = 512) -> np.ndarray:
    """DEM (metres) covering bbox, resampled to size x size."""
    x_west, y_north = latlon_to_tile(bbox["north"], bbox["west"], zoom)
    x_east, y_south = latlon_to_tile(bbox["south"], bbox["east"], zoom)
    x0, x1 = int(math.floor(x_west)), int(math.floor(x_east))
    y0, y1 = int(math.floor(y_north)), int(math.floor(y_south))
    canvas = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    jobs = [(tx, ty) for ty in range(y0, y1 + 1) for tx in range(x0, x1 + 1)]
    def grab(job):
        tx, ty = job
        url = (f"https://s3.amazonaws.com/elevation-tiles-prod/"
               f"terrarium/{zoom}/{tx}/{ty}.png")
        return tx, ty, Image.open(io.BytesIO(_fetch(url))).convert("RGB")
    with ThreadPoolExecutor(max_workers=9) as pool:
        for tx, ty, tile in pool.map(grab, jobs):
            canvas.paste(tile, ((tx - x0) * 256, (ty - y0) * 256))
    dem_full = decode_terrarium(np.asarray(canvas))
    # Crop to the exact bbox in tile-pixel space, then resample.
    px = lambda fx: int(round((fx - x0) * 256))  # noqa: E731
    py = lambda fy: int(round((fy - y0) * 256))  # noqa: E731
    crop = dem_full[py(y_north):py(y_south), px(x_west):px(x_east)]
    if crop.size == 0:
        raise ValueError("DEM crop empty — bbox outside terrain coverage")
    # Resample via PIL float mode.
    lo, hi = np.percentile(crop, [0.5, 99.5])
    crop = np.clip(crop, lo, hi)
    img = Image.fromarray(crop.astype(np.float32), mode="F")
    return np.asarray(img.resize((size, size), Image.BILINEAR),
                      dtype=np.float64)


def _building_height(tags: dict) -> float:
    for key in ("height", "building:height"):
        if key in tags:
            try:
                return round(max(float(str(tags[key]).split()[0]), 2.5), 1)
            except ValueError:
                pass
    try:
        return round(max(float(tags.get("building:levels", 2)) * 3.0, 2.5), 1)
    except (TypeError, ValueError):
        return 6.0


def fetch_buildings_osm_api(bbox: dict, timeout: int = 20) -> list[dict]:
    """Building footprints from the OSM API map endpoint (ODbL).

    Much faster and more reliable than Overpass for a small bbox.
    """
    import xml.etree.ElementTree as ET

    url = ("https://api.openstreetmap.org/api/0.6/map?bbox="
           f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}")
    root = ET.fromstring(_fetch(url, timeout=timeout))
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat")))
             for n in root.iter("node")}
    buildings = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
        if "building" not in tags or tags["building"] == "no":
            continue
        footprint = [list(nodes[nd.get("ref")]) for nd in way.iter("nd")
                     if nd.get("ref") in nodes]
        if len(footprint) >= 3:
            buildings.append({"id": way.get("id"),
                              "height_m": _building_height(tags),
                              "footprint": footprint})
    return buildings


def fetch_buildings(bbox: dict, timeout: int = 60,
                    attempts: int = 3) -> list[dict]:
    """OSM building footprints inside bbox (OSM API, Overpass fallback)."""
    try:
        return fetch_buildings_osm_api(bbox, timeout=min(timeout, 20))
    except Exception:
        pass  # dense bbox / API limit -> Overpass below
    query = (
        "[out:json][timeout:25];"
        f"way[building]({bbox['south']},{bbox['west']},"
        f"{bbox['north']},{bbox['east']});out geom;")
    url = "https://overpass-api.de/api/interpreter"
    data = urllib.parse.urlencode({"data": query}).encode()
    payload = None
    for attempt in range(attempts):  # Overpass is shared; retry
        try:
            request = urllib.request.Request(
                url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read())
            break
        except Exception:
            if attempt == attempts - 1:
                raise
    assert payload is not None
    buildings = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry") or []
        if len(geometry) < 3:
            continue
        tags = element.get("tags", {})
        height = None
        for key in ("height", "building:height"):
            if key in tags:
                try:
                    height = float(str(tags[key]).split()[0])
                except ValueError:
                    pass
        if height is None:
            try:
                height = float(tags.get("building:levels", 2)) * 3.0
            except (TypeError, ValueError):
                height = 6.0
        buildings.append({
            "id": element.get("id"),
            "height_m": round(max(height, 2.5), 1),
            "footprint": [[p["lon"], p["lat"]] for p in geometry],
        })
    return buildings


def lonlat_to_local(lon: float, lat: float, bbox: dict,
                    width_m: float, depth_m: float) -> tuple[float, float]:
    """Map lon/lat into local metres (x east, z south) inside the bbox."""
    x = (lon - bbox["west"]) / (bbox["east"] - bbox["west"]) * width_m
    z = (bbox["north"] - lat) / (bbox["north"] - bbox["south"]) * depth_m
    return x - width_m / 2, z - depth_m / 2


def build_3d_ply(satellite: Image.Image, dem: np.ndarray,
                 buildings: list[dict], bbox: dict,
                 grid: int = 288, vertical_exaggeration: float = 1.0
                 ) -> tuple[str, dict]:
    """Terrain point cloud coloured by satellite + extruded OSM buildings.

    Coordinates are real metres relative to the scene centre
    (x east, y up/elevation above DEM minimum, z south).
    """
    lat_mid = (bbox["north"] + bbox["south"]) / 2
    width_m = (bbox["east"] - bbox["west"]) * 111_320 * math.cos(
        math.radians(lat_mid))
    depth_m = (bbox["north"] - bbox["south"]) * 111_320
    dem_small = np.asarray(
        Image.fromarray(dem.astype(np.float32), mode="F").resize(
            (grid, grid), Image.BILINEAR), dtype=np.float64)
    from PIL import ImageEnhance
    colours = np.asarray(ImageEnhance.Brightness(ImageEnhance.Color(
        satellite.resize((grid, grid), Image.BILINEAR)).enhance(1.45)
        ).enhance(1.10))
    elev_min = float(dem.min())
    points: list[tuple[float, float, float, int, int, int]] = []
    for row in range(grid):
        for col in range(grid):
            x = col / (grid - 1) * width_m - width_m / 2
            z = row / (grid - 1) * depth_m - depth_m / 2
            y = (dem_small[row, col] - elev_min) * vertical_exaggeration
            r, g, b = (int(v) for v in colours[row, col])
            points.append((x, y, z, r, g, b))
    # Buildings: roof outline + walls sampled as points, warm roof colour.
    def terrain_y(lon: float, lat: float) -> float:
        fx = (lon - bbox["west"]) / (bbox["east"] - bbox["west"])
        fy = (bbox["north"] - lat) / (bbox["north"] - bbox["south"])
        col = min(max(int(fx * (grid - 1)), 0), grid - 1)
        row = min(max(int(fy * (grid - 1)), 0), grid - 1)
        return float(dem_small[row, col] - elev_min) * vertical_exaggeration

    # Buildings as SOLID blocks: filled roofs + dense walls, so they read
    # as proper buildings in the viewer, not floating outlines.
    def inside(lon: float, lat: float, poly: list) -> bool:
        hit = False
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]; xj, yj = poly[j]
            if ((yi > lat) != (yj > lat)) and \
                    lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
                hit = not hit
            j = i
        return hit

    wall_palette = [(232, 220, 200), (214, 208, 196), (198, 205, 214),
                    (226, 205, 180), (205, 214, 205)]
    roof_palette = [(178, 84, 60), (120, 130, 145), (150, 96, 70),
                    (96, 110, 128), (166, 124, 92)]
    def display_height(height_m: float) -> float:
        """Real height, exactly as tagged in OpenStreetMap."""
        return height_m * vertical_exaggeration

    building_points = 0
    for idx, building in enumerate(buildings):
        if building_points > 280_000:
            break
        footprint = building["footprint"]
        height = display_height(building["height_m"])
        wall = wall_palette[idx % len(wall_palette)]
        roof = roof_palette[idx % len(roof_palette)]
        lons = [pt[0] for pt in footprint]
        lats = [pt[1] for pt in footprint]
        base = terrain_y(sum(lons) / len(lons), sum(lats) / len(lats))
        # Filled roof: sample the footprint interior on a ~2.2 m grid.
        roof_step = 1.7 if len(buildings) < 250 else 2.6
        step_lon = roof_step / (111_320 * math.cos(math.radians(lat_mid)))
        step_lat = roof_step / 111_320
        lon = min(lons)
        while lon <= max(lons):
            lat = min(lats)
            while lat <= max(lats):
                if inside(lon, lat, footprint):
                    x, z = lonlat_to_local(lon, lat, bbox, width_m, depth_m)
                    points.append((x, base + height, z, *roof))
                    building_points += 1
                lat += step_lat
            lon += step_lon
        # Dense walls: along every edge, every ~2 m across and up.
        for (lon1, lat1), (lon2, lat2) in zip(
                footprint, footprint[1:] + footprint[:1]):
            x1, z1 = lonlat_to_local(lon1, lat1, bbox, width_m, depth_m)
            x2, z2 = lonlat_to_local(lon2, lat2, bbox, width_m, depth_m)
            edge = math.hypot(x2 - x1, z2 - z1)
            steps = max(1, int(edge / 1.6))
            levels = max(2, int(height / 2.5))
            for si in range(steps + 1):
                x = x1 + (x2 - x1) * si / steps
                z = z1 + (z2 - z1) * si / steps
                for li in range(levels + 1):
                    # Window rows: darker glass bands every other level.
                    colour = (70, 90, 110) if li % 2 == 1 and li else wall
                    points.append((x, base + height * li / levels, z,
                                   *colour))
                    building_points += 1
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\n"
              "property uchar blue\nend_header\n")
    body = "\n".join(f"{x:.2f} {y:.2f} {z:.2f} {r} {g} {b}"
                     for x, y, z, r, g, b in points)
    stats = {"points": len(points), "building_points": building_points,
             "buildings": len(buildings),
             "width_m": round(width_m), "depth_m": round(depth_m),
             "elevation_min_m": round(elev_min, 1),
             "elevation_max_m": round(float(dem.max()), 1)}
    return header + body + "\n", stats


def render_3d_preview(satellite: Image.Image, dem: np.ndarray,
                      out_path: Path, title: str,
                      buildings: list[dict] | None = None,
                      bbox: dict | None = None) -> None:
    """3D preview image of the same point model the viewer opens:
    satellite-coloured terrain points + solid building blocks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import ImageEnhance

    grid = 175
    dem_small = np.asarray(
        Image.fromarray(dem.astype(np.float32), mode="F").resize(
            (grid, grid), Image.BILINEAR), dtype=np.float64)
    colours = np.asarray(ImageEnhance.Color(
        satellite.resize((grid, grid), Image.BILINEAR)).enhance(1.25),
        dtype=np.float64) / 255.0
    if bbox:
        lat_mid = (bbox["north"] + bbox["south"]) / 2
        width_m = (bbox["east"] - bbox["west"]) * 111_320 * math.cos(
            math.radians(lat_mid))
    else:
        width_m = 850.0
    zscale = grid / max(width_m, 1.0)  # real heights, grid units
    yy, xx = np.mgrid[0:grid, 0:grid]
    z = (dem_small - dem_small.min()) * zscale
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    terrain_pts = (xx.ravel(), yy.ravel(), z.ravel(),
                   colours.reshape(-1, 3))
    if buildings and bbox:
        wall_palette = [(0.91, 0.88, 0.80), (0.85, 0.83, 0.78),
                        (0.78, 0.82, 0.85), (0.89, 0.82, 0.72)]
        roof_palette = [(0.69, 0.36, 0.26), (0.48, 0.52, 0.58),
                        (0.60, 0.40, 0.30), (0.38, 0.44, 0.51)]
        bx, by, bz, bc = [], [], [], []
        for idx, building in enumerate(buildings[:600]):
            footprint = building["footprint"]
            if len(footprint) < 3:
                continue
            # Minimum visible height in the preview IMAGE only; the
            # downloadable model keeps exact real heights.
            height = max(building["height_m"] * zscale, grid * 0.05)
            pts = []
            for lon, lat in footprint:
                fx = (lon - bbox["west"]) / (bbox["east"] - bbox["west"])
                fy = (bbox["north"] - lat) / (bbox["north"] - bbox["south"])
                pts.append((fx * grid, fy * grid))
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            col = min(max(int(cx), 0), grid - 1)
            row = min(max(int(cy), 0), grid - 1)
            base = float(z[row, col])
            # Roof fill + walls as dense points.
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            step = max(grid / 220, 0.6)
            gx = min(xs)
            while gx <= max(xs):
                gy = min(ys)
                while gy <= max(ys):
                    # point-in-polygon
                    hit = False; j = len(pts) - 1
                    for i in range(len(pts)):
                        xi, yi = pts[i]; xj, yj = pts[j]
                        if ((yi > gy) != (yj > gy)) and \
                                gx < (xj - xi) * (gy - yi) / (yj - yi) + xi:
                            hit = not hit
                        j = i
                    if hit:
                        bx.append(gx); by.append(gy)
                        bz.append(base + height)
                        bc.append(roof_palette[idx % len(roof_palette)])
                    gy += step
                gx += step
            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / step))
                for si in range(steps + 1):
                    for level in (0.25, 0.55, 0.85):
                        bx.append(x1 + (x2 - x1) * si / steps)
                        by.append(y1 + (y2 - y1) * si / steps)
                        bz.append(base + height * level)
                        bc.append(wall_palette[idx % len(wall_palette)])
        if bx:
            all_x = np.concatenate([terrain_pts[0], np.array(bx)])
            all_y = np.concatenate([terrain_pts[1], np.array(by)])
            all_z = np.concatenate([terrain_pts[2], np.array(bz)])
            all_c = np.vstack([terrain_pts[3], np.array(bc)])
            # Painter order: far (north) first, near (south) last, so
            # buildings are never hidden behind the terrain sheet.
            order = np.argsort(-all_y + all_z * 0.01)
            ax.scatter(all_x[order], all_y[order], all_z[order],
                       c=all_c[order], s=8, depthshade=False,
                       linewidths=0)
        else:
            ax.scatter(*terrain_pts[:3], c=terrain_pts[3], s=7,
                       depthshade=False, linewidths=0)
    if not (buildings and bbox):
        ax.scatter(*terrain_pts[:3], c=terrain_pts[3], s=7,
                   depthshade=False, linewidths=0)
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()
    ax.set_xlim(0, grid); ax.set_ylim(grid, 0)
    ax.set_zlim(0, max(float(z.max()) + grid * 0.08, grid * 0.16))
    ax.set_box_aspect((1, 1, 0.42))
    ax.view_init(elev=40, azim=-55)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

def render_dem(dem: np.ndarray, out_path: Path, title: str,
               width_m: float) -> None:
    """2D DEM map: grey-green terrain colours (deep green lowland ->
    light green -> grey -> white peaks) with hillshade relief, contour
    lines, elevation colour-bar and north arrow."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from matplotlib.colors import LightSource

    cell = width_m / dem.shape[1]
    shade = LightSource(azdeg=315, altdeg=45).hillshade(
        dem, vert_exag=2.2, dx=cell, dy=cell)
    cmap = colors.LinearSegmentedColormap.from_list(
        "dem_grey_green",
        ["#14532d", "#166534", "#22c55e", "#86efac", "#d9f99d",
         "#e7e5e4", "#a8a29e", "#57534e", "#fafaf9"])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    img = ax.imshow(dem, cmap=cmap, origin="upper")
    ax.imshow(shade, cmap="gray", alpha=0.38, origin="upper")
    levels = np.linspace(float(dem.min()), float(dem.max()), 10)[1:-1]
    if len(levels) and float(dem.max()) - float(dem.min()) > 2:
        contours = ax.contour(dem, levels=levels, colors="#1c1917",
                              linewidths=0.45, alpha=0.5)
        ax.clabel(contours, fontsize=7, fmt="%.0f m")
    bar = fig.colorbar(img, ax=ax, shrink=0.88)
    bar.set_label("Elevation (m)")
    ax.set_title(f"{title} — DEM (Digital Elevation Model) "
                 f"{dem.min():.0f}–{dem.max():.0f} m", fontsize=12)
    ax.set_xlabel("west → east")
    ax.set_ylabel("north → south")
    ax.annotate("N", xy=(0.96, 0.95), xycoords="axes fraction",
                fontsize=14, fontweight="bold", ha="center",
                bbox=dict(boxstyle="circle,pad=0.3", fc="white",
                          alpha=0.85, ec="none"))
    ax.annotate("", xy=(0.96, 0.93), xytext=(0.96, 0.88),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", lw=1.8))
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

def build_realworld_twin(lat: float, lon: float, name: str,
                         out_dir: str | Path, zoom: int = 17,
                         buildings_timeout: int = 60,
                         buildings_attempts: int = 3) -> dict:
    """Full real-world 2D + 3D product set for one place. Returns summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    satellite, meta = fetch_satellite(lat, lon, zoom=zoom)
    satellite.save(out / "orthomosaic_real.png")
    satellite.save(out / "orthomosaic_real.jpg", quality=85)
    dem = fetch_dem(meta["bbox"])
    width_m = (meta["bbox"]["east"] - meta["bbox"]["west"]) * 111_320 * \
        math.cos(math.radians(lat))
    render_dem(dem, out / "dem_real.png", name, width_m)
    Image.open(out / "dem_real.png").convert("RGB").save(
        out / "dem_real.jpg", quality=85)
    np.save(out / "dem_real.npy", dem)
    try:
        buildings = fetch_buildings(meta["bbox"],
                                    timeout=buildings_timeout,
                                    attempts=buildings_attempts)
    except Exception:  # Overpass can be busy; terrain twin still valid
        buildings = []
    ply_text, stats = build_3d_ply(satellite, dem, buildings,
                                   meta["bbox"],
                                   vertical_exaggeration=1.0)
    (out / "scene_real.ply").write_text(ply_text)
    render_3d_preview(satellite, dem, out / "preview_3d_real.png",
                      f"{name} — 3D twin: terrain + buildings "
                      f"({lat:.4f}, {lon:.4f})", buildings, meta["bbox"])
    Image.open(out / "preview_3d_real.png").convert("RGB").save(
        out / "preview_3d_real.jpg", quality=85)
    summary = {
        "name": name, "lat": lat, "lon": lon, **meta, **stats,
        "files": ["orthomosaic_real.png", "dem_real.png",
                  "preview_3d_real.png", "scene_real.ply"],
        "sources": SOURCES,
    }
    (out / "realworld_summary.json").write_text(
        json.dumps(summary, indent=2))
    return summary


def build_3d_mesh(satellite: Image.Image, dem: np.ndarray,
                  buildings: list[dict], bbox: dict,
                  grid: int = 160) -> tuple[str, dict]:
    """Solid triangle MESH (like Google Earth): satellite-draped terrain
    surface + extruded building blocks with roofs and walls, real heights.
    Returns PLY with faces; the viewer renders it as a solid surface,
    not loose points."""
    from PIL import ImageEnhance

    lat_mid = (bbox["north"] + bbox["south"]) / 2
    width_m = (bbox["east"] - bbox["west"]) * 111_320 * math.cos(
        math.radians(lat_mid))
    depth_m = (bbox["north"] - bbox["south"]) * 111_320
    dem_small = np.asarray(
        Image.fromarray(dem.astype(np.float32), mode="F").resize(
            (grid, grid), Image.BILINEAR), dtype=np.float64)
    colours = np.asarray(ImageEnhance.Color(
        satellite.resize((grid, grid), Image.BILINEAR)).enhance(1.25))
    elev_min = float(dem.min())
    verts: list[tuple] = []
    faces: list[tuple[int, int, int]] = []

    def add_vert(x, y, z, colour):
        verts.append((x, y, z, *colour))
        return len(verts) - 1

    # Terrain surface.
    base_idx = {}
    for row in range(grid):
        for col in range(grid):
            x = col / (grid - 1) * width_m - width_m / 2
            z = row / (grid - 1) * depth_m - depth_m / 2
            y = float(dem_small[row, col] - elev_min)
            base_idx[(row, col)] = add_vert(
                x, y, z, tuple(int(v) for v in colours[row, col]))
    for row in range(grid - 1):
        for col in range(grid - 1):
            a = base_idx[(row, col)]; b = base_idx[(row, col + 1)]
            c = base_idx[(row + 1, col)]; d = base_idx[(row + 1, col + 1)]
            faces.append((a, c, b)); faces.append((b, c, d))

    def terrain_y(lon, lat):
        fx = (lon - bbox["west"]) / (bbox["east"] - bbox["west"])
        fy = (bbox["north"] - lat) / (bbox["north"] - bbox["south"])
        col = min(max(int(fx * (grid - 1)), 0), grid - 1)
        row = min(max(int(fy * (grid - 1)), 0), grid - 1)
        return float(dem_small[row, col] - elev_min)

    wall_palette = [(233, 224, 205), (216, 211, 200), (200, 208, 218),
                    (228, 208, 184), (207, 216, 207)]
    roof_palette = [(176, 92, 66), (122, 132, 148), (152, 102, 76),
                    (98, 112, 130), (168, 128, 96)]
    for idx, building in enumerate(buildings):
        footprint = building["footprint"]
        if len(footprint) < 3:
            continue
        height = building["height_m"]  # real height
        wall = wall_palette[idx % len(wall_palette)]
        roof = roof_palette[idx % len(roof_palette)]
        lons = [p[0] for p in footprint]; lats = [p[1] for p in footprint]
        base_y = terrain_y(sum(lons) / len(lons), sum(lats) / len(lats))
        bottom, top = [], []
        for lon, lat in footprint:
            x, z = lonlat_to_local(lon, lat, bbox, width_m, depth_m)
            bottom.append(add_vert(x, base_y, z, wall))
            top.append(add_vert(x, base_y + height, z, roof))
        # Roof fan + walls.
        for i in range(1, len(top) - 1):
            faces.append((top[0], top[i + 1], top[i]))
        for i in range(len(bottom)):
            j = (i + 1) % len(bottom)
            faces.append((bottom[i], bottom[j], top[j]))
            faces.append((bottom[i], top[j], top[i]))
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(verts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\n"
              "property uchar blue\n"
              f"element face {len(faces)}\n"
              "property list uchar int vertex_indices\nend_header\n")
    body = "\n".join(f"{x:.2f} {y:.2f} {z:.2f} {r} {g} {b}"
                     for x, y, z, r, g, b in verts)
    face_body = "\n".join(f"3 {a} {b} {c}" for a, b, c in faces)
    stats = {"points": len(verts), "faces": len(faces),
             "buildings": len(buildings),
             "width_m": round(width_m), "depth_m": round(depth_m),
             "elevation_min_m": round(elev_min, 1),
             "elevation_max_m": round(float(dem.max()), 1)}
    return header + body + "\n" + face_body + "\n", stats
