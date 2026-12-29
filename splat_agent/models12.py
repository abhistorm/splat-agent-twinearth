"""12 sample true 3D models for TwinEarth.ai.

Each model is real triangle geometry (vertices, normals, colours, faces),
exported as GLB (view anywhere) and PLY, with a rendered preview PNG.
Demonstration geometry, honestly labelled. A user photo or map place
produces a model of the real object or place through the other agents.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


class Mesh:
    def __init__(self):
        self.v, self.c, self.f, self.flat = [], [], [], []

    def add(self, verts, faces, colour, flat=False):
        base = len(self.v)
        self.v.extend(verts)
        self.c.extend([colour] * len(verts))
        self.f.extend([(a + base, b + base, c + base) for a, b, c in faces])
        self.flat.extend([flat] * len(faces))

    def box(self, cx, cy, cz, sx, sy, sz, colour, rot=0.0):
        x, y, z = sx / 2, sy / 2, sz / 2
        pts = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
               (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
        cs, sn = math.cos(rot), math.sin(rot)
        pts = [(cx + px * cs - py * sn, cy + px * sn + py * cs, cz + pz)
               for px, py, pz in pts]
        faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5),
                 (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3),
                 (3, 7, 4), (3, 4, 0)]
        self.add(pts, faces, colour, flat=True)

    def cylinder(self, cx, cy, cz, r, h, colour, seg=14, r2=None, rot=0.0):
        r2 = r if r2 is None else r2
        pts, faces = [], []
        for i in range(seg):
            a = rot + 2 * math.pi * i / seg
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), cz))
            pts.append((cx + r2 * math.cos(a), cy + r2 * math.sin(a), cz + h))
        for i in range(seg):
            a, b = 2 * i, 2 * ((i + 1) % seg)
            faces += [(a, b, b + 1), (a, b + 1, a + 1)]
        top = len(pts); pts.append((cx, cy, cz + h))
        bot = len(pts); pts.append((cx, cy, cz))
        for i in range(seg):
            a, b = 2 * i, 2 * ((i + 1) % seg)
            faces += [(a + 1, b + 1, top), (b, a, bot)]
        self.add(pts, faces, colour)

    def sphere(self, cx, cy, cz, rx, ry, rz, colour, seg=16, rings=10):
        pts, faces = [], []
        for j in range(rings + 1):
            phi = math.pi * j / rings
            for i in range(seg):
                th = 2 * math.pi * i / seg
                pts.append((cx + rx * math.sin(phi) * math.cos(th),
                            cy + ry * math.sin(phi) * math.sin(th),
                            cz + rz * math.cos(phi)))
        for j in range(rings):
            for i in range(seg):
                a = j * seg + i; b = j * seg + (i + 1) % seg
                faces += [(a, b, b + seg), (a, b + seg, a + seg)]
        self.add(pts, faces, colour)

    def cone(self, cx, cy, cz, r, h, colour, seg=14, rot=0.0):
        self.cylinder(cx, cy, cz, r, h, colour, seg=seg, r2=0.001, rot=rot)

    def ground(self, size, colour, z=0.0):
        s = size / 2
        self.add([(-s, -s, z), (s, -s, z), (s, s, z), (-s, s, z)],
                 [(0, 1, 2), (0, 2, 3)], colour, flat=True)

    def terrain(self, size, amp, colour, n=26, seed=3, snow=None):
        rng = np.random.default_rng(seed)
        xs = np.linspace(-size / 2, size / 2, n)
        h = np.zeros((n, n))
        for _ in range(7):
            cx, cy = rng.uniform(-.6, .6, 2) * size
            w = rng.uniform(size * .18, size * .45)
            a = rng.uniform(.4, 1.0) * amp
            X, Y = np.meshgrid(xs, xs)
            h += a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * w * w / 4))
        pts, cols, faces = [], [], []
        base = np.array(colour, float)
        for j in range(n):
            for i in range(n):
                pts.append((xs[i], xs[j], float(h[j, i])))
                t = h[j, i] / (h.max() + 1e-9)
                c = base * (0.55 + 0.7 * t)
                if snow and t > 0.78:
                    c = np.array(snow, float)
                cols.append(tuple(np.clip(c, 0, 1)))
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                faces += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
        off = len(self.v)
        self.v.extend(pts); self.c.extend(cols)
        self.f.extend([(a + off, b + off, c + off) for a, b, c in faces])
        self.flat.extend([False] * len(faces))

    def arrays(self):
        v = np.array(self.v, np.float32)
        c = np.array(self.c, np.float32)
        f = np.array(self.f, np.uint32)
        n = np.zeros_like(v)
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for k in range(3):
            np.add.at(n, f[:, k], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = (n / np.maximum(ln, 1e-9)).astype(np.float32)
        flat = np.array(getattr(self, "flat", []), bool)
        if len(flat) != len(f) or not flat.any():
            return v, n, c, f
        # Crisp walls, smooth spheres: expand only flat faces (boxes,
        # quads) to per-face normals, keep the rest shared and smooth.
        keep = ~flat
        v_list, n_list, c_list = [v], [n], [c]
        f_list = [f[keep]]
        base = len(v)
        ff = f[flat]
        fv = v[ff].reshape(-1, 3)
        fc = c[ff].reshape(-1, 3)
        ftri = fv.reshape(-1, 3, 3)
        ffn = np.cross(ftri[:, 1] - ftri[:, 0], ftri[:, 2] - ftri[:, 0])
        fln = np.linalg.norm(ffn, axis=1, keepdims=True)
        ffn = (ffn / np.maximum(fln, 1e-9)).astype(np.float32)
        v_list.append(fv)
        n_list.append(np.repeat(ffn, 3, axis=0))
        c_list.append(fc)
        f_list.append(base + np.arange(len(fv), dtype=np.uint32)
                      .reshape(-1, 3))
        return (np.concatenate(v_list), np.concatenate(n_list),
                np.concatenate(c_list), np.concatenate(f_list))


def plant(mesh, leaf, stem, pot, scale=1.0, glow=None):
    mesh.ground(7, (0.16, 0.2, 0.16))
    mesh.cylinder(0, 0, 0, 1.1 * scale, 1.2 * scale, pot, r2=0.85 * scale)
    mesh.cylinder(0, 0, 1.1 * scale, 0.14 * scale, 2.2 * scale, stem)
    rng = np.random.default_rng(5)
    for i in range(26):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(.4, 1.7) * scale
        z = (2.6 + rng.uniform(0, 1.8)) * scale
        col = glow if (glow and i % 5 == 0) else leaf
        mesh.sphere(r * math.cos(a), r * math.sin(a), z,
                    .75 * scale, .28 * scale, .16 * scale, col, seg=10, rings=6)


def building(mesh, wall, roof, lit, floors=7, night=False):
    mesh.ground(16, (0.13, 0.15, 0.18) if night else (0.35, 0.42, 0.35))
    mesh.box(0, 0, floors * .75, 6, 5, floors * 1.5, wall)
    mesh.box(0, 0, floors * 1.5 + .25, 6.5, 5.5, .5, roof)
    for fl in range(floors):
        for i in range(4):
            on = night and (fl * 4 + i) % 3 != 0
            mesh.box(-2.2 + i * 1.45, -2.53, .9 + fl * 1.5, .85, .08, .95,
                     lit if on else (0.1, 0.16, 0.22))
    mesh.box(0, -2.56, .8, 1.2, .1, 1.6, (0.25, 0.15, 0.1))


def build_models():
    models = []

    m = Mesh(); plant(m, (0.15, 0.62, 0.25), (0.2, 0.45, 0.2), (0.62, 0.32, 0.2))
    models.append(("plant-daylight", "Plant Daylight", m, "RGB route, full texture"))

    m = Mesh(); plant(m, (0.35, 0.5, 0.18), (0.3, 0.35, 0.15), (0.5, 0.28, 0.16),
                      glow=(1.0, 0.75, 0.35))
    models.append(("plant-lowlight-halogen", "Plant Low-Light Halogen", m,
                   "RGB + NIR fusion route"))

    m = Mesh(); plant(m, (0.1, 0.35, 0.3), (0.12, 0.3, 0.25), (0.2, 0.22, 0.3),
                      glow=(0.55, 0.85, 1.0))
    models.append(("plant-dark-led", "Plant Dark LED", m, "NIR-first route"))

    m = Mesh(); m.ground(14, (0.3, 0.48, 0.28))
    m.cylinder(0, 0, 0, .55, 4.2, (0.42, 0.28, 0.16), r2=.35)
    for cx, cy, cz, r in [(0, 0, 6.4, 2.6), (-1.7, .6, 5.4, 1.8),
                          (1.7, -.5, 5.6, 1.9), (.4, 1.4, 7.4, 1.7)]:
        m.sphere(cx, cy, cz, r, r, r * .85, (0.13, 0.5, 0.2))
    models.append(("tree", "Tree", m, "Canopy volume and height"))

    m = Mesh(); building(m, (0.82, 0.78, 0.7), (0.45, 0.3, 0.25), (0.6, 0.8, 0.95))
    models.append(("building-day", "Building Day", m, "Height and footprint"))

    m = Mesh(); building(m, (0.25, 0.28, 0.38), (0.15, 0.16, 0.22),
                         (1.0, 0.8, 0.4), floors=9, night=True)
    models.append(("building-night-led", "Building Night LED", m,
                   "Low-light route decision"))

    m = Mesh(); m.ground(15, (0.36, 0.52, 0.3))
    m.box(0, 0, 1.6, 6.5, 5.5, 3.2, (0.92, 0.85, 0.72))
    m.cone(0, 0, 3.2, 4.9, 2.4, (0.62, 0.25, 0.18), seg=4, rot=math.pi/4)
    m.box(-1.6, -2.8, 1.7, 1.1, .1, 1.1, (0.55, 0.78, 0.92))
    m.box(1.6, -2.8, 1.7, 1.1, .1, 1.1, (0.55, 0.78, 0.92))
    m.box(0, -2.8, 1.0, 1.1, .12, 2.0, (0.35, 0.2, 0.12))
    m.cylinder(4.6, 1.5, 0, .3, 2.6, (0.42, 0.28, 0.16), r2=.2)
    m.sphere(4.6, 1.5, 3.6, 1.5, 1.5, 1.3, (0.15, 0.52, 0.22))
    models.append(("house", "House", m, "Roof, walls, plot"))

    m = Mesh(); m.ground(18, (0.42, 0.34, 0.2))
    rng = np.random.default_rng(9)
    for row in range(7):
        for i in range(11):
            x, y = -7.5 + i * 1.5, -6 + row * 2
            m.cone(x, y, 0, .55, rng.uniform(1.1, 1.9),
                   (0.2, 0.62 + rng.uniform(0, .2), 0.22), seg=8)
    models.append(("field-crop", "Field Crop", m, "NDVI and crop rows"))

    m = Mesh(); m.terrain(30, 7.5, (0.3, 0.5, 0.32), seed=4, snow=(0.95, 0.97, 1.0))
    models.append(("terrain", "Terrain", m, "DEM, slope, flood path"))

    m = Mesh(); m.ground(9, (0.55, 0.42, 0.3))
    m.cylinder(0, 0, .15, 3.0, .35, (0.92, 0.92, 0.95), r2=2.5)
    fruits = [((-.9, -.4, 1.05), (0.85, 0.15, 0.12)), ((.8, -.7, 1.0), (0.98, 0.55, 0.1)),
              ((0, .8, 1.05), (0.75, 0.85, 0.2)), ((.1, -.1, 1.85), (0.6, 0.15, 0.55)),
              ((-1.3, .7, .95), (0.98, 0.8, 0.15)), ((1.4, .6, .95), (0.85, 0.2, 0.3))]
    for (x, y, z), col in fruits:
        m.sphere(x, y, z, .78, .78, .72, col)
        m.cylinder(x, y, z + .65, .06, .35, (0.3, 0.2, 0.1), seg=6)
    models.append(("fruit-plate", "Fruit Plate", m, "One photo depth test object"))

    m = Mesh(); m.ground(8, (0.6, 0.5, 0.42))
    wood = (0.55, 0.36, 0.2)
    m.box(0, 0, 2.0, 2.6, 2.4, .28, wood)
    for x in (-1.1, 1.1):
        for y in (-1.0, 1.0):
            m.cylinder(x, y, 0, .13, 2.0, wood, seg=8)
    m.box(0, 1.12, 3.6, 2.6, .24, 3.0, wood)
    m.box(0, 1.12, 4.5, 2.2, .3, .5, (0.7, 0.48, 0.28))
    models.append(("chair-indoor", "Chair Indoor", m, "Indoor object model"))

    m = Mesh(); m.ground(22, (0.12, 0.13, 0.16))
    m.box(0, 0, .03, 22, 5.5, .06, (0.2, 0.2, 0.23))
    for i in range(7):
        m.box(-9 + i * 3, 0, .09, 1.6, .28, .04, (0.95, 0.85, 0.4))
    for x in (-7, 0, 7):
        m.cylinder(x, -3.6, 0, .12, 4.6, (0.35, 0.38, 0.42), seg=8)
        m.sphere(x, -3.6, 4.85, .42, .42, .42, (1.0, 0.78, 0.38), seg=12, rings=8)
    building_side = Mesh()
    for i, (x, hgt) in enumerate([(-7.5, 6), (-2.5, 8.5), (2.5, 5.5), (7.5, 7.5)]):
        m.box(x, 6.5, hgt / 2, 4.2, 4, hgt, (0.22, 0.26, 0.36))
        for fl in range(int(hgt / 1.4)):
            m.box(x - 1 + (fl % 3), 4.45, .9 + fl * 1.4, .7, .08, .8,
                  (1.0, 0.8, 0.42) if (fl + i) % 2 else (0.12, 0.18, 0.26))
    models.append(("street-night-halogen", "Street Night Halogen", m,
                   "Street lights and buildings"))
    return models


def write_glb(mesh: Mesh, path: Path):
    v, n, c, f = mesh.arrays()
    # Compact encoding so a detailed model stays phone friendly:
    # positions float32, normals int8 normalized, colours uint8.
    n8 = np.clip(np.round(n * 127), -127, 127).astype(np.int8)
    rgba = np.concatenate(
        [(np.clip(c, 0, 1) * 255).astype(np.uint8),
         np.full((len(c), 1), 255, np.uint8)], axis=1)
    blobs = [v.tobytes(), n8.tobytes(), rgba.tobytes(), f.tobytes()]
    views, offset = [], 0
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b)})
        offset += len(b)
        offset += (-offset) % 4
    gltf = {
        "asset": {"version": "2.0", "generator": "TwinEarth.ai"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1,
                                                   "COLOR_0": 2},
                                    "indices": 3, "mode": 4}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(v),
             "type": "VEC3", "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 1, "componentType": 5120, "count": len(n),
             "type": "VEC3", "normalized": True},
            {"bufferView": 2, "componentType": 5121, "count": len(rgba),
             "type": "VEC4", "normalized": True},
            {"bufferView": 3, "componentType": 5125, "count": f.size,
             "type": "SCALAR"}],
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * ((-len(js)) % 4)
    bin_data = b""
    for b in blobs:
        bin_data += b + b"\x00" * ((-len(b)) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total)
                     + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(bin_data), 0x004E4942) + bin_data)
    return len(v), len(f)


def write_ply(mesh: Mesh, path: Path):
    v, n, c, f = mesh.arrays()
    rgb = (np.clip(c, 0, 1) * 255).astype(np.uint8)
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment TwinEarth.ai advanced 3D model\n"
              f"element vertex {len(v)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\n"
              "property uchar blue\n"
              f"element face {len(f)}\n"
              "property list uchar int vertex_indices\n"
              "end_header\n").encode()
    verts = np.empty(len(v), dtype=[("x", "<f4"), ("y", "<f4"),
                                    ("z", "<f4"), ("r", "u1"),
                                    ("g", "u1"), ("b", "u1")])
    verts["x"], verts["y"], verts["z"] = v[:, 0], v[:, 1], v[:, 2]
    verts["r"], verts["g"], verts["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    faces = np.empty(len(f), dtype=[("n", "u1"), ("a", "<i4"),
                                    ("b", "<i4"), ("c", "<i4")])
    faces["n"] = 3
    faces["a"], faces["b"], faces["c"] = f[:, 0], f[:, 1], f[:, 2]
    path.write_bytes(header + verts.tobytes() + faces.tobytes())


def render_preview(mesh: Mesh, path: Path, size=640):
    v, n, c, f = mesh.arrays()
    centre = (v.max(0) + v.min(0)) / 2
    scale = (v.max(0) - v.min(0)).max() or 1
    p = (v - centre) / scale
    az, el = math.radians(-38), math.radians(26)
    Rz = np.array([[math.cos(az), -math.sin(az), 0],
                   [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)],
                   [0, math.sin(el), math.cos(el)]])
    q = p @ Rz.T @ Rx.T
    img = Image.new("RGB", (size, size), (10, 18, 26))
    draw = ImageDraw.Draw(img)
    tris = []
    light = np.array([-.4, -.5, .75]); light /= np.linalg.norm(light)
    nn = n @ Rz.T @ Rx.T
    for i, tri in enumerate(f):
        depth = q[tri, 1].mean()
        shade = .45 + .55 * abs(float(nn[tri].mean(0) @ light))
        col = tuple(int(x * 255 * shade) for x in np.clip(c[tri].mean(0), 0, 1))
        pts = [(size / 2 + q[j, 0] * size * .92,
                size / 2 - q[j, 2] * size * .92) for j in tri]
        tris.append((depth, pts, col))
    for _, pts, col in sorted(tris, key=lambda t: -t[0]):
        draw.polygon(pts, fill=col)
    img.save(path, quality=90)


def build_all(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for slug, name, mesh, note in build_models():
        verts, faces = write_glb(mesh, outdir / f"{slug}.glb")
        write_ply(mesh, outdir / f"{slug}.ply")
        render_preview(mesh, outdir / f"{slug}.jpg")
        manifest.append({
            "slug": slug, "name": name, "note": note,
            "vertices": verts, "faces": faces,
            "glb": f"/results/models12/{slug}.glb",
            "ply": f"/results/models12/{slug}.ply",
            "preview": f"/results/models12/{slug}.jpg"})
    (outdir / "manifest.json").write_text(json.dumps(
        {"count": len(manifest), "models": manifest,
         "honesty": "Generated demonstration geometry. Photo or map place "
                    "models the real object or place."}, indent=1))
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    items = build_all(root / "results" / "models12")
    for it in items:
        print(it["slug"], it["vertices"], "vertices", it["faces"], "faces")
