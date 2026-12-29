"""Advanced live 3D builder: one tap, no dimensions asked.

The user only says what to build (building, house, field crop, tree,
plant, terrain, street, chair). TwinEarth.ai itself chooses realistic
real-world proportions and generates a detailed model live on the
website: facades with framed windows and balconies, tiled roofs,
crop rows with individual plants, branched trees with leaf clusters,
roads with cars and lamps, terrain with forest and lake.

Nothing is a stored sample: geometry is generated at request time with
a fresh seed, so every build varies like a real place would. If the
user voluntarily states a size in chat it is respected, but the system
never asks for width, depth, height or floors.
"""
from __future__ import annotations

import base64
import math
import random
import tempfile
from pathlib import Path

import numpy as np

from .models12 import Mesh, write_glb, write_ply

TYPES = ("building", "house", "tree", "plant", "terrain", "field",
         "street", "chair", "box", "cylinder", "sphere", "cone")

# Realistic proportions the system chooses itself (width, depth, height m).
DEFAULTS = {
    "building": (24.0, 18.0, 37.2),
    "house": (11.0, 9.0, 7.2),
    "tree": (10.0, 10.0, 11.0),
    "plant": (1.4, 1.4, 1.7),
    "terrain": (130.0, 130.0, 20.0),
    "field": (60.0, 40.0, 1.7),
    "street": (76.0, 34.0, 22.0),
    "chair": (0.68, 0.68, 1.02),
    "box": (2.0, 2.0, 2.0),
    "cylinder": (2.0, 2.0, 3.0),
    "sphere": (2.4, 2.4, 2.4),
    "cone": (2.4, 2.4, 3.0),
}

GREENS = [(0.1, 0.34, 0.14), (0.14, 0.42, 0.17), (0.18, 0.5, 0.2),
          (0.25, 0.55, 0.22), (0.08, 0.3, 0.15), (0.32, 0.58, 0.25)]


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


def _jit(rng, colour, amt=0.06):
    f = 1.0 + rng.uniform(-amt, amt)
    return tuple(min(1.0, max(0.0, c * f * (1.0 + rng.uniform(-amt, amt) / 2)))
                 for c in colour)


def _shade(colour, factor):
    return tuple(min(1.0, max(0.0, c * factor)) for c in colour)


def _beam(m, p1, p2, r, colour, seg=6, r2=None):
    """Cylinder between two points (branches, legs, poles, wires)."""
    a = np.array(p1, float)
    b = np.array(p2, float)
    axis = b - a
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return
    axis /= length
    helper = np.array([0.0, 0.0, 1.0])
    if abs(axis @ helper) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    r2 = r if r2 is None else r2
    pts, faces = [], []
    for i in range(seg):
        t = 2 * math.pi * i / seg
        d = math.cos(t) * u + math.sin(t) * v
        pts.append(tuple(a + r * d))
        pts.append(tuple(b + r2 * d))
    for i in range(seg):
        x, y = 2 * i, 2 * ((i + 1) % seg)
        faces += [(x, y, y + 1), (x, y + 1, x + 1)]
    top = len(pts)
    pts.append(tuple(b))
    bot = len(pts)
    pts.append(tuple(a))
    for i in range(seg):
        x, y = 2 * i, 2 * ((i + 1) % seg)
        faces += [(x + 1, y + 1, top), (y, x, bot)]
    m.add(pts, faces, colour)


def _quad(m, pts, colour, double=False):
    faces = [(0, 1, 2), (0, 2, 3)]
    if double:
        faces += [(2, 1, 0), (3, 2, 0)]
    m.add([tuple(p) for p in pts], faces, colour, flat=True)


def _leaf(m, cx, cy, cz, length, width, ang, tilt, colour):
    dx, dy = math.cos(ang), math.sin(ang)
    px, py = -dy, dx
    tip = (cx + dx * length, cy + dy * length, cz + tilt * length)
    mid_z = cz + tilt * length * 0.45
    pts = [(cx, cy, cz),
           (cx + dx * length * 0.5 + px * width,
            cy + dy * length * 0.5 + py * width, mid_z),
           tip,
           (cx + dx * length * 0.5 - px * width,
            cy + dy * length * 0.5 - py * width, mid_z)]
    _quad(m, pts, colour, double=True)


def _patch_grid(m, cx, cy, w, d, nx, ny, colours, rng, z=0.02, amt=0.08):
    for j in range(ny):
        for i in range(nx):
            x0 = cx - w / 2 + w * i / nx
            y0 = cy - d / 2 + d * j / ny
            x1 = cx - w / 2 + w * (i + 1) / nx
            y1 = cy - d / 2 + d * (j + 1) / ny
            _quad(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)],
                  _jit(rng, rng.choice(colours), amt))


def _tree(m, x, y, s, rng, clusters=52):
    """Branched tree: leaning segmented trunk, branches, leaf clusters."""
    bark = _jit(rng, (0.36, 0.24, 0.15), 0.1)
    lean = rng.uniform(-0.12, 0.12) * s
    p0 = (x, y, 0)
    p1 = (x + lean * 0.4, y + rng.uniform(-0.1, 0.1) * s, 1.5 * s)
    p2 = (x + lean, y, 2.7 * s)
    _beam(m, p0, p1, 0.21 * s, bark, seg=8, r2=0.15 * s)
    _beam(m, p1, p2, 0.15 * s, bark, seg=8, r2=0.09 * s)
    tips = []
    for i in range(7):
        a = 2 * math.pi * i / 7 + rng.uniform(-0.3, 0.3)
        r = rng.uniform(0.9, 1.6) * s
        tip = (p2[0] + r * math.cos(a), p2[1] + r * math.sin(a),
               p2[2] + rng.uniform(0.7, 1.5) * s)
        _beam(m, p2, tip, 0.07 * s, bark, seg=6, r2=0.03 * s)
        tips.append(tip)
    centre = (p2[0], p2[1], p2[2] + 1.25 * s)
    for _ in range(clusters):
        if rng.random() < 0.55:
            base = rng.choice(tips)
            cx = base[0] + rng.uniform(-0.7, 0.7) * s
            cy = base[1] + rng.uniform(-0.7, 0.7) * s
            cz = base[2] + rng.uniform(-0.35, 0.75) * s
        else:
            th = rng.uniform(0, 2 * math.pi)
            ph = math.acos(rng.uniform(-1, 1))
            rr = (rng.random() ** 0.4)
            cx = centre[0] + 1.75 * s * rr * math.sin(ph) * math.cos(th)
            cy = centre[1] + 1.75 * s * rr * math.sin(ph) * math.sin(th)
            cz = centre[2] + 1.15 * s * rr * math.cos(ph)
        rad = rng.uniform(0.3, 0.5) * s
        m.sphere(cx, cy, cz, rad, rad * rng.uniform(0.8, 1.0),
                 rad * 0.72, _jit(rng, rng.choice(GREENS), 0.1),
                 seg=9, rings=6)


def _bush(m, x, y, s, rng):
    for _ in range(16):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0, 0.55) * s
        rad = rng.uniform(0.28, 0.48) * s
        m.sphere(x + r * math.cos(a), y + r * math.sin(a),
                 rng.uniform(0.3, 0.75) * s, rad, rad, rad * 0.75,
                 _jit(rng, rng.choice(GREENS), 0.1), seg=8, rings=5)


def _car(m, x, y, rot, colour, rng):
    cs, sn = math.cos(rot), math.sin(rot)

    def P(lx, ly, lz):
        return (x + lx * cs - ly * sn, y + lx * sn + ly * cs, lz)

    body = _jit(rng, colour, 0.04)
    glass = (0.1, 0.16, 0.22)
    m.box(*P(0, 0, 0.52), 4.3, 1.82, 0.62, body, rot=rot)
    m.box(*P(1.55, 0, 0.78), 1.15, 1.7, 0.3, _shade(body, 0.92), rot=rot)
    m.box(*P(-0.25, 0, 1.08), 2.25, 1.66, 0.58, glass, rot=rot)
    m.box(*P(-0.25, 0, 1.42), 2.05, 1.72, 0.09, body, rot=rot)
    m.box(*P(-2.02, 0, 0.86), 0.35, 1.7, 0.34, _shade(body, 0.9), rot=rot)
    for lx in (1.38, -1.38):
        for ly in (0.86, -0.86):
            _beam(m, P(lx, ly - 0.13, 0.34), P(lx, ly + 0.13, 0.34),
                  0.34, (0.06, 0.06, 0.07), seg=12)
            _beam(m, P(lx, ly - 0.14, 0.34), P(lx, ly + 0.14, 0.34),
                  0.16, (0.62, 0.64, 0.66), seg=10)
    for ly in (0.58, -0.58):
        m.box(*P(2.16, ly, 0.62), 0.07, 0.42, 0.18, (1.0, 0.92, 0.65),
              rot=rot)
        m.box(*P(-2.16, ly, 0.68), 0.07, 0.42, 0.16, (0.75, 0.12, 0.1),
              rot=rot)


def _lamp(m, x, y, h, rng, arm_dir=1):
    pole = (0.24, 0.27, 0.3)
    m.cylinder(x, y, 0, 0.16, 0.35, _shade(pole, 0.8), seg=10)
    _beam(m, (x, y, 0), (x, y, h), 0.07, pole, seg=8)
    _beam(m, (x, y, h), (x, y + arm_dir * 1.15, h + 0.18), 0.05, pole,
          seg=6)
    m.box(x, y + arm_dir * 1.3, h + 0.16, 0.34, 0.85, 0.12, pole)
    m.box(x, y + arm_dir * 1.3, h + 0.09, 0.26, 0.7, 0.05,
          (1.0, 0.86, 0.52))


def _person(m, x, y, rng):
    h = rng.uniform(1.58, 1.82)
    cloth = rng.choice([(0.2, 0.3, 0.55), (0.65, 0.25, 0.2),
                        (0.25, 0.5, 0.35), (0.85, 0.7, 0.3),
                        (0.4, 0.3, 0.5), (0.9, 0.9, 0.9)])
    skin = rng.choice([(0.62, 0.44, 0.3), (0.5, 0.34, 0.22),
                       (0.74, 0.55, 0.4)])
    _beam(m, (x, y, 0), (x, y, h * 0.52), 0.13, _shade(cloth, 0.55),
          seg=7)
    _beam(m, (x, y, h * 0.5), (x, y, h * 0.86), 0.17, cloth, seg=8,
          r2=0.14)
    m.sphere(x, y, h * 0.95, 0.115, 0.115, 0.135, skin, seg=9, rings=6)


def _window(m, face, along, z, off, ww, wh, glass, frame):
    """Framed window with mullions on one facade."""
    if face in ("front", "back"):
        s = -1 if face == "front" else 1
        m.box(along, s * off, z, ww, 0.1, wh, frame)
        m.box(along, s * (off + 0.035), z, ww * 0.84, 0.1, wh * 0.84, glass)
        m.box(along, s * (off + 0.07), z, 0.055, 0.06, wh * 0.84, frame)
    else:
        s = -1 if face == "left" else 1
        m.box(s * off, along, z, 0.1, ww, wh, frame)
        m.box(s * (off + 0.035), along, z, 0.1, ww * 0.84, wh * 0.84, glass)
        m.box(s * (off + 0.07), along, z, 0.06, 0.055, wh * 0.84, frame)


def _glass(rng, night_lit=0.22):
    r = rng.random()
    if r < night_lit:
        return _jit(rng, (1.0, 0.78, 0.42), 0.08)
    if r < 0.62:
        return _jit(rng, (0.36, 0.55, 0.68), 0.12)
    if r < 0.85:
        return _jit(rng, (0.16, 0.26, 0.36), 0.1)
    return _jit(rng, (0.62, 0.76, 0.84), 0.08)


# ---------------------------------------------------------------- building
def _building(m, w, d, h, floors, rng, accent):
    palettes = [
        ((0.84, 0.8, 0.72), (0.52, 0.44, 0.36), (0.38, 0.34, 0.3)),
        ((0.72, 0.74, 0.76), (0.3, 0.36, 0.42), (0.24, 0.27, 0.31)),
        ((0.78, 0.58, 0.44), (0.55, 0.36, 0.26), (0.4, 0.3, 0.24)),
        ((0.88, 0.84, 0.76), (0.24, 0.42, 0.46), (0.3, 0.3, 0.32)),
        ((0.66, 0.7, 0.72), (0.2, 0.3, 0.4), (0.22, 0.25, 0.29)),
    ]
    wall, trim, roof_c = rng.choice(palettes)
    if accent:
        trim = accent
    frame = _shade(trim, 0.72)
    # Ground: plaza tiles, lawn, road with markings in front.
    _patch_grid(m, 0, 0, w * 2.5, d * 2.7, 18, 16,
                [(0.58, 0.6, 0.58), (0.52, 0.55, 0.54), (0.62, 0.63, 0.6)],
                rng, z=0.0)
    _patch_grid(m, 0, d * 0.95, w * 2.5, d * 0.75, 16, 5,
                [(0.24, 0.48, 0.24), (0.3, 0.55, 0.28), (0.2, 0.42, 0.22)],
                rng, z=0.03)
    road_y = -d * 1.12
    m.box(0, road_y, 0.04, w * 2.5, d * 0.52, 0.08, (0.16, 0.17, 0.19))
    for i in range(12):
        x = -w * 1.15 + i * w * 0.21
        m.box(x, road_y, 0.1, w * 0.09, 0.22, 0.03, (0.92, 0.9, 0.8))
    m.box(0, road_y + d * 0.31, 0.07, w * 2.5, d * 0.1, 0.14,
           (0.66, 0.67, 0.65))
    # Podium and entrance.
    pod_h = min(4.4, h * 0.13)
    m.box(0, 0, pod_h / 2, w * 1.14, d * 1.14, pod_h, _shade(wall, 0.88))
    for i in range(5):
        x = -w * 0.36 + i * w * 0.18
        _window(m, "front", x, pod_h * 0.52, d * 0.57, w * 0.13,
                pod_h * 0.72, _glass(rng, 0.35), frame)
    m.box(0, -d * 0.6, pod_h * 0.42, w * 0.2, 0.12, pod_h * 0.84,
          (0.12, 0.2, 0.28))
    m.box(0, -d * 0.72, pod_h * 0.92, w * 0.34, d * 0.3, 0.22, trim)
    for x in (-w * 0.15, w * 0.15):
        m.cylinder(x, -d * 0.84, 0, 0.14, pod_h * 0.9, trim, seg=10)
    for i in range(3):
        m.box(0, -d * (0.66 + i * 0.07), 0.09 + i * 0.0, w * 0.3,
              d * 0.07, 0.18 - i * 0.05, (0.7, 0.7, 0.68))
    m.box(0, -d * 0.585, pod_h + 0.45, w * 0.5, 0.1, 0.7, trim)
    # Tower.
    m.box(0, 0, h / 2, w, d, h, wall)
    for x in (-w / 2, w / 2):
        for y in (-d / 2, d / 2):
            m.box(x, y, h / 2, 0.55, 0.55, h, _shade(wall, 0.86))
    fh = h / floors
    panel_cols = max(4, min(10, round(w / 2.5)))
    for i in range(panel_cols):
        if i % 2:
            continue
        x = -w / 2 + w * (i + 0.5) / panel_cols
        m.box(x, -d / 2 - 0.015, h / 2, w / panel_cols * 0.96, 0.05, h,
              _shade(wall, 0.94))
        m.box(x, d / 2 + 0.015, h / 2, w / panel_cols * 0.96, 0.05, h,
              _shade(wall, 0.94))
    cols_f = max(4, min(10, round(w / 2.5)))
    cols_s = max(3, min(8, round(d / 2.5)))
    for f in range(floors):
        z = fh * (f + 0.55)
        if f > 0:
            m.box(0, 0, fh * f, w + 0.22, d + 0.22, 0.17,
                  _jit(rng, trim, 0.04))
        for i in range(cols_f):
            x = -w / 2 + w * (i + 0.5) / cols_f
            _window(m, "front", x, z, d / 2, w / cols_f * 0.64,
                    fh * 0.56, _glass(rng), frame)
            _window(m, "back", x, z, d / 2, w / cols_f * 0.64,
                    fh * 0.56, _glass(rng), frame)
            if f >= 1 and (i + f) % 2 == 0:
                by = -d / 2 - 0.75
                m.box(x, by, fh * f + 0.32, w / cols_f * 0.8, 1.5, 0.16,
                      _shade(wall, 0.8))
                m.box(x, by - 0.72, fh * f + 0.85, w / cols_f * 0.8, 0.07,
                      0.95, _shade(trim, 0.85))
                for sx in (-1, 1):
                    m.box(x + sx * w / cols_f * 0.4, by, fh * f + 0.85,
                          0.07, 1.45, 0.95, _shade(trim, 0.85))
        for i in range(cols_s):
            y = -d / 2 + d * (i + 0.5) / cols_s
            _window(m, "left", y, z, w / 2, d / cols_s * 0.64,
                    fh * 0.56, _glass(rng), frame)
            _window(m, "right", y, z, w / 2, d / cols_s * 0.64,
                    fh * 0.56, _glass(rng), frame)
            if rng.random() < 0.3:
                m.box(w / 2 + 0.32, y, fh * f + 0.55, 0.55, 0.85, 0.65,
                      _jit(rng, (0.72, 0.74, 0.75), 0.06))
    # Roof: parapet, lift room, tank, AC units, solar panels.
    m.box(0, 0, h + 0.12, w + 0.3, d + 0.3, 0.24, roof_c)
    for x, y, sx, sy in [(0, -d / 2, w, 0.25), (0, d / 2, w, 0.25),
                         (-w / 2, 0, 0.25, d), (w / 2, 0, 0.25, d)]:
        m.box(x, y, h + 0.65, sx, sy, 0.85, _shade(wall, 0.9))
    m.box(-w * 0.28, d * 0.22, h + 1.5, w * 0.26, d * 0.3, 2.6,
          _shade(wall, 0.92))
    m.cylinder(w * 0.3, d * 0.26, h + 0.25, 1.5, 2.2,
               (0.16, 0.16, 0.18), seg=16)
    m.cylinder(w * 0.3, d * 0.26, h + 2.45, 1.62, 0.22,
               (0.24, 0.24, 0.26), seg=16)
    for i in range(4):
        m.box(-w * 0.36 + i * w * 0.13, -d * 0.3, h + 0.85, 1.7, 1.1,
              1.15, _jit(rng, (0.7, 0.72, 0.74), 0.05))
    for i in range(5):
        x = w * 0.05 + i * w * 0.085
        y = -d * 0.28
        _quad(m, [(x, y - 1.0, h + 0.55), (x + w * 0.07, y - 1.0, h + 0.55),
                  (x + w * 0.07, y + 1.0, h + 1.55), (x, y + 1.0, h + 1.55)],
              _jit(rng, (0.1, 0.22, 0.42), 0.06), double=True)
    # Life around it.
    for x in (-w * 0.85, -w * 0.62, w * 0.62, w * 0.85):
        _tree(m, x, -d * 0.72, rng.uniform(0.75, 0.95), rng, clusters=40)
    for x in (-w * 0.8, w * 0.8):
        _tree(m, x, d * 0.85, rng.uniform(0.8, 1.0), rng, clusters=40)
    for i in range(8):
        _bush(m, rng.uniform(-w * 0.58, w * 0.58), -d * 0.68,
              rng.uniform(0.7, 1.0), rng)
    car_cols = [(0.85, 0.85, 0.87), (0.16, 0.16, 0.18), (0.65, 0.15, 0.12),
                (0.15, 0.3, 0.6), (0.55, 0.57, 0.6)]
    for i, x in enumerate((-w * 0.7, -w * 0.25, w * 0.35, w * 0.8)):
        _car(m, x, road_y + (d * 0.13 if i % 2 else -d * 0.13),
             0 if i % 2 else math.pi, rng.choice(car_cols), rng)
    for x in (-w * 0.9, 0, w * 0.9):
        _lamp(m, x, road_y + d * 0.3, 6.2, rng, arm_dir=-1)
    for _ in range(7):
        _person(m, rng.uniform(-w * 0.5, w * 0.5), -d * 0.78, rng)
    return [f"{floors} floors, framed windows on all four facades",
            "balconies, podium entrance, rooftop tank and solar panels",
            "plaza, lawn, road with cars, lamps and trees"]


# ------------------------------------------------------------------- house
def _house(m, w, d, h, rng, accent):
    wall = rng.choice([(0.92, 0.86, 0.74), (0.88, 0.8, 0.68),
                       (0.8, 0.72, 0.62), (0.9, 0.88, 0.84)])
    roof_c = rng.choice([(0.62, 0.28, 0.2), (0.45, 0.3, 0.24),
                         (0.32, 0.34, 0.4), (0.55, 0.32, 0.22)])
    trim = accent or (0.42, 0.3, 0.2)
    wall_h = h * 0.58
    roof_h = h - wall_h
    _patch_grid(m, 0, 0, w * 2.6, d * 2.8, 18, 16,
                [(0.26, 0.5, 0.26), (0.32, 0.56, 0.3), (0.22, 0.44, 0.24)],
                rng, z=0.0)
    # Driveway, path stones, road.
    m.box(w * 0.78, -d * 0.85, 0.04, w * 0.42, d * 1.15, 0.08,
          (0.62, 0.62, 0.6))
    for i in range(5):
        m.box(0, -d * (0.62 + i * 0.16), 0.05, 1.25, d * 0.11, 0.1,
              _jit(rng, (0.72, 0.68, 0.6), 0.05))
    m.box(0, -d * 1.62, 0.04, w * 2.6, d * 0.42, 0.08, (0.17, 0.18, 0.2))
    for i in range(9):
        m.box(-w * 1.15 + i * w * 0.29, -d * 1.62, 0.1, w * 0.13, 0.18,
              0.03, (0.92, 0.9, 0.8))
    # Walls, stone base, corner trim.
    m.box(0, 0, wall_h / 2, w, d, wall_h, wall)
    m.box(0, 0, wall_h * 0.09, w + 0.18, d + 0.18, wall_h * 0.18,
          _jit(rng, (0.55, 0.5, 0.45), 0.05))
    for x in (-w / 2, w / 2):
        for y in (-d / 2, d / 2):
            m.box(x, y, wall_h / 2, 0.34, 0.34, wall_h, _shade(wall, 0.9))
    # Gable roof prism + tile rows + ridge.
    ov = 0.55
    eave = [(-w / 2 - ov, -d / 2 - ov, wall_h), (w / 2 + ov, -d / 2 - ov, wall_h),
            (w / 2 + ov, d / 2 + ov, wall_h), (-w / 2 - ov, d / 2 + ov, wall_h)]
    ridge = [(-w / 2 - ov, 0, h), (w / 2 + ov, 0, h)]
    _quad(m, [eave[0], eave[1], ridge[1], ridge[0]], roof_c)
    _quad(m, [eave[2], eave[3], ridge[0], ridge[1]], _shade(roof_c, 0.92))
    m.add([(-w / 2, -d / 2, wall_h), (-w / 2, d / 2, wall_h), (-w / 2, 0, h)],
          [(0, 1, 2)], _shade(wall, 0.96), flat=True)
    m.add([(w / 2, d / 2, wall_h), (w / 2, -d / 2, wall_h), (w / 2, 0, h)],
          [(0, 1, 2)], _shade(wall, 0.96), flat=True)
    for side in (-1, 1):
        for t_i in range(7):
            t0, t1 = t_i / 7, (t_i + 0.82) / 7
            y0 = side * (d / 2 + ov) * (1 - t0)
            y1 = side * (d / 2 + ov) * (1 - t1)
            z0 = wall_h + roof_h * t0 + 0.035
            z1 = wall_h + roof_h * t1 + 0.035
            pts = [(-w / 2 - ov, y0, z0), (w / 2 + ov, y0, z0),
                   (w / 2 + ov, y1, z1), (-w / 2 - ov, y1, z1)]
            if side > 0:
                pts = pts[::-1]
            _quad(m, pts, _jit(rng, roof_c, 0.09))
    m.box(0, 0, h + 0.07, w + 2 * ov + 0.1, 0.34, 0.16, _shade(roof_c, 0.8))
    # Chimney, windows with shutters, door and porch.
    m.box(w * 0.3, d * 0.14, h - roof_h * 0.18, 0.72, 0.72, roof_h * 0.95,
          (0.6, 0.38, 0.3))
    m.box(w * 0.3, d * 0.14, h + roof_h * 0.32, 0.92, 0.92, 0.18,
          (0.45, 0.4, 0.36))
    frame = (0.94, 0.92, 0.88)
    for x in (-w * 0.32, w * 0.32):
        _window(m, "front", x, wall_h * 0.58, d / 2, 1.35, 1.5,
                _glass(rng, 0.3), frame)
        for sx in (-1, 1):
            m.box(x + sx * 0.95, -d / 2 - 0.05, wall_h * 0.58, 0.42, 0.08,
                  1.5, _jit(rng, trim, 0.05))
        m.box(x, -d / 2 - 0.16, wall_h * 0.58 - 0.88, 1.7, 0.34, 0.16,
              frame)
        for i in range(6):
            m.sphere(x - 0.65 + i * 0.26, -d / 2 - 0.18,
                     wall_h * 0.58 - 0.72, 0.11, 0.11, 0.11,
                     rng.choice([(0.85, 0.25, 0.3), (0.95, 0.75, 0.25),
                                 (0.9, 0.5, 0.7)]), seg=8, rings=5)
    for y in (-d * 0.24, d * 0.24):
        _window(m, "left", y, wall_h * 0.58, w / 2, 1.25, 1.45,
                _glass(rng, 0.3), frame)
        _window(m, "right", y, wall_h * 0.58, w / 2, 1.25, 1.45,
                _glass(rng, 0.3), frame)
    _window(m, "back", -w * 0.25, wall_h * 0.58, d / 2, 1.5, 1.5,
            _glass(rng, 0.3), frame)
    m.box(0, -d / 2 - 0.06, wall_h * 0.4, 1.15, 0.12, wall_h * 0.8, trim)
    m.box(0, -d / 2 - 0.14, wall_h * 0.66, 0.62, 0.06, wall_h * 0.3,
            (0.55, 0.72, 0.82))
    m.sphere(0.42, -d / 2 - 0.16, wall_h * 0.4, 0.06, 0.06, 0.06,
             (0.85, 0.7, 0.3), seg=8, rings=5)
    m.box(0, -d * 0.68, wall_h * 0.88, w * 0.34, d * 0.34, 0.18, roof_c)
    for x in (-w * 0.14, w * 0.14):
        m.cylinder(x, -d * 0.82, 0, 0.11, wall_h * 0.86, frame, seg=10)
    for i in range(3):
        m.box(0, -d * (0.58 + i * 0.055), 0.08, 1.7, d * 0.06,
              0.16 - i * 0.04, (0.7, 0.68, 0.64))
    # Garage, fence, garden life.
    gx = w * 0.78
    m.box(gx, 0, wall_h * 0.42, w * 0.42, d * 0.92, wall_h * 0.84,
          _shade(wall, 0.94))
    _quad(m, [(gx - w * 0.24, -d * 0.52, wall_h * 0.84),
              (gx + w * 0.24, -d * 0.52, wall_h * 0.84),
              (gx + w * 0.24, d * 0.52, wall_h * 0.84),
              (gx - w * 0.24, d * 0.52, wall_h * 0.84)], roof_c)
    m.box(gx, -d * 0.47, wall_h * 0.38, w * 0.34, 0.1, wall_h * 0.72,
          (0.78, 0.78, 0.76))
    for i in range(4):
        m.box(gx, -d * 0.53, wall_h * (0.16 + i * 0.18), w * 0.34, 0.04,
              0.05, (0.55, 0.55, 0.53))
    _car(m, gx, -d * 0.95, math.pi / 2, rng.choice(
        [(0.7, 0.16, 0.14), (0.85, 0.85, 0.87), (0.18, 0.3, 0.55)]), rng)
    fence_c = (0.88, 0.86, 0.8)
    for i in range(15):
        x = -w * 1.25 + i * w * 0.18
        if abs(x) > w * 0.22:
            m.box(x, -d * 1.32, 0.55, 0.11, 0.05, 1.1, fence_c)
    m.box(0, -d * 1.32, 0.82, w * 2.5, 0.05, 0.09, fence_c)
    _tree(m, -w * 0.92, d * 0.55, 1.05, rng, clusters=58)
    _tree(m, w * 1.05, d * 0.75, 0.8, rng, clusters=44)
    _tree(m, -w * 1.05, -d * 0.7, 0.62, rng, clusters=36)
    for i in range(9):
        _bush(m, rng.uniform(-w * 0.62, w * 0.62), -d * 0.6,
              rng.uniform(0.55, 0.85), rng)
    for _ in range(46):
        m.sphere(rng.uniform(-w * 1.2, w * 1.2),
                 rng.uniform(-d * 1.25, d * 1.25), 0.14, 0.09, 0.09, 0.09,
                 rng.choice([(0.9, 0.35, 0.4), (0.95, 0.8, 0.3),
                             (0.95, 0.95, 0.95), (0.75, 0.5, 0.85)]),
                 seg=7, rings=5)
    _lamp(m, -w * 1.05, -d * 1.42, 4.6, rng, arm_dir=-1)
    return ["tiled gable roof, chimney, porch and garage",
            "framed windows with shutters and flower boxes",
            "lawn, driveway with car, fence, trees and road"]


# ------------------------------------------------------------------- field
def _field(m, w, d, h, rng, accent):
    _patch_grid(m, 0, 0, w * 1.22, d * 1.3, 20, 14,
                [(0.42, 0.33, 0.2), (0.48, 0.38, 0.23), (0.38, 0.3, 0.19)],
                rng, z=-0.03)
    _patch_grid(m, 0, 0, w, d, 16, 12,
                [(0.3, 0.42, 0.2), (0.36, 0.46, 0.22), (0.42, 0.38, 0.2)],
                rng, z=-0.01)
    rows = max(8, min(20, round(d / 2.2)))
    per = max(22, min(44, round(w / 1.35)))
    crop_h = max(0.5, h)
    for row in range(rows):
        y = -d / 2 + d * (row + 0.5) / rows
        m.box(0, y, 0.09, w, d / rows * 0.5, 0.18,
              _jit(rng, (0.36, 0.27, 0.17), 0.07))
        for i in range(per):
            x = -w / 2 + w * (i + 0.5) / per + rng.uniform(-0.18, 0.18)
            yy = y + rng.uniform(-0.16, 0.16)
            ph = crop_h * rng.uniform(0.78, 1.18)
            stem = _jit(rng, (0.24, 0.48, 0.2), 0.1)
            _beam(m, (x, yy, 0.14), (x + rng.uniform(-0.06, 0.06), yy,
                                     0.14 + ph), 0.028, stem, seg=5,
                  r2=0.016)
            for lv in range(5):
                t = 0.3 + 0.62 * lv / 4
                _leaf(m, x, yy, 0.14 + ph * t,
                      rng.uniform(0.62, 0.92) * (1.15 - t * 0.4), 0.115,
                      rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 0.55),
                      _jit(rng, rng.choice(GREENS), 0.1))
            if rng.random() < 0.16:
                m.sphere(x, yy, 0.2 + ph, 0.09, 0.09, 0.16,
                         _jit(rng, (0.92, 0.76, 0.3), 0.08), seg=7, rings=5)
    # Irrigation channel, dirt road, shed, border trees, fence.
    m.box(0, d * 0.58, 0.05, w * 1.1, 1.5, 0.1, (0.5, 0.42, 0.3))
    m.box(0, d * 0.58, 0.12, w * 1.1, 0.95, 0.06, (0.25, 0.5, 0.68))
    m.box(0, -d * 0.62, 0.04, w * 1.22, d * 0.13, 0.08, (0.56, 0.46, 0.33))
    for i in range(10):
        m.box(-w * 0.55 + i * w * 0.12, -d * 0.62, 0.09, w * 0.05, 0.3,
              0.03, _jit(rng, (0.48, 0.39, 0.28), 0.08))
    sx, sy = -w * 0.44, d * 0.44
    m.box(sx, sy, 1.35, 4.6, 3.6, 2.7, (0.76, 0.7, 0.6))
    _quad(m, [(sx - 2.6, sy - 2.0, 2.7), (sx + 2.6, sy - 2.0, 2.7),
              (sx + 2.6, sy, 3.7), (sx - 2.6, sy, 3.7)], (0.55, 0.3, 0.22))
    _quad(m, [(sx + 2.6, sy + 2.0, 2.7), (sx - 2.6, sy + 2.0, 2.7),
              (sx - 2.6, sy, 3.7), (sx + 2.6, sy, 3.7)], (0.5, 0.28, 0.2))
    m.box(sx, sy - 1.84, 1.05, 1.05, 0.1, 2.1, (0.4, 0.28, 0.18))
    m.cylinder(sx + 3.6, sy, 0, 0.95, 1.9, (0.14, 0.14, 0.16), seg=14)
    for i in range(7):
        _tree(m, -w * 0.56 + i * w * 0.19, d * 0.72,
              rng.uniform(0.8, 1.1), rng, clusters=40)
    for i in range(4):
        _tree(m, -w * 0.62, -d * 0.4 + i * d * 0.28,
              rng.uniform(0.7, 1.0), rng, clusters=36)
        _tree(m, w * 0.62, -d * 0.4 + i * d * 0.28,
              rng.uniform(0.7, 1.0), rng, clusters=36)
    for i in range(17):
        x = -w * 0.58 + i * w * 0.072
        m.box(x, -d * 0.55, 0.55, 0.12, 0.12, 1.1, (0.45, 0.34, 0.22))
    _beam(m, (-w * 0.58, -d * 0.55, 1.0), (w * 0.58, -d * 0.55, 1.0),
          0.018, (0.3, 0.3, 0.32), seg=5)
    _beam(m, (-w * 0.58, -d * 0.55, 0.62), (w * 0.58, -d * 0.55, 0.62),
          0.018, (0.3, 0.3, 0.32), seg=5)
    return [f"{rows} crop rows, {rows * per} individual plants with leaves",
            "soil ridges, irrigation channel and dirt road",
            "farm shed, water tank, border trees and fence"]


# ----------------------------------------------------------------- terrain
def _terrain(m, w, d, h, rng, accent):
    n = 76
    xs = np.linspace(-w / 2, w / 2, n)
    ys = np.linspace(-d / 2, d / 2, n)
    X, Y = np.meshgrid(xs, ys)
    height = np.zeros((n, n))
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    for _ in range(11):
        cx, cy = nrng.uniform(-0.55, 0.55, 2) * np.array([w, d])
        wid = nrng.uniform(0.14, 0.42) * w
        amp = nrng.uniform(0.35, 1.0) * h
        height += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2)
                               / (2 * (wid / 2) ** 2))
    height += (X / w + 0.5) * h * 0.35
    lake = h * 0.16
    pts, cols, faces = [], [], []
    hmax = height.max()
    for j in range(n):
        for i in range(n):
            z = float(height[j, i])
            slope = 0.0
            if 0 < i < n - 1 and 0 < j < n - 1:
                slope = (abs(height[j, i + 1] - height[j, i - 1])
                         + abs(height[j + 1, i] - height[j - 1, i])) / h
            t = z / hmax
            if z < lake:
                c = (0.2, 0.46, 0.66)
                z = lake
            elif t > 0.88:
                c = (0.94, 0.96, 0.98)
            elif slope > 0.24 or t > 0.72:
                c = (0.48, 0.45, 0.42)
            elif t > 0.5:
                c = (0.3, 0.48, 0.28)
            elif t > 0.24:
                c = (0.36, 0.56, 0.3)
            else:
                c = (0.48, 0.64, 0.34)
            pts.append((float(xs[i]), float(ys[j]), z))
            cols.append(_jit(rng, c, 0.05))
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
    off = len(m.v)
    m.v.extend(pts)
    m.c.extend(cols)
    m.f.extend([(a + off, b + off, c + off) for a, b, c in faces])
    m.flat.extend([False] * len(faces))

    def ground_z(x, y):
        i = min(n - 1, max(0, round((x / w + 0.5) * (n - 1))))
        j = min(n - 1, max(0, round((y / d + 0.5) * (n - 1))))
        return max(float(height[j, i]), lake)

    placed = 0
    tries = 0
    while placed < 150 and tries < 900:
        tries += 1
        x = rng.uniform(-w * 0.48, w * 0.48)
        y = rng.uniform(-d * 0.48, d * 0.48)
        z = ground_z(x, y)
        if z <= lake + 0.4 or z > hmax * 0.66:
            continue
        s = rng.uniform(0.32, 0.55)
        _beam(m, (x, y, z - 0.2), (x, y, z + 1.5 * s), 0.14 * s,
              (0.36, 0.25, 0.16), seg=6)
        for k in range(3):
            m.cone(x, y, z + (1.1 + k * 0.85) * s, (1.35 - k * 0.34) * s,
                   1.7 * s, _jit(rng, rng.choice(GREENS[:4]), 0.09), seg=8)
        placed += 1
    for _ in range(42):
        x = rng.uniform(-w * 0.48, w * 0.48)
        y = rng.uniform(-d * 0.48, d * 0.48)
        z = ground_z(x, y)
        if z <= lake + 0.2:
            continue
        r = rng.uniform(0.5, 1.6)
        m.sphere(x, y, z + r * 0.25, r, r * 0.85, r * 0.6,
                 _jit(rng, (0.5, 0.48, 0.45), 0.08), seg=9, rings=6)
    return ["multi-peak relief with slope and height based colour",
            f"lake, snow peaks, {placed} pine trees and rocks",
            "generated fresh every build, never a stored sample"]


# ------------------------------------------------------------------ street
def _street_block(m, x, y, bw, bd, bh, rng, facing):
    wall = rng.choice([(0.82, 0.76, 0.66), (0.7, 0.72, 0.74),
                       (0.78, 0.6, 0.46), (0.86, 0.82, 0.74),
                       (0.62, 0.68, 0.72)])
    trim = _shade(wall, 0.68)
    m.box(x, y, bh / 2, bw, bd, bh, wall)
    m.box(x, y, bh + 0.18, bw + 0.35, bd + 0.35, 0.36, trim)
    floors = max(2, round(bh / 3.1))
    cols = max(3, round(bw / 2.3))
    face = "front" if facing < 0 else "back"
    off = abs(y) - 0  # not used; window helper uses absolute offset
    for f in range(floors):
        z = bh * (f + 0.55) / floors
        for i in range(cols):
            wx = x - bw / 2 + bw * (i + 0.5) / cols
            # window centred on the road-facing wall
            wy = y + facing * (bd / 2)
            m.box(wx, wy + facing * 0.03, z, bw / cols * 0.56, 0.1,
                  bh / floors * 0.54, _shade(trim, 0.8))
            m.box(wx, wy + facing * 0.07, z, bw / cols * 0.46, 0.1,
                  bh / floors * 0.44, _glass(rng, 0.3))
            by = y - facing * (bd / 2)
            m.box(wx, by - facing * 0.05, z, bw / cols * 0.46, 0.1,
                  bh / floors * 0.44, _glass(rng, 0.3))
    side_cols = max(2, round(bd / 2.4))
    for f in range(floors):
        z = bh * (f + 0.55) / floors
        for i in range(side_cols):
            wy2 = y - bd / 2 + bd * (i + 0.5) / side_cols
            for sx in (-1, 1):
                m.box(x + sx * (bw / 2 + 0.03), wy2, z, 0.1,
                      bd / side_cols * 0.5, bh / floors * 0.5,
                      _glass(rng, 0.3))
    # Shopfront, awning and sign band at street level.
    wy = y + facing * (bd / 2)
    m.box(x, wy + facing * 0.06, 1.55, bw * 0.82, 0.12, 2.7,
          (0.2, 0.32, 0.4))
    awn = rng.choice([(0.72, 0.22, 0.18), (0.16, 0.42, 0.4),
                      (0.2, 0.34, 0.62), (0.85, 0.6, 0.2)])
    _quad(m, [(x - bw * 0.44, wy, 3.15), (x + bw * 0.44, wy, 3.15),
              (x + bw * 0.44, wy + facing * 1.7, 2.55),
              (x - bw * 0.44, wy + facing * 1.7, 2.55)],
          awn, double=True)
    m.box(x, wy + facing * 0.1, 3.62, bw * 0.7, 0.14, 0.72,
          _jit(rng, awn, 0.05))
    for i in range(3):
        m.box(x - bw * 0.3 + i * bw * 0.3, y, bh + 0.75, 1.25, 0.95, 0.85,
              (0.7, 0.72, 0.74))


def _street(m, w, d, h, rng, accent):
    _patch_grid(m, 0, 0, w * 1.06, d * 1.5, 20, 12,
                [(0.55, 0.56, 0.54), (0.5, 0.52, 0.5), (0.6, 0.6, 0.57)],
                rng, z=-0.02)
    road_w = d * 0.44
    m.box(0, 0, 0.04, w * 1.06, road_w, 0.08, (0.15, 0.16, 0.18))
    for i in range(16):
        x = -w * 0.5 + i * w * 0.066
        m.box(x, 0, 0.1, w * 0.032, 0.22, 0.03, (0.93, 0.9, 0.78))
    for s in (-1, 1):
        m.box(0, s * (road_w / 2 + 1.5), 0.09, w * 1.06, 3.0, 0.18,
              (0.68, 0.68, 0.66))
    # Crosswalk.
    for i in range(6):
        m.box(-w * 0.3, -road_w / 2 + road_w * (i + 0.5) / 6, 0.1, 2.6,
              road_w / 9, 0.03, (0.92, 0.92, 0.9))
    blocks = 5
    for side in (-1, 1):
        for i in range(blocks):
            bw = w / blocks * rng.uniform(0.8, 0.92)
            bd = d * rng.uniform(0.3, 0.38)
            bh = h * rng.uniform(0.45, 0.95)
            x = -w / 2 + w * (i + 0.5) / blocks
            y = side * (road_w / 2 + 3.0 + bd / 2)
            _street_block(m, x, y, bw, bd, bh, rng, facing=-side)
    car_cols = [(0.85, 0.85, 0.87), (0.16, 0.16, 0.18), (0.65, 0.15, 0.12),
                (0.15, 0.3, 0.6), (0.8, 0.62, 0.16), (0.3, 0.55, 0.4)]
    for i in range(7):
        x = -w * 0.44 + i * w * 0.15 + rng.uniform(-1, 1)
        lane = road_w * 0.24 if i % 2 else -road_w * 0.24
        _car(m, x, lane, 0 if i % 2 else math.pi, rng.choice(car_cols), rng)
    for i in range(6):
        x = -w * 0.45 + i * w * 0.18
        _lamp(m, x, road_w / 2 + 2.6, 6.4, rng, arm_dir=-1)
        _lamp(m, x + w * 0.09, -road_w / 2 - 2.6, 6.4, rng, arm_dir=1)
        _tree(m, x + w * 0.045, road_w / 2 + 1.6, 0.62, rng, clusters=34)
        _tree(m, x + w * 0.13, -road_w / 2 - 1.6, 0.62, rng, clusters=34)
    # Traffic light and bus stop.
    tx, ty = -w * 0.3 + 2.2, road_w / 2 + 2.4
    _beam(m, (tx, ty, 0), (tx, ty, 5.4), 0.09, (0.22, 0.24, 0.26), seg=8)
    m.box(tx, ty - 0.25, 4.7, 0.42, 0.3, 1.25, (0.1, 0.1, 0.11))
    for i, c in enumerate([(0.85, 0.15, 0.12), (0.95, 0.75, 0.2),
                           (0.2, 0.8, 0.35)]):
        m.sphere(tx, ty - 0.44, 5.12 - i * 0.42, 0.13, 0.08, 0.13, c,
                 seg=9, rings=6)
    bx, by = w * 0.28, -road_w / 2 - 2.2
    for dx in (-2.2, 2.2):
        _beam(m, (bx + dx, by, 0), (bx + dx, by, 2.6), 0.07,
              (0.3, 0.33, 0.36), seg=7)
    m.box(bx, by, 2.72, 5.4, 1.7, 0.14, (0.25, 0.42, 0.46))
    m.box(bx, by - 0.75, 1.3, 5.2, 0.08, 2.4, (0.55, 0.72, 0.82))
    m.box(bx, by - 0.2, 0.62, 4.4, 0.55, 0.12, (0.5, 0.36, 0.22))
    for _ in range(10):
        _person(m, rng.uniform(-w * 0.46, w * 0.46),
                rng.choice([-1, 1]) * (road_w / 2 + rng.uniform(0.7, 2.6)),
                rng)
    return ["buildings both sides with shops, awnings and lit windows",
            "road with cars, crosswalk, traffic light and bus stop",
            "street lamps, pavement trees and people"]


# -------------------------------------------------------------- tree/plant
def _tree_scene(m, w, d, h, rng, accent):
    _patch_grid(m, 0, 0, w * 2.0, d * 2.0, 16, 16,
                [(0.27, 0.52, 0.27), (0.33, 0.58, 0.31), (0.23, 0.46, 0.25)],
                rng, z=0.0)
    for i in range(6):
        m.box(-w * 0.55 + i * w * 0.22, -d * 0.62, 0.05, w * 0.15,
              d * 0.13, 0.1, _jit(rng, (0.72, 0.68, 0.6), 0.05))
    _tree(m, 0, 0, h / 5.4, rng, clusters=120)
    _tree(m, -w * 0.72, d * 0.55, h / 8.5, rng, clusters=56)
    _tree(m, w * 0.78, d * 0.42, h / 9.5, rng, clusters=48)
    _tree(m, w * 0.66, -d * 0.66, h / 11, rng, clusters=38)
    for _ in range(10):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(w * 0.42, w * 0.85)
        _bush(m, r * math.cos(a), r * math.sin(a), rng.uniform(0.7, 1.1),
              rng)
    for _ in range(70):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.4, w * 0.95)
        m.sphere(r * math.cos(a), r * math.sin(a), 0.09, 0.1, 0.1, 0.07,
                 rng.choice([(0.9, 0.4, 0.35), (0.95, 0.8, 0.3),
                             (0.95, 0.95, 0.95), (0.65, 0.75, 0.3)]),
                 seg=7, rings=5)
    for _ in range(9):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(w * 0.35, w * 0.9)
        rad = rng.uniform(0.22, 0.5)
        m.sphere(r * math.cos(a), r * math.sin(a), rad * 0.4, rad,
                 rad * 0.85, rad * 0.62,
                 _jit(rng, (0.52, 0.5, 0.47), 0.07), seg=9, rings=6)
    # Bench under the tree.
    bx, by = w * 0.34, -d * 0.3
    for i in range(3):
        m.box(bx, by - 0.28 + i * 0.28, 0.62, 2.3, 0.2, 0.09,
              (0.52, 0.36, 0.22))
        m.box(bx, by + 0.42, 0.95 + i * 0.3, 2.3, 0.09, 0.2,
              (0.52, 0.36, 0.22))
    for dx in (-0.95, 0.95):
        m.box(bx + dx, by, 0.31, 0.12, 0.75, 0.62, (0.2, 0.22, 0.24))
        m.box(bx + dx, by + 0.42, 0.85, 0.12, 0.12, 1.35, (0.2, 0.22, 0.24))
    _lamp(m, -w * 0.62, -d * 0.62, 4.4, rng, arm_dir=1)
    return ["branched trunk with 120 leaf clusters, not a ball on a stick",
            "grass, stone path, bench, bushes and flowers",
            "smaller trees behind for depth"]


def _plant(m, w, d, h, rng, accent):
    # Wooden floor strips.
    for i in range(9):
        m.box(0, -w * 1.35 + i * w * 0.34, -0.03, w * 3.1, w * 0.33, 0.06,
              _jit(rng, (0.58, 0.42, 0.27), 0.07))
    pot = accent or rng.choice([(0.68, 0.36, 0.24), (0.85, 0.82, 0.78),
                                (0.3, 0.42, 0.46), (0.45, 0.32, 0.24)])
    pot_h = h * 0.34
    m.cylinder(0, 0, 0.02, w * 0.46, 0.05, _shade(pot, 0.85), seg=24)
    m.cylinder(0, 0, 0.05, w * 0.3, pot_h, pot, seg=24, r2=w * 0.42)
    m.cylinder(0, 0, pot_h - 0.02, w * 0.44, h * 0.055, _shade(pot, 1.08),
               seg=24, r2=w * 0.46)
    m.cylinder(0, 0, pot_h + h * 0.02, w * 0.4, 0.035, (0.3, 0.22, 0.15),
               seg=24)
    base_z = pot_h + h * 0.04
    for s_i in range(11):
        a = 2 * math.pi * s_i / 11 + rng.uniform(-0.25, 0.25)
        lean = rng.uniform(0.12, 0.42) * w
        top = (lean * math.cos(a), lean * math.sin(a),
               base_z + h * rng.uniform(0.42, 0.62))
        mid = (lean * 0.4 * math.cos(a), lean * 0.4 * math.sin(a),
               base_z + h * 0.3)
        stem = _jit(rng, (0.22, 0.46, 0.2), 0.1)
        _beam(m, (0, 0, base_z), mid, 0.022, stem, seg=6, r2=0.016)
        _beam(m, mid, top, 0.016, stem, seg=6, r2=0.01)
        for lv in range(9):
            t = lv / 8
            cx = mid[0] + (top[0] - mid[0]) * t
            cy = mid[1] + (top[1] - mid[1]) * t
            cz = mid[2] + (top[2] - mid[2]) * t
            _leaf(m, cx, cy, cz, rng.uniform(0.3, 0.48) * (1.15 - t * 0.35),
                  0.08, a + rng.uniform(-1.1, 1.1),
                  rng.uniform(0.05, 0.5),
                  _jit(rng, rng.choice(GREENS), 0.1))
        if rng.random() < 0.4:
            m.sphere(top[0], top[1], top[2] + 0.05, 0.055, 0.055, 0.07,
                     rng.choice([(0.9, 0.4, 0.45), (0.95, 0.78, 0.3),
                                 (0.92, 0.6, 0.8)]), seg=9, rings=6)
    return ["terracotta style pot with rim, saucer and soil",
            "eleven branching stems with shaped leaves",
            "wooden floor, flowers on some stems"]


# ------------------------------------------------------------------- chair
def _chair(m, w, d, h, rng, accent):
    for i in range(10):
        m.box(0, -1.7 + i * 0.38, -0.03, 4.4, 0.36, 0.06,
              _jit(rng, (0.6, 0.45, 0.3), 0.07))
    m.box(0, -0.15, 0.012, 2.3, 1.9, 0.025, (0.5, 0.27, 0.25))
    m.box(0, -0.15, 0.028, 2.02, 1.62, 0.012, (0.62, 0.38, 0.32))
    m.box(0, -0.15, 0.038, 1.7, 1.32, 0.01, (0.55, 0.32, 0.28))
    wood = accent or rng.choice([(0.52, 0.36, 0.22), (0.42, 0.29, 0.18),
                                 (0.62, 0.45, 0.28)])
    fabric = rng.choice([(0.32, 0.48, 0.5), (0.68, 0.4, 0.3),
                         (0.45, 0.52, 0.38), (0.75, 0.68, 0.55)])
    seat_z = h * 0.46
    for sx in (-1, 1):
        for sy in (-1, 1):
            _beam(m, (sx * w * 0.46, sy * d * 0.46, 0),
                  (sx * w * 0.4, sy * d * 0.4, seat_z), 0.032,
                  _jit(rng, wood, 0.05), seg=8, r2=0.026)
    for sy in (-1, 1):
        _beam(m, (-w * 0.44, sy * d * 0.44, h * 0.16),
              (w * 0.44, sy * d * 0.44, h * 0.16), 0.018, wood, seg=6)
    m.box(0, 0, seat_z + 0.025, w, d, 0.05, wood)
    m.box(0, -0.015, seat_z + 0.085, w * 0.94, d * 0.92, 0.075, fabric)
    m.box(0, -0.015, seat_z + 0.135, w * 0.88, d * 0.86, 0.035,
          _shade(fabric, 1.1))
    for sx in (-1, 1):
        _beam(m, (sx * w * 0.42, d * 0.42, seat_z),
              (sx * w * 0.44, d * 0.52, h), 0.03, wood, seg=8, r2=0.024)
        _beam(m, (sx * w * 0.5, -d * 0.34, seat_z + 0.05),
              (sx * w * 0.5, -d * 0.3, h * 0.68), 0.024, wood, seg=7)
        m.box(sx * w * 0.5, d * 0.02, h * 0.7, 0.085, d * 0.82, 0.045,
              _jit(rng, wood, 0.04))
    for i in range(3):
        t = i / 2
        z = h * (0.66 + 0.15 * i)
        y = d * (0.47 + 0.035 * i)
        m.box(0, y, z, w * 0.86, 0.045, h * 0.11, _jit(rng, wood, 0.05))
    m.box(0, d * 0.545, h * 0.985, w * 0.9, 0.055, h * 0.07,
          _shade(wood, 0.92))
    # Side table with books and a small plant.
    tx, ty = 0.95, 0.25
    m.cylinder(tx, ty, 0.56, 0.34, 0.045, wood, seg=20)
    _beam(m, (tx, ty, 0), (tx, ty, 0.56), 0.035, _shade(wood, 0.85), seg=8)
    m.cylinder(tx, ty, 0.01, 0.24, 0.035, _shade(wood, 0.85), seg=18)
    m.box(tx - 0.08, ty + 0.05, 0.62, 0.34, 0.25, 0.055, (0.7, 0.25, 0.2),
          rot=0.3)
    m.box(tx - 0.07, ty + 0.05, 0.675, 0.3, 0.22, 0.05, (0.2, 0.38, 0.55),
          rot=0.12)
    m.cylinder(tx + 0.17, ty - 0.14, 0.585, 0.075, 0.13, (0.68, 0.36, 0.24),
               seg=14, r2=0.09)
    for lv in range(12):
        _leaf(m, tx + 0.17, ty - 0.14, 0.78, rng.uniform(0.14, 0.22), 0.035,
              rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 0.8),
              _jit(rng, rng.choice(GREENS), 0.1))
    return ["wooden chair with cushion, slatted back and armrests",
            "rug, wooden floor and side table with books",
            "small potted plant beside it"]


def _primitive(m, kind, w, d, h, rng, accent):
    main = accent or (0.35, 0.62, 0.66)
    _patch_grid(m, 0, 0, max(w, d) * 2.4, max(w, d) * 2.4, 10, 10,
                [(0.5, 0.53, 0.52), (0.56, 0.58, 0.56)], rng, z=0.0)
    if kind == "box":
        m.box(0, 0, h / 2, w, d, h, main)
        m.box(0, 0, h + 0.03, w * 1.04, d * 1.04, 0.06, _shade(main, 0.75))
    elif kind == "cylinder":
        m.cylinder(0, 0, 0, w / 2, h, main, seg=40)
        m.cylinder(0, 0, h, w / 2 * 1.03, 0.05, _shade(main, 0.8), seg=40)
    elif kind == "sphere":
        m.sphere(0, 0, h / 2, w / 2, d / 2, h / 2, main, seg=36, rings=24)
    else:
        m.cone(0, 0, 0, w / 2, h, main, seg=40)
    return ["smooth shaded form on a tiled floor"]


BUILDERS = {
    "building": lambda m, w, d, h, fl, rng, ac: _building(m, w, d, h, fl, rng, ac),
    "house": lambda m, w, d, h, fl, rng, ac: _house(m, w, d, h, rng, ac),
    "tree": lambda m, w, d, h, fl, rng, ac: _tree_scene(m, w, d, h, rng, ac),
    "plant": lambda m, w, d, h, fl, rng, ac: _plant(m, w, d, h, rng, ac),
    "terrain": lambda m, w, d, h, fl, rng, ac: _terrain(m, w, d, h, rng, ac),
    "field": lambda m, w, d, h, fl, rng, ac: _field(m, w, d, h, rng, ac),
    "street": lambda m, w, d, h, fl, rng, ac: _street(m, w, d, h, rng, ac),
    "chair": lambda m, w, d, h, fl, rng, ac: _chair(m, w, d, h, rng, ac),
}


def build(spec: dict) -> dict:
    kind = str(spec.get("type") or "").strip().lower()
    if kind == "field crop" or kind == "crop":
        kind = "field"
    # Free-form: whatever the user described in chat, not only the
    # one-tap selected models.
    if kind == "scene" or spec.get("description") or spec.get("objects") \
            or (kind and kind not in TYPES):
        from . import freeform
        scene_spec = dict(spec)
        if kind and kind != "scene" and not scene_spec.get("objects"):
            scene_spec["objects"] = [{"kind": kind, "count": 1,
                                      "color": spec.get("color"),
                                      "scale": spec.get("scale") or 1.0}]
        return freeform.build_scene(scene_spec)
    if kind not in TYPES:
        raise ValueError("Choose what to build: building, house, field, "
                         "tree, plant, terrain, street or chair")
    dw, dd, dh = DEFAULTS[kind]
    given = {}
    for key, default in (("width", dw), ("depth", dd), ("height", dh)):
        value = spec.get(key)
        if value in (None, ""):
            continue
        value = float(value)
        if not (0.05 <= value <= 500):
            raise ValueError(f"{key} must be between 0.05 and 500 metres")
        given[key] = value
    floors = spec.get("floors")
    floors = int(floors) if floors not in (None, "") else None
    if floors is not None and not (1 <= floors <= 200):
        raise ValueError("Floors must be between 1 and 200")
    # System chooses realistic proportions itself; a size the user
    # voluntarily stated scales the whole model, nothing is asked.
    ratios = [given[k] / dflt for k, dflt in
              (("width", dw), ("depth", dd), ("height", dh)) if k in given]
    scale = sorted(ratios)[len(ratios) // 2] if ratios else 1.0
    overall = spec.get("scale")
    overall = float(overall) if overall not in (None, "") else 1.0
    overall = max(0.3, min(3.0, overall))
    w = given.get("width", dw * scale) * overall
    d = given.get("depth", dd * scale) * overall
    h = given.get("height", dh * scale) * overall
    user_stated = bool(given or floors)
    if kind == "building":
        if floors and "height" not in given:
            h = floors * 3.1
        floors = floors or max(2, round(h / 3.1))
    seed = spec.get("seed")
    seed = int(seed) if seed not in (None, "") else random.randrange(1 << 30)
    rng = random.Random(seed)
    accent = _colour(spec.get("color"))
    m = Mesh()
    if kind in BUILDERS:
        notes = BUILDERS[kind](m, w, d, h, floors, rng, accent)
    else:
        notes = _primitive(m, kind, w, d, h, rng, accent)
    with tempfile.TemporaryDirectory() as tmp:
        glb_path, ply_path = Path(tmp) / "model.glb", Path(tmp) / "model.ply"
        verts, faces = write_glb(m, glb_path)
        write_ply(m, ply_path)
        glb_b64 = base64.b64encode(glb_path.read_bytes()).decode()
        ply_b64 = base64.b64encode(ply_path.read_bytes()).decode()
    return {
        "generated_live": True,
        "pre_made": False,
        "detail_level": "advanced",
        "type": kind,
        "seed": seed,
        "dimensions_source": ("your stated size, proportions completed "
                              "by TwinEarth.ai" if user_stated else
                              "realistic proportions chosen by TwinEarth.ai"),
        "input": {"type": kind, "width_m": round(w, 2),
                  "depth_m": round(d, 2), "height_m": round(h, 2),
                  "floors": floors,
                  "color": spec.get("color") or "natural materials"},
        "vertices": verts, "faces": faces,
        "footprint_m2": round(w * d, 2),
        "bounding_volume_m3": round(w * d * h, 2),
        "notes": notes,
        "glb_b64": glb_b64, "ply_b64": ply_b64,
        "filename": f"twinearth-{kind}-advanced",
        "honesty": "Detailed model generated just now on this website. "
                   "TwinEarth.ai chose realistic proportions itself; you "
                   "were not asked for any dimension. It is a generated "
                   "model, not a measured scan of a real place. Your "
                   "photo or map place models the real object or place.",
    }
