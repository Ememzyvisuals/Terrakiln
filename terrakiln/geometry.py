"""Pure numpy geometry kernel.

Turns layout.json into mesh buffers (per chunk, per material) that any engine or
Blender can load. No Blender code lives here, so this part stays MIT.

Axes: x east, y north, z up, metres. Blender uses the same axes; the glTF
exporter turns them into y up.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

# ------------------------------------------------------------------ colours
def rgb(h: str):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] + [1.0], dtype=np.float32)


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float32).copy()
    c[..., :3] = np.where(c[..., :3] <= 0.04045, c[..., :3] / 12.92, ((c[..., :3] + 0.055) / 1.055) ** 2.4)
    return c


WHITE = rgb("#ffffff")
IRON = rgb("#2b2c2e")
GLASS_TINT = rgb("#ffffff")  # kept for photo walls
GLASS_TINTS = ["#26313a", "#2d3a40", "#33302c", "#1f2a33", "#3a3f44"]  # dark glass, some with curtains
LOUVRE_TINTS = ["#6b7880", "#5f6d75", "#7a8087", "#58646b"]
ROOF_TINTS = ["#b9b4aa", "#a9a398", "#9c968c", "#c2bcb1", "#8f8a82", "#a69f93", "#9a8f80"]
INTERIOR = rgb("#26221e")
# aluminium sliding windows as seen on Lagos streets: silver, bronze, white, dark brown
FRAME_TINTS = ["#b8bcc0", "#b8bcc0", "#6a4a32", "#e6e4de", "#3b2b21"]
FLATS_W = {"W": 2.3, "V": 1.55, "B": 3.4}
LOUVRE_TIMBER = ["#e6d6b4", "#dfcba4", "#ece0c6", "#d6c29a", "#efe7d8"]
CURTAIN_TINTS = ["#c9b48a", "#8a2f35", "#e8e0d0", "#3f5f8a", "#d9c25a", "#7a8f5a"]
ROOF_RUST = {"rusty": "zinc_rust", "galvanised": "zinc_galv"}
# what Lagos residential walls are actually painted: creams, beiges and tans, now and then a pale
# green, grey or blue; the lower storey a darker tan that hides the red-earth splash
REAL_WALLS = ["#efe2c8", "#ead8b8", "#e4cfac", "#f0d9bd", "#e8c9a6", "#e6d5b2", "#f1ebdf", "#f2e2c4",
              "#ecdcaa", "#e2c79c", "#e9d3bd", "#d8bf98"]
REAL_TRIMS = ["#f4f0e7", "#efe7d6", "#c4a47c", "#b28f6b", "#e9e1cf"]
FLATS_ROOFS = ["#6e4a36", "#7a5038", "#5f4636", "#8a5a3c", "#6b5244", "rusty"]

# Shared building parts. Close up, every window carries the same few pieces: an aluminium frame,
# burglar bars, glass louvre blades. Each distinct piece (its size to the centimetre, its colours)
# is built once as a part and every window that uses it places a copy, the way one model of an
# AC unit stands on a thousand walls. Over a district that is a few hundred parts for tens of
# thousands of windows, and engines draw each part as one instanced mesh.
PARTS: dict[str, "Buf"] = {}
LODS = 4  # levels of detail written per chunk: 0 full, 1 simple, 2 plain, 3 blocks


def real_palette(s, wall, trim, band, flats):
    """Muted wall colours for ordinary buildings, picked from the building's own seed so a street
    keeps its mix from build to build. Shop buildings keep their paint, a little sun-faded."""
    r = np.random.default_rng(int(s.get("seed", 1)) + 99991)
    if s.get("ground_floor") == "shops":
        w = wall.copy()
        w[:3] = w[:3] * 0.62 + rgb("#d9c7a6")[:3] * 0.38
        return w, trim, band
    if r.random() < 0.85 or flats:
        wall = rgb(REAL_WALLS[int(r.integers(len(REAL_WALLS)))])
        trim = rgb(REAL_TRIMS[int(r.integers(len(REAL_TRIMS)))])
        low = wall.copy()
        low[:3] = low[:3] * 0.72 + np.array([0.36, 0.27, 0.19]) * 0.28
        band = low
    return wall, trim, band


class Buf:
    """Mesh buffers keyed by material."""

    def __init__(self):
        self.v = defaultdict(list)
        self.uv = defaultdict(list)
        self.c = defaultdict(list)
        self.t = defaultdict(list)
        self.g = defaultdict(list)  # which building each vertex belongs to (index + 1, 0 = street)
        self.n = defaultdict(int)
        self.tag = 0
        self.remap = {}  # one building's own wall texture (a region pack's brownstone, say)

    def add(self, mat, verts, uvs, cols, tris):
        mat = self.remap.get(mat, mat)
        verts = np.asarray(verts, dtype=np.float32)
        k = self.n[mat]
        self.v[mat].append(verts)
        self.uv[mat].append(np.asarray(uvs, dtype=np.float32))
        cols = np.asarray(cols, dtype=np.float32)
        if cols.ndim == 1:
            cols = np.repeat(cols[None, :], len(verts), axis=0)
        self.c[mat].append(cols)
        self.t[mat].append(np.asarray(tris, dtype=np.int32) + k)
        self.g[mat].append(np.full(len(verts), self.tag, np.int32))
        self.n[mat] += len(verts)

    def quad(self, mat, p0, p1, p2, p3, uv, col):
        """p0..p3 counter-clockwise seen from the front."""
        self.add(mat, [p0, p1, p2, p3], uv, col, [[0, 1, 2], [0, 2, 3]])

    def merge(self, other: "Buf"):
        for m in other.v:
            for a, b, c, d, g in zip(other.v[m], other.uv[m], other.c[m], other.t[m], other.g[m]):
                k = self.n[m]
                self.v[m].append(a); self.uv[m].append(b); self.c[m].append(c)
                self.g[m].append(np.full(len(a), self.tag, np.int32) if self.tag else g)
                self.t[m].append(d - d.min() + k if len(d) else d)
                self.n[m] += len(a)

    def arrays(self):
        out = {}
        for m in self.v:
            if self.n[m] == 0:
                continue
            out[m] = {"v": np.concatenate(self.v[m]), "uv": np.concatenate(self.uv[m]),
                      "c": srgb_to_lin(np.concatenate(self.c[m])), "t": np.concatenate(self.t[m]),
                      "g": np.concatenate(self.g[m])}
        return out

    def tri_count(self):
        return sum(sum(len(t) for t in ts) for ts in self.t.values())


# ------------------------------------------------------------------ primitives
def box_oriented(buf, mat, centre, size, heading, col, uvscale=1.0, faces=("all",)):
    """Axis box rotated by heading around z. size=(sx, sy, sz); centre z is the bottom."""
    cx, cy, cz = centre
    sx, sy, sz = size
    c, s = math.cos(heading), math.sin(heading)
    corners = []
    for dz in (0, sz):
        for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)):
            corners.append((cx + dx * c - dy * s, cy + dx * s + dy * c, cz + dz))
    P = np.array(corners)
    faces_idx = [(0, 1, 5, 4, sx), (1, 2, 6, 5, sy), (2, 3, 7, 6, sx), (3, 0, 4, 7, sy), (4, 5, 6, 7, sx)]
    if "bottom" in faces:
        faces_idx.append((3, 2, 1, 0, sx))
    for a, b, cc, d, w in faces_idx:
        h = sz if d != 7 or a != 4 else sy
        buf.quad(mat, P[a], P[b], P[cc], P[d],
                 [[0, 0], [w / uvscale, 0], [w / uvscale, h / uvscale], [0, h / uvscale]], col)


def strip_between(buf, mat, a, b, z0, z1, n, out, col, uvscale=3.0, u0=0.0):
    """Wall quad from a to b (2D) between heights z0, z1 pushed out along normal by `out`."""
    a3 = np.array([a[0] + n[0] * out, a[1] + n[1] * out])
    b3 = np.array([b[0] + n[0] * out, b[1] + n[1] * out])
    L = float(np.hypot(*(b - a)))
    if L < 1e-4 or z1 - z0 < 1e-4:
        return
    buf.quad(mat, (*a3, z0), (*b3, z0), (*b3, z1), (*a3, z1),
             [[u0 / uvscale, z0 / uvscale], [(u0 + L) / uvscale, z0 / uvscale],
              [(u0 + L) / uvscale, z1 / uvscale], [u0 / uvscale, z1 / uvscale]], col)


def _spheres(parts):
    """Find balls the map drew as stacks of round discs sharing one centre. Returns
    (x, y, z_centre, R) per ball; the indices of the parts each ball replaces go in last_members."""
    _spheres.last_members = []
    rnd = []
    for k, p in enumerate(parts):
        poly = Polygon(p["footprint"])
        if poly.area < 5 or p["height"] is None:
            continue
        if 4 * math.pi * poly.area / max(poly.length, 1e-6) ** 2 < 0.85:
            continue
        c = poly.centroid
        rnd.append((k, c.x, c.y, math.sqrt(poly.area / math.pi), float(p["min_height"]), float(p["height"])))
    out, taken = [], set()
    for k, x, y, r, z0, z1 in sorted(rnd, key=lambda t: -t[3]):
        if k in taken:
            continue
        zc = (z0 + z1) / 2
        mem = [m for m in rnd if m[0] not in taken and math.hypot(m[1] - x, m[2] - y) < max(1.5, 0.15 * r)
               and m[3] <= r * 1.02 and m[4] >= zc - 1.1 * r and m[5] <= zc + 1.1 * r]
        if z0 < 15 or not mem:      # balls float on a shaft; anything on the ground is a building
            continue
        lo, hi = min(m[4] for m in mem), max(m[5] for m in mem)
        ext = hi - lo
        if len(mem) == 1 and any(m[0] != k and math.hypot(m[1] - x, m[2] - y) < r and m[3] >= 0.7 * r
                                 and m[4] <= z1 + 0.5 and m[5] >= z0 - 0.5 for m in rnd):
            continue     # a round storey of a tower, stacked on the next one: not a ball
        if (len(mem) >= 2 and 1.5 * r <= ext <= 2.6 * r) or (len(mem) == 1 and 0.6 * r <= ext <= 2.2 * r):
            R = max(r, ext / 2) if len(mem) >= 2 else min(r, ext / 2 + 2.0)
            out.append((x, y, (lo + hi) / 2, R))
            ids = {m[0] for m in mem}
            taken |= ids
            _spheres.last_members.append(ids)
    return out


def _legs(parts, used):
    """Chains of equal small round slices stepping up and sideways (a TV tower's slanted legs).
    Returns (bottom centre, top centre, radius) per chain and adds their parts to `used`."""
    sl = []
    for k, p in enumerate(parts):
        if k in used or p["height"] is None:
            continue
        poly = Polygon(p["footprint"])
        if poly.area < 3 or poly.area > 120 or 4 * math.pi * poly.area / max(poly.length, 1e-6) ** 2 < 0.9:
            continue
        h = float(p["height"]) - float(p["min_height"])
        r = math.sqrt(poly.area / math.pi)
        if h > 6 * r:
            continue
        c = poly.centroid
        sl.append([k, c.x, c.y, float(p["min_height"]), float(p["height"]), r])
    out = []
    taken = set()
    for s0 in sorted(sl, key=lambda t: t[3]):
        if s0[0] in taken:
            continue
        chain = [s0]
        while True:
            last = chain[-1]
            nxt = [t for t in sl if t[0] not in taken and t[0] != last[0] and t not in chain
                   and abs(t[5] - last[5]) < 0.05 * last[5] and last[3] < t[3] <= last[4] + 0.5
                   and math.hypot(t[1] - last[1], t[2] - last[2]) < 2.0 * last[5]]
            if not nxt:
                break
            chain.append(min(nxt, key=lambda t: t[3]))
        if len(chain) >= 3:
            taken |= {t[0] for t in chain}
            a, b = chain[0], chain[-1]
            out.append(((a[1], a[2], a[3]), (b[1], b[2], b[4]), a[5]))
    used |= taken
    return out


def tube(buf, mat, p0, p1, r, col, segs=16):
    """Round tube from p0 to p1 (3D), open ends."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    L = float(np.linalg.norm(ax))
    if L < 1e-3:
        return
    ax /= L
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    verts, uv, tris = [], [], []
    for j in range(segs + 1):
        t = 2 * math.pi * j / segs
        d = r * (math.cos(t) * e1 + math.sin(t) * e2)
        verts += [tuple(p0 + d), tuple(p1 + d)]
        uv += [(j / segs * 2 * math.pi * r / 3, 0.0), (j / segs * 2 * math.pi * r / 3, L / 3)]
    for j in range(segs):
        a = 2 * j
        tris += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
    buf.add(mat, verts, uv, col, tris)


def curtain_strip(buf, mat, a, b, z0, z1, base, fh, n, u0=0.0):
    """Glass curtain wall from a to b: u counts 1.5 m mullion bays, v counts floors from the base,
    so the material draws the mullion grid, floor spandrels and (at night) lit offices."""
    L = float(np.hypot(*(b - a)))
    if L < 1e-4 or z1 - z0 < 1e-4:
        return
    a3 = np.array([a[0] + n[0] * 0.02, a[1] + n[1] * 0.02])
    b3 = np.array([b[0] + n[0] * 0.02, b[1] + n[1] * 0.02])
    ua, ub = u0 / 1.5, (u0 + L) / 1.5
    va, vb = (z0 - base) / fh, (z1 - base) / fh
    buf.quad(mat, (*a3, z0), (*b3, z0), (*b3, z1), (*a3, z1), [[ua, va], [ub, va], [ub, vb], [ua, vb]],
             WHITE)


def cap_polygon(buf, mat, poly: Polygon, zfun, col, uvscale=4.0, up=True, zoff=0.0):
    """Triangulate a polygon (with holes) and drape it with zfun(x, y)."""
    if poly.is_empty or poly.area < 1e-3:
        return
    rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return
    xy = np.concatenate(rings).astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    try:
        tri = earcut.triangulate_float64(xy, ends).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return
    if len(tri) == 0:
        return
    z = zfun(xy[:, 0], xy[:, 1]) + zoff
    verts = np.column_stack([xy, z])
    uv = xy / uvscale
    # earcut gives clockwise or ccw depending on input; make faces point up
    a, b, c = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
    nz = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    flip = (nz < 0) if up else (nz > 0)
    tri[flip] = tri[flip][:, ::-1]
    buf.add(mat, verts, uv, col, tri)


def flat(z):
    return lambda x, y: np.full(len(x), z, dtype=np.float64)


# ------------------------------------------------------------------ terrain
class TerrainField:
    def __init__(self, layout):
        g = layout.get("terrain_grid")
        self.g = g
        if g:
            self.z = np.asarray(g["z"], dtype=np.float64)
            self.x0, self.y0, self.step = g["x0"], g["y0"], g["step"]

    def __call__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if not self.g:
            return np.zeros_like(x)
        fx = np.clip((x - self.x0) / self.step, 0, self.z.shape[1] - 1.001)
        fy = np.clip((y - self.y0) / self.step, 0, self.z.shape[0] - 1.001)
        ix, iy = fx.astype(int), fy.astype(int)
        tx, ty = fx - ix, fy - iy
        z = self.z
        return ((z[iy, ix] * (1 - tx) + z[iy, ix + 1] * tx) * (1 - ty) +
                (z[iy + 1, ix] * (1 - tx) + z[iy + 1, ix + 1] * tx) * ty)


# ------------------------------------------------------------------ buildings
def _shade(col, f):
    c = col.copy()
    c[:3] *= f
    return c


def _grime(col, z_rel, amount):
    """Darken the wall near the ground: Lagos rain splash and street dust."""
    k = amount * np.clip(1.0 - z_rel / 1.8, 0, 1)
    c = _shade(col, 1.0 - 0.5 * k)
    c[:3] = c[:3] * (1 - 0.35 * k) + np.array([0.42, 0.33, 0.24]) * 0.35 * k  # red earth splash
    return c


SHUTTER_MODELS = {"shutter_door_blue.glb": "#2f5d9e", "shutter_door_maroon.glb": "#7a2630",
                  "shutter_door_green.glb": "#2f6b45", "shutter_door_grey.glb": "#8a8f94"}


# Real 3D shop stock (tools/prepare_shop_stock.py): file -> (width, height, depth) in metres.
# Shelf units stand against the back of an open shop; garments hang down the pillars outside.
# what each shop's sign says it sells, by its stock (rows of signs_color.jpg, tools/make_artwork.py):
# 0 provisions, 1 phones, 2 chemist, 3 POS, 4 hair salon, 5 bukka, 6 electricals, 7 building
# materials, 8 spare parts, 9 fabrics, 10 barber, 11 tailor
SIGN_FOR_STOCK = {"stock_cloth_a.glb": (9, 11), "stock_cloth_b.glb": (9, 11), "stock_cloth_c.glb": (9, 11),
                  "stock_provisions.glb": (0,), "stock_shelf_jars.glb": (0, 2), "stock_shelf_boxes.glb": (0, 2),
                  "stock_shelf_sweets.glb": (0,)}
CLOTH_STOCK = ("stock_cloth_a.glb", "stock_cloth_b.glb", "stock_cloth_c.glb")
SIGN_COUNT = 12
SHOP_WALL = rgb("#c9c2b4")   # the painted inside of a shop
STOCK = {
    "stock_cloth_a.glb": (1.8, 2.3, 0.58), "stock_cloth_b.glb": (1.8, 2.3, 0.58),
    "stock_cloth_c.glb": (1.5, 2.1, 0.53), "stock_provisions.glb": (1.9, 2.1, 1.14),
    "stock_shelf_jars.glb": (2.03, 1.9, 0.53), "stock_shelf_boxes.glb": (1.58, 2.0, 0.37),
    "stock_shelf_sweets.glb": (1.56, 1.75, 1.04),
    "hang_garments_a.glb": (0.62, 1.52, 0.17), "hang_garments_b.glb": (0.63, 1.52, 0.17),
    "hang_garments_c.glb": (0.6, 0.78, 0.15),
}
STOCK_SETS = {   # by a pack's photo_regions: what its shops sell
    "lagos": {"back": ["stock_cloth_a.glb", "stock_cloth_b.glb", "stock_cloth_c.glb", "stock_provisions.glb",
                       "stock_shelf_jars.glb"],
              "hang": ["hang_garments_a.glb", "hang_garments_b.glb", "hang_garments_c.glb"]},
    "shelves": {"back": ["stock_shelf_jars.glb", "stock_shelf_boxes.glb", "stock_shelf_sweets.glb",
                         "stock_provisions.glb", "stock_cloth_c.glb"], "hang": []},
}


def shop_stock(regions) -> dict:
    out = {"back": [], "hang": []}
    for r in regions or []:
        for k in out:
            out[k] += [f for f in STOCK_SETS.get(r, {}).get(k, []) if f not in out[k]]
    return out


def shutter_model(hexstr: str) -> str:
    """The shutter door model whose paint is closest to the recipe's shutter colour."""
    c = np.array(rgb(hexstr)[:3])
    return min(SHUTTER_MODELS, key=lambda f: float(np.sum((np.array(rgb(SHUTTER_MODELS[f])[:3]) - c) ** 2)))


# roof kinds beyond the pack's zinc roofs, from the map's roof:shape tag
SHAPED_ROOFS = ("pyramid", "cone", "dome", "onion", "round", "gambrel", "mansard", "half_hipped")
RECT_ROOFS = ("hipped_zinc", "gable_zinc", "round", "gambrel", "mansard", "half_hipped")


def _unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else v


def _inradius(poly: Polygon) -> float:
    """How far the footprint's most inner point is from its edge (the widest circle that fits)."""
    try:
        from shapely import maximum_inscribed_circle
        return float(maximum_inscribed_circle(poly).length)
    except Exception:
        return float(poly.centroid.distance(poly.exterior))


class BuildingMaker:
    def __init__(self, layout, neighbours_tree, footprints, detail=0):
        self.layout = layout
        self.tree = neighbours_tree
        self.footprints = footprints
        self.detail = detail  # 0 full, 1 simple (LOD1)
        self.tank_spots = []
        self.kit_spots = []  # wall and street pieces from the style pack (LOD0 only)
        self.hero = False
        self.facades = []  # photo facade variants (facades.prepare)
        self.goods = {"back": [], "hang": []}  # 3D shop stock models (STOCK)
        self.campus = None  # campus grounds, where blocks take campus facades
        self.facade_on = False
        self.rules = layout.get("street_rules") or {}

    def party_wall(self, a, b, n, self_idx):
        mid = Point((a[0] + b[0]) / 2 + n[0] * 0.9, (a[1] + b[1]) / 2 + n[1] * 0.9)
        for j in self.tree.query(mid):
            if j != self_idx and self.footprints[j].contains(mid):
                return True
        return False

    def make(self, b, idx, buf: Buf, photo_tex=None):
        lm = b.get("landmark") or {}
        if lm.get("mode") == "model":
            return  # the landmark's own model stands here
        from .landmark_shapes import BODYLESS
        shp = lm.get("shape") or {}
        if not (lm.get("mode") == "shape" and (shp.get("kit") in BODYLESS or shp.get("round_podium"))):
            wt = self.rules.get("wall_textures")
            if wt and not lm:
                # a region with more than one walling: pick by weight, own rng
                wr = np.random.default_rng(int(b["style"].get("seed", 1)) + 3344557)
                names, wts = zip(*wt)
                pick = names[int(wr.choice(len(names), p=np.asarray(wts) / sum(wts)))]
                if pick != "plaster":
                    buf.remap = {"plaster": pick}
            # the map says what the wall is made of (brick, stone, wood...): use the family's wall of
            # that kind when it has one
            fm = (self.rules.get("facade_materials") or {}).get(b["style"].get("wall_material"))
            if fm and not lm:
                buf.remap = {} if fm == "plaster" else {"plaster": fm}
            try:
                if b.get("parts") and not lm:
                    self._make_parts(b, idx, buf, photo_tex)
                else:
                    self._make(b, idx, buf, photo_tex)
            finally:
                buf.remap = {}
        if (b.get("landmark") or {}).get("mode") == "shape":
            from .landmark_shapes import add_features
            add_features(buf, b, self.detail)

    def _make_parts(self, b, idx, buf: Buf, photo_tex=None):
        """A building the map draws in 3D parts (a skyscraper's setbacks, a TV tower's spheres
        and shaft, a dome on a hall): each part is built as its own block, standing from its
        min_height to its height, so the tower keeps its real silhouette."""
        s = b["style"]
        base = float(b["base_z"])
        parts = b["parts"]
        floors = max(1, int(b["floors"]))
        parent_h = float(b["height"]) if b.get("height") else \
            float(s["ground_height"]) + (floors - 1) * float(s["floor_height"])
        outline = Polygon(b["footprint"])
        ground = unary_union([Polygon(p["footprint"]) for p in parts if p["min_height"] < 0.5] or [Polygon()])
        body_h = 0.0
        if ground.intersection(outline).area < 0.6 * outline.area:
            # the parts sit on a body the map draws only as the building's outline: build that
            # body up to where the raised parts start
            raised = [p["min_height"] for p in parts if p["min_height"] >= 0.5]
            body_h = min([parent_h] + [m for m in raised if m >= 3.0])
            pb = dict(b, parts=None, height=body_h, floors=max(1, int(round(body_h / 3.4))))
            self._make(pb, idx, buf, photo_tex)   # the podium: decided on its own height
        fronts_src = [(np.asarray(b["footprint"][i]), np.asarray(b["footprint"][(i + 1) % len(b["footprint"])]))
                      for i, f in enumerate(b["fronts"]) if f]
        # one decision for the whole tower: glass curtain wall or not, and which glass
        cw = self.rules.get("curtain_wall") or {}
        # a part the map gives floors but no height: about 3.5 m a floor in an office tower
        for p in parts:
            if not p["height"] and p.get("floors"):
                p["height"] = round(p["min_height"] + 3.6 + (int(p["floors"]) - 1) * 3.5, 1)
        tall = max([parent_h] + [float(p["height"] or 0) for p in parts])
        crng = np.random.default_rng(int(s.get("seed", 1)) + 6007)
        cur_on = bool(cw) and tall >= cw.get("min_height", 60) and (crng.random() < cw.get("chance", 0.8)
                                                                  or tall >= cw.get("always_above", 150))
        tints = cw.get("tints", ["blue", "silver", "green", "dark"])
        cur_tint = tints[int(crng.integers(len(tints)))]
        # spheres: the map slices a ball into stacked round discs (a TV tower's pearls); put
        # the ball back together and draw it round
        used = set()
        for (cx, cy, zc, R) in _spheres(parts):
            used |= _spheres.last_members.pop(0)
            from .landmark_shapes import lathe
            prof = [(R * math.sin(math.pi * i / 16), base + zc - R * math.cos(math.pi * i / 16)) for i in range(17)]
            lathe(buf, f"curtain_{self.rules.get('sphere_tint', 'silver')}_g", cx, cy, prof, WHITE, segs=48, uvs=1.5)
        # slanted legs: the map stacks short round slices, each a little further in; draw one tube
        for (p0, p1, r) in _legs(parts, used):
            tube(buf, "concrete", (p0[0], p0[1], base + p0[2]), (p1[0], p1[1], base + p1[2]), r, rgb("#d9d6d0"))
        for k, p in enumerate(parts):
            if k in used:
                continue
            mh = p["min_height"]
            h = p["height"] or parent_h
            if h - mh < 1.0 or (mh < 0.5 and h <= body_h + 0.5):
                continue
            ext = p["footprint"]
            poly = Polygon(ext)
            st = dict(s)
            st["seed"] = int(s.get("seed", 1)) + 7 * k
            fr = []
            for i in range(len(ext)):
                m = (np.asarray(ext[i]) + np.asarray(ext[(i + 1) % len(ext)])) / 2
                fr.append(mh < 0.5 and any(LineString([a, c]).distance(Point(m)) < 1.5 for a, c in fronts_src))
            if mh >= 0.5:
                st["ground_floor"] = "upper"
                st["ground_height"] = st["floor_height"]
                st["balconies"] = "none"
            this_cur = cur_on
            if poly.area < 40 and h - mh > 20:
                st["window_style"] = "none"   # a mast or a lift shaft, not a floor of rooms
                this_cur = False
            circ = 4 * math.pi * poly.area / max(poly.length, 1e-6) ** 2
            if circ > 0.9 and poly.area < 150 and h - mh > 3 * 2 * math.sqrt(poly.area / math.pi):
                st["window_style"] = "none"   # a round concrete leg or shaft
                st["wall_color"] = "#d9d6d0"
                st["keep_wall"] = True
                this_cur = False
            top_h = h - mh
            dome_r = 0.0
            if p["roof"] == "dome":
                mrr = poly.minimum_rotated_rectangle.exterior.coords
                side = min(math.dist(mrr[0], mrr[1]), math.dist(mrr[1], mrr[2]))
                dome_r = min(math.sqrt(poly.area / math.pi), side / 2)
                top_h = max(1.0, top_h - dome_r)
                st["roof"] = "flat"
            elif p["roof"]:
                st["roof"] = p["roof"]
            elif mh >= 0.5 or s["roof"] not in ("flat_parapet", "flat"):
                st["roof"] = "flat_parapet"
            fl = p["floors"] or max(1, int(round(top_h / 3.6)))
            fl = max(1, min(int(fl), int(top_h / 2.6)))   # a mast tagged 150 floors is still 62 m
            pb = dict(b, parts=None, footprint=ext, base_z=base + mh, height=top_h, floors=fl, fronts=fr,
                      style=st, is_part=True, ground_z=base, curtain_on=this_cur, curtain_tint=cur_tint)
            self._make(pb, idx, buf, None)
            if dome_r > 0:
                from .landmark_shapes import dome
                c = poly.centroid
                rc = str(s.get("roof_color") or "")
                col = rgb(s.get("sat_roof") or (rc if rc.startswith("#") else None) or "#9aa3a8")
                dome(buf, c.x, c.y, base + mh + top_h, dome_r, col, finial="none")

    def _make(self, b, idx, buf: Buf, photo_tex=None):
        s = b["style"]
        self.hero = bool(b.get("recipe") or b.get("landmark"))
        rng = np.random.default_rng(s.get("seed", 1))
        # the walk-up block of flats that fills Lagos streets (see _flats_front); its own rng
        frng2 = np.random.default_rng(s.get("seed", 1) + 271828)
        self.flats = is_flats(b)
        frng2.random()  # is_flats drew this one; keep the carport draw where it was
        cp = frng2.random() < 0.55
        self.carport = self.flats and bool(s.get("carport", cp))   # a hand edit can say yes or no
        self.flats_rng = frng2
        self.eave_oh = 0.95 if self.flats else 0.45
        self.krng = np.random.default_rng(s.get("seed", 1) + 7919)  # kit draws keep the layout's own rng untouched
        self.win_tint = {"glass": rgb(GLASS_TINTS[int(rng.integers(len(GLASS_TINTS)))]),
                         "louvre": rgb(LOUVRE_TINTS[int(rng.integers(len(LOUVRE_TINTS)))])}
        self.roof_tint = rgb(ROOF_TINTS[int(rng.integers(len(ROOF_TINTS)))])
        self.frng = np.random.default_rng(s.get("seed", 1) + 104729)  # window frames and curtains
        self.frame_col = rgb(FRAME_TINTS[int(self.frng.integers(len(FRAME_TINTS)))])
        # office glass and landmark towers have blinds, not coloured curtains
        self.curtains = bool(s.get("curtains", s.get("window_style") != "glass"))
        if self.rules.get("curtains") is False and not self.hero:
            self.curtains = False  # Gulf flats show pale blinds, not Lagos' coloured curtains
        # night: which windows have light behind them. Whole buildings sit dark when the power is
        # out and there is no generator; the rest show a share of rooms lit, mostly by white LED and
        # fluorescent tubes, some by warm bulbs. Its own rng so the daytime look does not move.
        self.lrng = np.random.default_rng(s.get("seed", 1) + 15485863)
        nr = self.rules.get("night") or {}   # each country lights up its own way (pack street_rules.night)
        self.lit_frac = float(self.lrng.choice(nr.get("lit_fracs", [0.0, 0.15, 0.25, 0.35, 0.5, 0.65])))
        self.lit_warm = float(self.lrng.uniform(*nr.get("lit_warm", [0.35, 0.8])))
        ext = np.asarray(b["footprint"], dtype=np.float64)
        n_e = len(ext)
        base = float(b["base_z"])
        z0 = base - 0.5
        gh = float(s["ground_height"])
        fh = float(s["floor_height"])
        floors = max(1, int(b["floors"]))
        if b.get("height") and not b.get("recipe"):
            floors = max(1, min(floors, int(float(b["height"]) / 2.6)))   # the height wins over a bad floor count
            fh = max(2.6, (float(b["height"]) - gh) / max(floors - 1, 1)) if floors > 1 else fh
            if floors == 1:
                gh = max(2.6, float(b["height"]))
        top = base + gh + (floors - 1) * fh
        wall = rgb(s["wall_color"])
        trim = rgb(s["trim_color"])
        band = rgb(s["base_color"])
        if not self.hero and s.get("real_palette", True) and not s.get("keep_wall"):
            wall, trim, band = real_palette(s, wall, trim, band, self.flats)
        grime = float(s.get("grime", 0.3))
        roof = s["roof"]
        fronts = list(b["fronts"])
        # recipe bearing picks the photographed side as the main front
        main_front = None
        if isinstance(s.get("front"), (int, float)):
            want = math.radians(float(s["front"]))
            best = None
            for i in range(n_e):
                a, c = ext[i], ext[(i + 1) % n_e]
                d = c - a
                nrm = np.array([d[1], -d[0]]) / (np.hypot(*d) + 1e-9)
                bearing = math.atan2(nrm[0], nrm[1])
                diff = abs((bearing - want + math.pi) % (2 * math.pi) - math.pi)
                score = diff - 0.02 * np.hypot(*d)
                if best is None or score < best[0]:
                    best = (score, i)
            main_front = best[1]
            fronts[main_front] = True
        elif any(fronts):
            lens = [np.hypot(*(ext[(i + 1) % n_e] - ext[i])) if fronts[i] else 0 for i in range(n_e)]
            main_front = int(np.argmax(lens))

        simple = self.detail >= 1
        if self.detail >= 3 and not self.hero:
            self._block(b, idx, buf, ext, base, z0, gh, fh, floors, top, s, wall, band, fronts, main_front)
            return
        # office and hotel towers in modern business districts (Lujiazui, Dubai Marina, Midtown) are
        # sheets of glass on a grid of mullions, not punched windows in plaster (pack rule curtain_wall)
        cw = self.rules.get("curtain_wall") or {}
        self.curtain = None
        tall = top - float(b.get("ground_z", base))
        if b.get("is_part"):
            on, tint = b.get("curtain_on"), b.get("curtain_tint")
        else:
            crng = np.random.default_rng(s.get("seed", 1) + 6007)
            on = bool(cw) and tall >= cw.get("min_height", 60) and (crng.random() < cw.get("chance", 0.8)
                                                                    or tall >= cw.get("always_above", 150))
            tints = cw.get("tints", ["blue", "silver", "green", "dark"])
            tint = tints[int(crng.integers(len(tints)))]
        if on and not self.hero and photo_tex is None:
            self.curtain = f"curtain_{tint}_{min(4, int(self.lit_frac * 5))}"
        # a real photo of a Lagos block on the walls, when the facade library has one
        fac = None
        self.facade_on = False
        # only a building whose facade photo was pinned by hand keeps one: a photo laid flat on a
        # wall fakes the depth of balconies, sills and frames, so every other wall is built for real
        kind = self._facade_kind(b, s, floors) if (self.facades and photo_tex is None and s.get("facade")) else None
        if kind:
            prng = np.random.default_rng(s.get("seed", 1) + 999331)
            pinned = [f for f in self.facades if s.get("facade") and f.get("name") == s["facade"]]
            for k in (kind, *FACADE_FALLBACK.get(kind, ())):
                cands = pinned or [f for f in self.facades if k in f.get("kind", ["flats"])]
                if cands:
                    names = sorted({f["name"] for f in cands})
                    if len(names) > 1:  # a photo first, then one of its colourings
                        nm = names[int(prng.integers(len(names)))]
                        cands = [f for f in cands if f["name"] == nm]
                    fac = dict(cands[int(prng.integers(len(cands)))])
                    fac["mirror"] = bool(prng.random() < 0.5)
                    self.facade_on = True
                    break
        shop_ground = fac is not None and s.get("ground_floor") == "shops"
        self.drng = np.random.default_rng(s.get("seed", 1) + 3571)  # dirt, signs and adverts
        u_run = float(self.drng.uniform(0, 40))
        for i in range(n_e):
            a, c = ext[i], ext[(i + 1) % n_e]
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            u = d / L
            nrm = np.array([u[1], -u[0]])  # outward for ccw polygon
            is_front = fronts[i]
            party = (not is_front) and self.party_wall(a, c, nrm, idx)
            photo_here = photo_tex is not None and i == main_front
            if self.curtain and L >= 1.0:
                if party:
                    strip_between(buf, "plaster", a, c, z0, top, nrm, 0, rgb("#8d9196"), u0=u_run)
                else:
                    curtain_strip(buf, self.curtain, a, c, z0, top, base, fh, nrm, u_run)
                u_run += L
                continue
            if fac is not None and not party and L >= 1.6:
                self._facade_wall(buf, a, c, u, nrm, L, z0, base, gh, fh, floors, fac,
                                  front=(is_front or L >= min(0.75 * fac["width_m"], 6.0)),
                                  skip_ground=shop_ground and is_front)
                if shop_ground and is_front:
                    if simple:
                        strip_between(buf, "plaster", a, c, z0, base + gh, nrm, 0, band, u0=u_run)
                        strip_between(buf, "shutter", a + u * 0.3, c - u * 0.3, base + 0.05, base + 2.7, nrm, 0.01,
                                      rgb(s["shutter_color"]), uvscale=2.0)
                    else:
                        bays = s.get("shop_bays") if (i == main_front and s.get("shop_bays")) else None
                        self._shops(buf, a, c, u, nrm, z0, base, gh, base, s, wall, band, trim, grime, u_run, L,
                                    rng, bays)
                u_run += L
                continue
            if simple:
                self._facade_far(buf, a, c, u, nrm, L, z0, base, gh, fh, floors, top, s, wall, band,
                                 is_front, party, i, main_front, u_run)
                u_run += L
                continue
            if photo_here:
                self._photo_wall(buf, a, c, nrm, z0, base, top, b, photo_tex)
                u_run += L
                continue
            if self.flats and i == main_front and 5.5 <= L <= 34:
                self._flats_front(buf, a, c, u, nrm, L, z0, base, gh, fh, floors, top, s, wall, band, trim,
                                  grime, u_run)
                self._dirt(buf, a, u, nrm, L, base, top, True, False)
                u_run += L
                continue
            # a painted advert on a blank side wall (Lagos sells wall space to brands)
            ad_here = (not is_front and not party and L >= 5.5 and floors >= 2 and not self.hero
                       and self.drng.random() < 0.22 and s.get("wall_ads", True))
            for f in range(floors):
                fz = base + (0 if f == 0 else gh + (f - 1) * fh)
                h = gh if f == 0 else fh
                zb = z0 if f == 0 else fz
                if party or L < 1.6 or ad_here:
                    self._plain(buf, a, c, nrm, zb, fz + h, base, wall, band, grime, u_run)
                    continue
                if f == 0 and s["ground_floor"] == "shops" and is_front:
                    bays = s.get("shop_bays") if (i == main_front and s.get("shop_bays")) else None
                    self._shops(buf, a, c, u, nrm, zb, fz, h, base, s, wall, band, trim, grime, u_run, L, rng, bays)
                    continue
                if f == 0 and s["ground_floor"] == "garage" and is_front:
                    self._garage(buf, a, c, u, nrm, zb, fz, h, base, s, wall, band, trim, grime, u_run, L)
                    continue
                style = s["window_style"]
                if (f == 0 and s["ground_floor"] == "plain") or style == "none":
                    self._plain(buf, a, c, nrm, zb, fz + h, base, wall, band, grime, u_run)
                    continue
                if is_front and i == main_front and s.get("windows_per_floor"):
                    nb = int(s["windows_per_floor"])
                else:
                    nb = max(1, int(round(L / 3.1)))
                    if not is_front:
                        nb = max(1, int(round(L / 4.5)))
                        if L < 3.0:
                            nb = 0
                if nb == 0:
                    self._plain(buf, a, c, nrm, zb, fz + h, base, wall, band, grime, u_run)
                    continue
                self._windows(buf, a, c, u, nrm, zb, fz, h, base, nb, style, wall, band, trim, grime, u_run, L, f)
            if not party and L >= 1.6:
                shopfront = is_front and s["ground_floor"] == "shops"
                windows = not ad_here and s["window_style"] != "none"
                self._dirt(buf, a, u, nrm, L, base, top, windows, shopfront)
                if ad_here:
                    self._wall_ad(buf, a, u, nrm, L, base + gh + 0.5, top - 0.4)
            # floor bands on fronts: thin cornice at each upper floor line
            if is_front and L > 2 and not party:
                for f in range(1, floors):
                    fz = base + gh + (f - 1) * fh
                    self._ledge(buf, a, c, u, nrm, fz - 0.09, 0.18, 0.09, trim)
                if s["balconies"] != "none" and floors >= 2 and i == main_front and L > 4:
                    fl = range(1, floors) if s["balconies"] == "every_floor" else [floors - 1]
                    for f in fl:
                        fz = base + gh + (f - 1) * fh
                        self._balcony(buf, a, c, u, nrm, fz, L, trim, wall)
            u_run += L

        # ------------------------------------------------ roofs
        poly = Polygon(ext)
        roof_col = s.get("roof_color", "rusty")
        if self.flats and floors <= 4 and roof in ("flat_parapet", "flat", "shed_zinc", "gable_zinc", "hipped_zinc"):
            roof = "hipped_zinc"
            roof_col = FLATS_ROOFS[int(self.flats_rng.integers(len(FLATS_ROOFS)))]
        zmat = ROOF_RUST.get(roof_col, "zinc_galv")
        ztint = WHITE if roof_col in ROOF_RUST else rgb(roof_col)
        sat = s.get("sat_roof")
        means = self.rules.get("roof_finish_means") or {}
        if sat:
            # the roof's real colour from the satellite photo: take the family's roof finish nearest
            # to it and tint that finish the rest of the way (photo colours run dark and hazy, so
            # the tint is kept within reason)
            sc = rgb(sat)[:3]
            fin = {k: rgb(v)[:3] for k, v in means.items() if k in ("zinc_galv", "zinc_rust")}
            if fin:
                zmat = min(fin, key=lambda k: float(np.sum((fin[k] - sc) ** 2)))
                t = np.clip(sc / np.maximum(fin[zmat], 0.03), 0.55, 1.6)
                ztint = np.array([*(t / max(1.0, t.max() / 1.35)), 1.0])
            self.roof_tint = np.array([*np.clip(sc * 1.25 + 0.04, 0.12, 0.95), 1.0])
        n_tanks0 = len(self.tank_spots)
        if roof in RECT_ROOFS and poly.area / max(poly.minimum_rotated_rectangle.area, 1e-6) < 0.82:
            from .roofs import rect_parts
            parts = rect_parts(poly)
            if not parts:
                roof = "flat_parapet"  # no clean pitched roof fits this footprint
            elif roof not in ("hipped_zinc", "gable_zinc"):
                roof = "hipped_zinc"   # an L or T house: cross-hipped over its parts
        if roof == "flat_parapet" or self.detail >= 1 and roof == "flat_parapet":
            self._flat_roof(buf, poly, ext, top, wall, trim, b, simple)
        else:
            rmat = {"tile": "roof_tiles", "slate": "roof_slate"}.get(s.get("roof_material") or "")
            if rmat:   # the map says what the roof is made of
                zmat, ztint = rmat, (rgb(s["roof_color"]) if str(s.get("roof_color") or "").startswith("#") else WHITE)
            if roof in ("hipped_zinc", "gable_zinc", "shed_zinc") and not (s.get("roof_height") or s.get("roof_dir") is not None
                                                                          or s.get("roof_across")):
                self._pitched(buf, poly, top, roof, zmat, ztint, wall, b)
            elif roof in SHAPED_ROOFS or roof in ("hipped_zinc", "gable_zinc", "shed_zinc"):
                self._shaped_roof(buf, poly, top, roof, zmat, ztint, wall, b)
            else:
                cap_polygon(buf, "concrete", poly, flat(top), WHITE)
        # night: towers in rich skylines wear a ring of LED light round their crown
        tc = (self.rules.get("night") or {}).get("tower_crowns")
        if tc and top - float(b.get("ground_z", base)) >= float(tc.get("min_height", 80)):
            cols = tc.get("colors") or ["cool"]
            cm = f"paint_lit_{cols[int(self.lrng.integers(len(cols)))]}"
            for i in range(n_e):
                a, c = ext[i], ext[(i + 1) % n_e]
                d = c - a
                L = float(np.hypot(*d))
                if L < 0.8:
                    continue
                u = d / L
                nrm = np.array([u[1], -u[0]])
                strip_between(buf, cm, a, c, top - 1.1, top - 0.5, nrm, 0.06, rgb("#d9dcdf"))
        if not b.get("landmark") and not b.get("is_part") and self.detail <= 1:
            self._variety(buf, b, ext, poly, base, gh, top, wall, trim, roof, simple, self.tank_spots[n_tanks0:])
        if not simple and not self.hero and main_front is not None and not b.get("landmark") and not b.get("is_part"):
            self._region_front(buf, b, ext, main_front, base, gh, fh, floors, s)

    def _block(self, b, idx, buf, ext, base, z0, gh, fh, floors, top, s, wall, band, fronts, main_front):
        """The farthest look (LOD3): the footprint simplified to its main corners, walls of window
        panels, a flat top in the roof's colour. A whole city at this level costs a few triangles a
        building, so the skyline can reach the horizon."""
        from shapely.geometry.polygon import orient
        poly = Polygon(ext)
        simple = poly.simplify(1.0, preserve_topology=True)
        if simple.is_empty or simple.geom_type != "Polygon" or simple.area < 0.5 * poly.area:
            simple = poly
        simple = orient(simple, 1.0)
        pts = np.asarray(simple.exterior.coords[:-1], dtype=np.float64)
        n = len(pts)
        main_dir = None
        if main_front is not None:
            d = ext[(main_front + 1) % len(ext)] - ext[main_front]
            main_dir = d / (np.hypot(*d) + 1e-9)
        u_run = 0.0
        for i in range(n):
            a, c = pts[i], pts[(i + 1) % n]
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            u = d / L
            nrm = np.array([u[1], -u[0]])
            # this simplified edge is a front where it lies along one of the footprint's fronts
            front = any(fronts[k] and float(np.dot(u, (ext[(k + 1) % len(ext)] - ext[k]) /
                                                     (np.hypot(*(ext[(k + 1) % len(ext)] - ext[k])) + 1e-9))) > 0.97
                        for k in range(len(ext)))
            party = (not front) and self.party_wall(a, c, nrm, idx)
            is_main = main_dir is not None and float(np.dot(u, main_dir)) > 0.97
            self._facade_far(buf, a, c, u, nrm, L, z0, base, gh, fh, floors, top, s, wall, band,
                             front, party, i if not is_main else -1, -1 if not is_main else i, u_run)
            u_run += L
        if s.get("roof") in ("flat_parapet", "flat") and not self.flats:
            # a flat roof: the same concrete deck and tint the near look gives it
            cap_polygon(buf, "concrete", simple, flat(top), self.roof_tint, uvscale=4.0)
            return
        sat = s.get("sat_roof")
        rc = str(s.get("roof_color") or "")
        roof_col = rgb(sat) if sat else (rgb(rc) if rc.startswith("#") else
                                         (rgb("#8a5a3c") if rc == "rusty" else rgb("#9aa0a4")))
        cap_polygon(buf, "concrete", simple, flat(top), roof_col)

    # ----------------------------------------------------- far walls
    def _facade_far(self, buf, a, c, u, nrm, L, z0, base, gh, fh, floors, top, s, wall, band,
                    is_front, party, i, main_front, u_run):
        """A wall seen from afar (LOD1 and beyond): one flat panel per storey band whose material
        draws the windows (facade_*). u counts window bays and v counts floors, both divided by 4
        so a 4 x 4 window atlas tiles across the wall; a shader can take each window's own place in
        the atlas from floor(4 uv) and so give every window its own frame, curtain, light and room.
        The vertex colour is the wall paint, and its alpha the building's share of lit rooms (to
        1/20) with a number of its own below that, so a shader lights the same share of windows at
        night as the near walls do, each building in its own pattern. The window count per floor is the one the near
        wall builds, so nothing jumps when the near and far walls swap."""
        style = s.get("window_style") or "glass"
        if is_front and i == main_front and s.get("windows_per_floor"):
            nb = int(s["windows_per_floor"])
        else:
            nb = max(1, int(round(L / 3.1)))
            if not is_front:
                nb = max(1, int(round(L / 4.5))) if L >= 3.0 else 0
        seed = int(s.get("seed", 1))
        if party or L < 1.6 or style == "none" or nb == 0:
            strip_between(buf, "plaster", a, c, z0, base + 1.0, nrm, 0, band, u0=u_run)
            strip_between(buf, "plaster", a, c, base + 1.0, top, nrm, 0, wall, u0=u_run)
            return
        fam = "louvre" if style.startswith("louvre") else "glass"
        mat = f"facade_{fam}{'_bars' if style.endswith('_bars') else ''}"
        # alpha: the building's share of lit rooms at night, to 1/20 (the same share its near walls
        # light), plus a small number of its own in the last 1/20 so its windows differ
        share = min(0.95, round(float(getattr(self, "lit_frac", 0.25)) * 20) / 20)
        col = np.array([*wall[:3], share + ((seed * 0.6180339887) % 1.0) * 0.049], dtype=np.float32)
        u0 = ((seed * 13 + i * 7) % 61) / 4.0   # where this wall starts in the atlas
        v0 = (seed % 4) / 4.0

        def panel(za, zb, va, vb, m=mat, cc=col):
            buf.add(m, [(*a, za), (*c, za), (*c, zb), (*a, zb)],
                    [[u0, va], [u0 + nb / 4.0, va], [u0 + nb / 4.0, vb], [u0, vb]], cc, [[0, 1, 2], [0, 2, 3]])
            # the panel faces outward: a, c run along the wall counter-clockwise seen from outside

        strip_between(buf, "plaster", a, c, z0, base, nrm, 0, band, u0=u_run)
        gf = s.get("ground_floor")
        if self.detail <= 1 and gf == "shops" and is_front:
            strip_between(buf, "plaster", a, c, base, base + gh, nrm, 0, band, u0=u_run)
            strip_between(buf, "shutter", a + u * 0.3, c - u * 0.3, base + 0.05, base + min(2.7, gh - 0.3), nrm, 0.01,
                          rgb(s["shutter_color"]), uvscale=2.0)
        elif gf in ("plain", "garage") or (gf == "shops" and is_front):
            strip_between(buf, "plaster", a, c, base, base + gh, nrm, 0, band, u0=u_run)
        else:
            panel(base, base + gh, v0 - 0.25, v0)
        if floors > 1:
            panel(base + gh, top, v0, v0 + (floors - 1) / 4.0)

    # ----------------------------------------------------- regional fronts
    def _region_front(self, buf, b, ext, i, base, gh, fh, floors, s):
        """What a region adds to the street front of a house, switched on by the pack's
        street_rules: New York's iron fire escapes on walk-ups and the brownstone stoop.
        Its own rng, so the Lagos blocks draw the same numbers as before."""
        fe, st = self.rules.get("fire_escapes"), self.rules.get("stoops")
        if not fe and not st:
            return
        rr = np.random.default_rng(s.get("seed", 1) + 8675309)
        n_e = len(ext)
        a, c = ext[i], ext[(i + 1) % n_e]
        d = c - a
        L = float(np.hypot(*d))
        if L < 4.0:
            return
        u = d / L
        nrm = np.array([u[1], -u[0]])
        heading = math.atan2(nrm[1], nrm[0])
        shops = s.get("ground_floor") == "shops"
        area = Polygon(ext).area
        if fe and floors >= int(fe.get("min_floors", 4)) and L >= 6.5 and rr.random() < fe.get("chance", 0.5):
            x = float(rr.uniform(2.6, L - 2.6))
            for f in range(1, floors):
                fz = base + gh + (f - 1) * fh
                self._kit("fire_escape", fe.get("file", "fire_escape_unit.glb"), a, u, nrm, x, fz - 0.1,
                          out=0.02, scale=[1.0, 1.0, round(fh / 3.2, 3)])
        if (st and not shops and floors <= int(st.get("max_floors", 4)) and area <= st.get("max_area", 260)
                and L <= 14 and rr.random() < st.get("chance", 0.6)):
            n, rise, run, land, w = 6, 0.22, 0.28, 0.9, 1.7
            x = 1.4 if rr.random() < 0.5 else L - 1.4
            tones = st.get("tones", ["#7a5e4f", "#8a6d5c", "#6e5446", "#9a8a78"])
            col = rgb(tones[int(rr.integers(len(tones)))])
            for k in range(n):
                dep = land + (n - 1 - k) * run
                p = a + u * x + nrm * (dep / 2)
                box_oriented(buf, "concrete", (p[0], p[1], base - 0.3 + (0.3 if k else 0) + k * rise),
                             (dep, w, rise + (0.0 if k else 0.3)), heading, col, uvscale=1.5)
                for side in (-1, 1):  # heavy stone cheek walls each side
                    q = a + u * (x + side * (w / 2 + 0.11)) + nrm * (dep / 2)
                    box_oriented(buf, "concrete", (q[0], q[1], base - 0.3 + (0.3 if k else 0) + k * rise),
                                 (dep, 0.22, rise + 0.75 + (0.0 if k else 0.3)), heading, _shade(col, 0.9),
                                 uvscale=1.5)
            top_z = base + n * rise
            door = a + u * x + nrm * 0.04
            box_oriented(buf, "plaster", (door[0], door[1], top_z), (0.08, 1.25, 2.5), heading,
                         rgb(["#3b2a22", "#24272a", "#4a1f1c", "#2f3a2c"][int(rr.integers(4))]))

    # ----------------------------------------------------------- variety
    def _variety(self, buf, b, ext, poly, base, gh, top, wall, trim, roof, simple, tanks):
        """Things that tell one Lagos block from the next: raised pilasters up the walls, a stair
        room and a shade canopy on flat roofs, satellite dishes. A recipe can set each one
        (pilasters, roof_room, dishes); otherwise its own rng decides, so the rest stays put."""
        s = b["style"]
        vr = np.random.default_rng(s.get("seed", 1) + 600011)
        draws = vr.random(4)
        floors = max(1, int(b["floors"]))
        area = poly.area
        pil = s.get("pilasters")
        pil = (draws[0] < 0.3 and floors >= 2) if pil is None else bool(pil)
        if self.facade_on:
            pil = False  # the photo has its own piers
        room = s.get("roof_room")
        room = (draws[1] < 0.4) if room is None else bool(room)
        nd = s.get("dishes")
        nd = (0 if draws[2] < 0.55 else 1 if draws[2] < 0.85 else 2) if nd is None else int(nd)
        n_e = len(ext)
        if pil and not simple:
            z0 = base + gh if s.get("ground_floor") == "shops" else base - 0.3
            pc = _shade(trim, 1.15)
            # up through a parapet on a flat roof; under the eaves of a pitched one
            above = 0.25 if str(roof).startswith("flat") else -0.15
            for i in range(n_e):
                a, c = ext[i], ext[(i + 1) % n_e]
                L = float(np.hypot(*(c - a)))
                if L < 4.0:
                    continue
                u = (c - a) / L
                nrm = np.array([u[1], -u[0]])
                k = max(1, int(round(L / 5.5)))
                hd = math.atan2(u[1], u[0])
                for j in range(k + 1):
                    q = a + u * (min(max(L * j / k, 0.25), L - 0.25)) + nrm * 0.1
                    box_oriented(buf, "plaster", (q[0], q[1], z0), (0.5, 0.22, top - z0 + above), hd, pc, uvscale=2.0)
        if roof != "flat_parapet" or area < 60:
            return
        inner = poly.buffer(-1.6)
        if inner.is_empty or inner.geom_type != "Polygon":
            return
        mrr = np.asarray(inner.minimum_rotated_rectangle.exterior.coords)[:4]
        e1 = mrr[1] - mrr[0]
        hd = math.atan2(e1[1], e1[0])
        used = [np.array([t["x"], t["y"]]) for t in tanks]
        if room:
            corner = mrr[int(vr.integers(4))]
            ctr = np.asarray(inner.centroid.coords[0])
            p = corner + (ctr - corner) / max(np.hypot(*(ctr - corner)), 1e-6) * 2.6
            if inner.buffer(-1.6).contains(Point(*p)) and all(np.hypot(*(p - t)) > 2.8 for t in used):
                box_oriented(buf, "plaster", (p[0], p[1], top), (3.0, 2.6, 2.5), hd, _shade(wall, 0.95), uvscale=3.0)
                box_oriented(buf, "concrete", (p[0], p[1], top + 2.5), (3.4, 3.0, 0.16), hd, _shade(trim, 0.9))
                if not simple:
                    dn = np.array([math.cos(hd + math.pi / 2), math.sin(hd + math.pi / 2)])
                    dp = p + dn * 1.31
                    box_oriented(buf, "frame", (dp[0], dp[1], top + 0.05), (0.9, 0.04, 2.05), hd,
                                 rgb(str(vr.choice(["#3d4a57", "#5a3b2a", "#2f3b33", "#6b6f73"]))))
                used.append(p)
        if simple:
            return
        rb = self.rules.get("rebar_stubs")   # {"chance", "min_floors"}: the next floor waiting to be built
        if rb and floors >= rb.get("min_floors", 3) and vr.random() < rb.get("chance", 0.4):
            ring = poly.buffer(-0.25)
            ring = ring.exterior if ring.geom_type == "Polygon" else None
            if ring is not None:
                steel = rgb("#5a3a2a")
                conc = _shade(wall, 0.9)
                n_st = max(4, int(ring.length / 4.2))
                for k in range(n_st):
                    q = ring.interpolate(ring.length * k / n_st)
                    if any(np.hypot(q.x - t[0], q.y - t[1]) < 1.2 for t in used):
                        continue
                    h_st = float(vr.choice([0.0, 0.35, 0.6, 1.1]))
                    if h_st > 0:
                        box_oriented(buf, "concrete", (q.x, q.y, top), (0.3, 0.3, h_st), hd, conc)
                    for dx, dy in ((-0.09, -0.09), (0.09, -0.09), (-0.09, 0.09), (0.09, 0.09)):
                        lean = float(vr.normal(0, 0.03))
                        box_oriented(buf, "iron", (q.x + dx + lean, q.y + dy, top + h_st),
                                     (0.016, 0.016, float(vr.uniform(0.7, 1.4))), hd, steel)
        dspec = self.rules.get("roof_dishes")   # {"file", "count": [lo, hi]}: a real dish model per spot
        if dspec and s.get("dishes") is None:
            lo, hi = dspec.get("count", [1, 4])
            nd = int(vr.integers(lo, hi + 1)) if area >= dspec.get("min_area", 60) else 0
        for k in range(nd):
            for _try in range(8):
                ring = inner.exterior
                q = ring.interpolate(float(vr.uniform(0, ring.length)))
                p = np.array([q.x, q.y])
                if all(np.hypot(*(p - t)) > 1.8 for t in used):
                    if dspec:
                        # all aimed at the same satellite: south and a little east
                        self.kit_spots.append({"kind": "dish", "file": dspec["file"], "x": round(float(p[0]), 3),
                                               "y": round(float(p[1]), 3), "z": round(float(top), 3),
                                               "heading": round(-math.pi / 2 + 0.25 + float(vr.normal(0, 0.06)), 4),
                                               "scale": float(round(vr.uniform(0.85, 1.15), 3))})
                    else:
                        self._dish(buf, p, top + 0.9, math.radians(100), math.radians(55))
                    used.append(p)
                    break

    def _dish(self, buf, p, z, az, el, R=0.45):
        """A satellite dish on a short pole, all of them aimed at the same bit of sky."""
        box_oriented(buf, "frame", (p[0], p[1], z - 0.9), (0.06, 0.06, 1.55), 0.0, rgb("#7d8084"))
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        side = np.array([-math.sin(az), math.cos(az), 0.0])
        upv = np.cross(side, fwd)
        c0 = np.array([p[0], p[1], z + 0.75]) + fwd * 0.05
        verts, uv, tris = [c0 - fwd * 0.12], [(0.5, 0.5)], []
        n = 14
        for i in range(n):
            t = 2 * math.pi * i / n
            verts.append(c0 + (side * math.cos(t) + upv * math.sin(t)) * R + fwd * 0.12)
            uv.append((0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t)))
        for i in range(n):
            tris += [(0, 1 + i, 1 + (i + 1) % n), (0, 1 + (i + 1) % n, 1 + i)]
        buf.add("paint", [tuple(v) for v in verts], uv, rgb("#d9d9d6"), tris)
        arm = c0 + fwd * 0.45
        box_oriented(buf, "frame", (arm[0], arm[1], arm[2] - 0.03), (0.05, 0.05, 0.06), az, rgb("#4a4d50"))

    # ----------------------------------------------------------- dirt, signs, adverts
    def _decal(self, buf, mat, a, u, nrm, x0, x1, z0, z1, out=0.012, tile=4.0, v=(0.0, 1.0), col=WHITE):
        """A flat card just off the wall: dirt decals tile along the wall, artwork uses one atlas row."""
        if x1 - x0 < 0.05 or z1 - z0 < 0.05:
            return
        p0, p1 = a + u * x0 + nrm * out, a + u * x1 + nrm * out
        if mat.startswith("grime"):
            u0 = float(self.drng.uniform(0, 1))
            uv = [[u0, v[0]], [u0 + (x1 - x0) / tile, v[0]], [u0 + (x1 - x0) / tile, v[1]], [u0, v[1]]]
        else:
            uv = [[0, v[0]], [1, v[0]], [1, v[1]], [0, v[1]]]
        buf.quad(mat, (*p0, z0), (*p1, z0), (*p1, z1), (*p0, z1), uv, col)

    def _dirt(self, buf, a, u, nrm, L, base, top, windows, shopfront):
        """Weathering where Lagos walls actually get dirty: red earth splashed up from the ground,
        and rain streaks running down from the roof edge (short where windows break the run)."""
        if not shopfront:
            self._decal(buf, "grime_splash", a, u, nrm, 0, L, base - 0.05, base + float(self.drng.uniform(0.7, 1.3)),
                        out=0.012, tile=4.0)
        if self.drng.random() < 0.8:
            ln = float(self.drng.uniform(0.45, 0.7)) if windows else float(self.drng.uniform(1.3, 2.8))
            self._decal(buf, "grime_streak", a, u, nrm, 0, L, top - ln, top - 0.02, out=0.013, tile=4.0)

    def _wall_ad(self, buf, a, u, nrm, L, z_lo, z_hi):
        w = min(L - 1.2, 7.5)
        h = w / 3.0
        if z_hi - z_lo < h:
            h = z_hi - z_lo
            w = h * 3.0
        if w < 2.5:
            return
        x0 = (L - w) / 2
        k = int(self.drng.integers(6))
        z0 = z_lo + (z_hi - z_lo - h) * 0.3
        # painted straight on the plaster, so a little faded
        self._decal(buf, "ads", a, u, nrm, x0, x0 + w, z0, z0 + h, out=0.010,
                    v=(1 - (k + 1) / 6, 1 - k / 6), col=rgb("#e9e4da"))

    # ----------------------------------------------------------- blocks of flats
    def _flats_plan(self, L):
        """Bays across the front of a walk-up block, as Lagos builders lay them out: a window, a tall
        louvre panel (often the stair), a balcony with its door, another louvre and a window."""
        if L < 8:
            seq = ["W", "V", "W"]
        elif L < 12:
            seq = ["W", "V", "B", "W"]
        elif L < 18:
            seq = ["W", "V", "B", "V", "W"]
        else:
            seq = ["W", "V", "B", "V", "W"]
            while sum(FLATS_W[k] for k in seq) + 6.0 < L:
                seq += ["B", "V", "W"]
        nat = sum(FLATS_W[k] for k in seq)
        sc = L / nat
        out, x = [], 0.0
        for k in seq:
            w = FLATS_W[k] * sc
            out.append((k, x, x + w))
            x += w
        return out

    def _flats_front(self, buf, a, c, u, nrm, L, z0, base, gh, fh, floors, top, s, wall, band, trim, grime, u0):
        r = self.flats_rng
        plan = self._flats_plan(L)
        heading = math.atan2(u[1], u[0])
        low = band if self.flats else wall
        timber = rgb(LOUVRE_TIMBER[int(r.integers(len(LOUVRE_TIMBER)))])
        door_col = rgb(["#4a3326", "#5a5f63", "#6b3a2a", "#3b3f44"][int(r.integers(4))])
        slab_col = _shade(trim, 0.97)
        pier = wall.copy()
        pier[:3] = np.minimum(pier[:3] * 1.04 + 0.01, 1.0)
        # ---- upper floors
        for f in range(1, floors):
            fz = base + gh + (f - 1) * fh
            holes, items = [], []
            for kind, xa, xb in plan:
                w = xb - xa
                if kind == "W":
                    ww = min(1.4, w - 0.7)
                    wh = min(1.35, fh - 1.3)
                    cx = (xa + xb) / 2
                    holes.append((cx - ww / 2, cx + ww / 2, fz + 0.95, fz + 0.95 + wh))
                    items.append(("W", holes[-1]))
                elif kind == "V":
                    lw = min(1.1, w - 0.4)
                    cx = (xa + xb) / 2
                    holes.append((cx - lw / 2, cx + lw / 2, fz + 0.3, fz + fh - 0.45))
                    items.append(("V", holes[-1]))
                else:
                    dx0 = xa + 0.35
                    holes.append((dx0, dx0 + 0.9, fz + 0.04, fz + 2.15))
                    items.append(("D", holes[-1]))
                    rem0, rem1 = dx0 + 1.2, xb - 0.3
                    ww = min(1.3, rem1 - rem0)
                    if ww > 0.6:
                        cx = (rem0 + rem1) / 2
                        holes.append((cx - ww / 2, cx + ww / 2, fz + 0.95, fz + 0.95 + min(1.35, fh - 1.3)))
                        items.append(("W", holes[-1]))
            self._wall_with_holes(buf, a, c, u, nrm, fz, fz + fh, base, holes, wall, band, grime, u0, L)
            self._flats_items(buf, a, u, nrm, items, timber, door_col, trim, fz, f, r, L)
            # balconies: a slab on every upper floor, tiled edge, wrought-iron railing
            for kind, xa, xb in plan:
                if kind == "B":
                    self._flats_balcony(buf, a, u, nrm, xa + 0.1, xb - 0.1, fz, slab_col, r)
        # ---- ground floor
        if self.carport and L >= 7:
            self._carport(buf, a, c, u, nrm, L, z0, base, gh, plan, low, band, trim, grime, u0, s, r)
        else:
            fz = base
            holes, items = [], []
            for kind, xa, xb in plan:
                w = xb - xa
                cx = (xa + xb) / 2
                if kind == "B":
                    holes.append((cx - 0.55, cx + 0.55, fz + 0.04, fz + 2.25))
                    items.append(("S", holes[-1]))
                elif kind == "W" or (kind == "V" and w > 1.2):
                    ww = min(1.3, w - 0.6)
                    holes.append((cx - ww / 2, cx + ww / 2, fz + 1.0, fz + 2.25))
                    items.append(("W", holes[-1]))
            self._wall_with_holes(buf, a, c, u, nrm, z0, fz + gh, base, holes, low, band, grime, u0, L)
            self._flats_items(buf, a, u, nrm, items, timber, door_col, trim, fz, 0, r, L)
            door = [h for k, h in items if k == "S"]
            mx = (door[0][0] - 0.55) if door else 0.6
            self._meters(buf, a, u, nrm, max(0.5, mx - 0.5), base + 1.45, r)
        # a worn concrete apron in front of the block, the forecourt the cars stand on
        ap = 3.2
        buf.quad("concrete", (*a, base + 0.05), (*c, base + 0.05), (*(c + nrm * ap), base + 0.05), (*(a + nrm * ap), base + 0.05),
                 [[0, 0], [L / 2, 0], [L / 2, ap / 2], [0, ap / 2]], _shade(rgb("#a8a196"), 0.9 + 0.15 * r.random()))
        # ---- piers between the bays and slab edges at every floor
        edges = sorted(set([0.0, L] + [x for _, x, _ in plan[1:]]))
        for x in edges:
            xc = min(max(x, 0.15), L - 0.15)
            p = a + u * xc + nrm * 0.035
            box_oriented(buf, "plaster", (p[0], p[1], base + gh - 0.05), (0.3, 0.07, top - base - gh + 0.05), heading,
                         pier, uvscale=3.0)
        for f in range(1, floors + 1):
            zf_ = base + gh + (f - 1) * fh
            if f == floors:
                zf_ = top
            self._ledge(buf, a, c, u, nrm, zf_ - 0.13, 0.24, 0.12, slab_col)
            if f < floors and r.random() < 0.7:
                ln = float(r.uniform(0.6, 1.6))
                self._decal(buf, "grime_streak", a, u, nrm, 0.1, L - 0.1, zf_ - 0.13 - ln, zf_ - 0.13, out=0.015, tile=3.0)

    def _flats_items(self, buf, a, u, nrm, items, timber, door_col, trim, fz, f, r, L):
        for kind, (x0, x1, h0, h1) in items:
            if kind == "W":
                wm = "glass"
                if self.lrng.random() < self.lit_frac:
                    wm = f"glass_lit_{'warm' if self.lrng.random() < self.lit_warm else 'cool'}"
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.22, wm, self.win_tint["glass"], trim)
                if not self.detail:
                    self._curtain(buf, a, u, nrm, x0, x1, h0, h1)
                    self._surround(buf, a, u, nrm, x0, x1, h0, h1, trim)
                self._sill(buf, a, u, nrm, x0 - 0.12, x1 + 0.12, h0, trim)
                bars = r.random() < 0.9
                if not self.detail:
                    self._unit(a, u, nrm, x0, x1, h0, h1, frame=True, bars=bars)
                if r.random() < 0.55:
                    side = 1 if r.random() < 0.5 else -1
                    xa = x1 + 0.5 if side > 0 else x0 - 0.5
                    if 0.45 < xa < L - 0.45:
                        fl = "ac_unit_rusted.glb" if r.random() < 0.35 else "ac_unit.glb"
                        if self.rules.get("ac_units", True):
                            self._kit("ac_unit", fl, a, u, nrm, xa, h0 + (0.25 if f else 0.6))
            elif kind == "V":
                uvb = [[0, 0], [1, 0], [1, (h1 - h0) / 0.12 / 8], [0, (h1 - h0) / 0.12 / 8]]
                if not self.detail:
                    # close up: real blades, tilted to shed rain, with the dark room showing between
                    self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.16, "paint", INTERIOR, trim)
                else:
                    self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.14, "louvre", timber, trim, back_uv=uvb)
                if not self.detail:
                    self._unit(a, u, nrm, x0, x1, h0, h1, frame=True, blades=(timber, "paint"))
                    self._surround(buf, a, u, nrm, x0, x1, h0, h1, trim)
                self._sill(buf, a, u, nrm, x0 - 0.08, x1 + 0.08, h0, trim)
            else:  # a door: "D" onto a balcony, "S" the steel street door
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.18, "paint", door_col, trim)
                if not self.detail:
                    self._surround(buf, a, u, nrm, x0, x1, h0, h1, trim)
                    if kind == "S":
                        self._unit(a, u, nrm, x0 + 0.04, x1 - 0.04, h0 + 0.05, h1 - 0.05, bars=True)

    def _flats_balcony(self, buf, a, u, nrm, x0, x1, fz, slab_col, r):
        heading = math.atan2(u[1], u[0])
        D = 1.15
        w = x1 - x0
        mid = a + u * ((x0 + x1) / 2) + nrm * (D / 2)
        box_oriented(buf, "concrete", (mid[0], mid[1], fz - 0.16), (w, D, 0.16), heading, slab_col, faces=("all", "bottom"))
        # the brown tiles on the slab edge
        tile = rgb(["#7a5440", "#6a4a3a", "#8a6a50", "#5e5048"][int(r.integers(4))])
        pf = a + u * ((x0 + x1) / 2) + nrm * (D + 0.012)
        box_oriented(buf, "paint", (pf[0], pf[1], fz - 0.15), (w + 0.02, 0.02, 0.14), heading, tile)
        for xs in (x0, x1):
            ps = a + u * xs + nrm * (D / 2)
            box_oriented(buf, "paint", (ps[0], ps[1], fz - 0.15), (0.02, D, 0.14), heading, tile)
        # railing: top rail, bottom rail, balusters (a bar card away from the camera's close look)
        rh = 1.0
        for (pa, pb) in ((a + u * x0 + nrm * (D - 0.05), a + u * x1 + nrm * (D - 0.05)),
                         (a + u * x0 + nrm * 0.05, a + u * x0 + nrm * (D - 0.05)),
                         (a + u * x1 + nrm * 0.05, a + u * x1 + nrm * (D - 0.05))):
            m = (pa + pb) / 2
            Lr = float(np.hypot(*(pb - pa)))
            hd = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
            box_oriented(buf, "iron", (m[0], m[1], fz + rh - 0.05), (Lr + 0.05, 0.06, 0.06), hd, IRON)
            box_oriented(buf, "iron", (m[0], m[1], fz + 0.08), (Lr + 0.05, 0.04, 0.04), hd, IRON)
            n = max(2, int(Lr / 0.13))
            if self.detail:
                continue
            for k in range(n + 1):
                p = pa + (pb - pa) * k / n
                box_oriented(buf, "iron", (p[0], p[1], fz + 0.1), (0.022, 0.022, rh - 0.15), hd, IRON)
            # a scroll band near the top: short diagonals in pairs
            for k in range(0, n, 2):
                p = pa + (pb - pa) * (k + 0.5) / n
                box_oriented(buf, "iron", (p[0], p[1], fz + rh - 0.28), ((Lr / n) * 0.9, 0.02, 0.02), hd, IRON)

    def _meters(self, buf, a, u, nrm, x, z, r):
        """Prepaid meter boxes in a row on the wall by the door, with the cable dropping to them."""
        heading = math.atan2(u[1], u[0])
        n = int(r.integers(2, 6))
        for k in range(n):
            p = a + u * (x + k * 0.3) + nrm * 0.06
            box_oriented(buf, "paint", (p[0], p[1], z), (0.24, 0.12, 0.34), heading, rgb("#cfcfca"))
            q = a + u * (x + k * 0.3) + nrm * 0.125
            box_oriented(buf, "paint", (q[0], q[1], z + 0.17), (0.12, 0.012, 0.08), heading, rgb("#2f3a3a"))
        p = a + u * (x - 0.25) + nrm * 0.04
        box_oriented(buf, "iron", (p[0], p[1], z), (0.04, 0.04, 2.0), heading, IRON)

    def _carport(self, buf, a, c, u, nrm, L, z0, base, gh, plan, low, band, trim, grime, u0, s, r):
        """An open ground floor under the flats for parking: columns on the street line, a back wall
        set in with gates and a door, a concrete floor and a soffit."""
        heading = math.atan2(u[1], u[0])
        dp = 2.7
        ab, cb = a - nrm * dp, c - nrm * dp
        ncol = max(2, int(round(L / 3.6)) + 1)
        xs = np.linspace(0.2, L - 0.2, ncol)
        # back wall: gates in alternate spans, a door and a window in the others
        holes, items = [], []
        for k in range(ncol - 1):
            xa, xb = xs[k] + 0.25, xs[k + 1] - 0.25
            w = xb - xa
            if k % 2 == 0 and w > 2.4:
                gw = min(w - 0.4, 3.0)
                cx = (xa + xb) / 2
                holes.append((cx - gw / 2, cx + gw / 2, base + 0.02, base + 2.5))
                items.append(("G", holes[-1]))
            elif w > 1.8:
                holes.append((xa + 0.3, xa + 1.2, base + 0.04, base + 2.2))
                items.append(("S", holes[-1]))
                if w > 3.0:
                    holes.append((xa + 1.6, min(xb - 0.3, xa + 2.9), base + 1.0, base + 2.2))
                    items.append(("W", holes[-1]))
        self._wall_with_holes(buf, ab, cb, u, nrm, z0, base + gh, base, holes, low, band, grime, u0, L)
        door_col = rgb("#3b3f44")
        for kind, (x0, x1, h0, h1) in items:
            if kind == "G":
                self._opening(buf, ab, u, nrm, x0, x1, h0, h1, 0.1, "shutter", rgb(s.get("shutter_color") or "#7a8794"), trim)
                self._kit("iron_gate", "iron_gate.glb", ab, u, nrm, (x0 + x1) / 2, h0, out=-0.09,
                          scale=(1.0, (x1 - x0) / 2.92, (h1 - h0) / 2.9))
        self._flats_items(buf, ab, u, nrm, [(k, h) for k, h in items if k != "G"], timber=rgb("#c2ab84"),
                          door_col=door_col, trim=trim, fz=base, f=0, r=r, L=L)
        self._meters(buf, ab, u, nrm, 0.5, base + 1.45, r)
        # floor, soffit, the beam over the opening and the columns
        conc = rgb("#9d978c")
        buf.quad("concrete", (*a, base + 0.03), (*ab, base + 0.03), (*cb, base + 0.03), (*c, base + 0.03),
                 [[0, 0], [dp / 2, 0], [dp / 2, L / 2], [0, L / 2]], conc)
        buf.quad("plaster", (*c, base + gh - 0.3), (*cb, base + gh - 0.3), (*ab, base + gh - 0.3), (*a, base + gh - 0.3),
                 [[0, 0], [1, 0], [1, 1], [0, 1]], _shade(low, 0.8))
        strip_between(buf, "plaster", a, c, base + gh - 0.3, base + gh, nrm, 0, low, u0=u0)
        for x in xs:
            p = a + u * x - nrm * 0.2
            box_oriented(buf, "plaster", (p[0], p[1], z0), (0.36, 0.36, base + gh - 0.3 - z0), heading, low, uvscale=3.0)
        # end walls of the opening, set just inside the side walls
        for x in (0.2, L - 0.2):
            p = a + u * x - nrm * (dp / 2)
            box_oriented(buf, "plaster", (p[0], p[1], z0), (0.34, dp, base + gh - z0), heading, low, uvscale=3.0)

    # ----------------------------------------------------------- wall pieces
    def _plain(self, buf, a, c, nrm, z0, z1, base, wall, band, grime, u0):
        if z0 < base + 1.0 < z1:
            strip_between(buf, "plaster", a, c, z0, base + 1.0, nrm, 0, band, u0=u0)
            z0 = base + 1.0
        self._wall_rect(buf, a, c, nrm, z0, z1, base, wall, grime, u0)

    def _wall_rect(self, buf, a, c, nrm, z0, z1, base, wall, grime, u0, out=0.0):
        L = float(np.hypot(*(c - a)))
        if L < 1e-4 or z1 - z0 < 1e-4:
            return
        A = np.array([a[0] + nrm[0] * out, a[1] + nrm[1] * out])
        C = np.array([c[0] + nrm[0] * out, c[1] + nrm[1] * out])
        c0 = _grime(wall, z0 - base, grime)
        c1 = _grime(wall, z1 - base, grime)
        S = 4.5
        buf.add("plaster", [(*A, z0), (*C, z0), (*C, z1), (*A, z1)],
                [[u0 / S, z0 / S], [(u0 + L) / S, z0 / S], [(u0 + L) / S, z1 / S], [u0 / S, z1 / S]],
                np.array([c0, c0, c1, c1]), [[0, 1, 2], [0, 2, 3]])

    def _kit(self, kind, file, a, u, nrm, x, z, out=0.0, scale=1.0):
        """Place a style pack model against this wall: its +X faces out along nrm."""
        p = a + u * x + nrm * out
        self.kit_spots.append({"kind": kind, "file": file, "x": round(float(p[0]), 3),
                               "y": round(float(p[1]), 3), "z": round(float(z), 3),
                               "heading": round(math.atan2(nrm[1], nrm[0]), 4),
                               "scale": scale if isinstance(scale, float) else [round(float(v), 3) for v in scale]})

    def _opening(self, buf, a, u, nrm, x0, x1, z0, z1, depth, back_mat, back_col, reveal_col, uvs=2.0,
                 back_uv=None, side_mat=None):
        """Recessed opening: four reveal faces plus a back face. With side_mat the two side walls
        show it too (shelves of stock down both sides of an open shop)."""
        def P(x, z, d):
            return (a[0] + u[0] * x - nrm[0] * d, a[1] + u[1] * x - nrm[1] * d, z)
        w = x1 - x0
        h = z1 - z0
        # back
        uv = back_uv or [[0, 0], [w / uvs, 0], [w / uvs, h / uvs], [0, h / uvs]]
        buf.quad(back_mat, P(x0, z0, depth), P(x1, z0, depth), P(x1, z1, depth), P(x0, z1, depth), uv, back_col)
        r = [[0, 0], [1, 0], [1, 1], [0, 1]]
        if side_mat:
            sr = [[0, 0], [0.4, 0], [0.4, 1], [0, 1]]
            xa, xb = x0 + 0.03, x1 - 0.03   # just inside the reveals, so the two faces don't flicker
            buf.quad(side_mat, P(xa, z0, 0.12), P(xa, z0, depth), P(xa, z1 - 0.1, depth), P(xa, z1 - 0.1, 0.12), sr, WHITE)
            buf.quad(side_mat, P(xb, z0, depth), P(xb, z0, 0.12), P(xb, z1 - 0.1, 0.12), P(xb, z1 - 0.1, depth), sr, WHITE)
        buf.quad("plaster", P(x0, z0, 0), P(x0, z0, depth), P(x0, z1, depth), P(x0, z1, 0), r, reveal_col)   # left
        buf.quad("plaster", P(x1, z0, depth), P(x1, z0, 0), P(x1, z1, 0), P(x1, z1, depth), r, reveal_col)   # right
        buf.quad("plaster", P(x0, z1, 0), P(x0, z1, depth), P(x1, z1, depth), P(x1, z1, 0), r, reveal_col)   # top
        buf.quad("plaster", P(x1, z0, 0), P(x1, z0, depth), P(x0, z0, depth), P(x0, z0, 0), r, reveal_col)   # bottom

    def _wall_with_holes(self, buf, a, c, u, nrm, z0, z1, base, holes, wall, band, grime, u0, L):
        """Wall rectangle minus rectangular holes (x0, x1, hz0, hz1), as vertical strips."""
        xs = sorted(set([0.0, L] + [h[0] for h in holes] + [h[1] for h in holes]))
        for k in range(len(xs) - 1):
            xa, xb = xs[k], xs[k + 1]
            if xb - xa < 1e-4:
                continue
            pa, pb = a + u * xa, a + u * xb
            inside = [h for h in holes if h[0] <= xa + 1e-6 and h[1] >= xb - 1e-6]
            spans = [(z0, z1)]
            for h in inside:
                new = []
                for s0, s1 in spans:
                    if h[3] <= s0 or h[2] >= s1:
                        new.append((s0, s1))
                        continue
                    if h[2] > s0:
                        new.append((s0, h[2]))
                    if h[3] < s1:
                        new.append((h[3], s1))
                spans = new
            for s0, s1 in spans:
                self._plain(buf, pa, pb, nrm, s0, s1, base, wall, band, grime, u0 + xa)

    def _windows(self, buf, a, c, u, nrm, zb, fz, h, base, nb, style, wall, band, trim, grime, u0, L, floor_idx):
        bay = L / nb
        ww = min(1.35, bay * 0.6)
        wh = min(1.4, h - 1.2)
        sill = fz + 0.95
        holes = []
        for k in range(nb):
            cx = (k + 0.5) * bay
            holes.append((cx - ww / 2, cx + ww / 2, sill, sill + wh))
        self._wall_with_holes(buf, a, c, u, nrm, zb, fz + h, base, holes, wall, band, grime, u0, L)
        mat = "louvre" if style.startswith("louvre") else "glass"
        for x0, x1, h0, h1 in holes:
            back_uv = [[0, 0], [1, 0], [1, (h1 - h0) / 0.12 / 8], [0, (h1 - h0) / 0.12 / 8]] if mat == "louvre" else None
            wm = mat
            if self.lrng.random() < self.lit_frac:
                wm = f"{mat}_lit_{'warm' if self.lrng.random() < self.lit_warm else 'cool'}"
            unit = {}
            if mat == "louvre" and not self.detail:
                # real glass blades, tilted open, with the room (lit or dark) showing between them
                back = wm.replace("louvre_lit", "glass_lit") if "_lit_" in wm else "paint"
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.22, back,
                              WHITE if "_lit_" in wm else INTERIOR, trim)
                unit["blades"] = (self.win_tint["louvre"], "glass")
            else:
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.22, wm, self.win_tint[mat], trim, back_uv=back_uv)
            if not self.detail:
                self._curtain(buf, a, u, nrm, x0, x1, h0, h1, louvre=(mat == "louvre"))
                unit["frame"] = True
                self._surround(buf, a, u, nrm, x0, x1, h0, h1, trim)
                if self.drng.random() < 0.65:
                    ln = float(self.drng.uniform(0.35, 1.1))
                    self._decal(buf, "grime_streak", a, u, nrm, x0 - 0.02, x1 + 0.02, max(zb + 0.1, h0 - 0.1 - ln),
                                h0 - 0.1, out=0.014, tile=2.5)
            self._sill(buf, a, u, nrm, x0 - 0.12, x1 + 0.12, h0, trim)
            if style.endswith("_bars"):
                if not self.detail:
                    unit["bars"] = True
                elif self.hero:
                    self._bars(buf, a, u, nrm, x0, x1, h0, h1)
            if not self.detail:
                self._unit(a, u, nrm, x0, x1, h0, h1, **unit)
            if floor_idx >= 1 and self.krng.random() < 0.3:
                side = 1 if self.krng.random() < 0.5 else -1
                xa = x1 + 0.45 if side > 0 else x0 - 0.45
                if 0.5 < xa < L - 0.5:
                    f = "ac_unit_rusted.glb" if self.krng.random() < 0.4 else "ac_unit.glb"
                    if self.rules.get("ac_units", True):  # no wall AC boxes in Edinburgh
                        self._kit("ac_unit", f, a, u, nrm, xa, h0 + 0.15)

    def _frame(self, buf, a, u, nrm, x0, x1, h0, h1, louvre=False):
        """Aluminium window frame: outer frame, sliding panes or louvre blades split by mullions,
        a transom near the top, and sometimes a curtain behind the glass."""
        self._curtain(buf, a, u, nrm, x0, x1, h0, h1, louvre)
        self._frame_bars(buf, a, u, nrm, x0, x1, h0, h1, self.frame_col)

    def _curtain(self, buf, a, u, nrm, x0, x1, h0, h1, louvre=False):
        """Sometimes a curtain drawn to one side, just in front of the glass (each window its own)."""
        w = x1 - x0
        if not louvre and self.frng.random() < 0.35 and self.curtains:
            cw = w * (0.35 + 0.3 * self.frng.random())
            ca, cb = (x0, x0 + cw) if self.frng.random() < 0.5 else (x1 - cw, x1)
            pa, pb = a + u * ca - nrm * 0.20, a + u * cb - nrm * 0.20
            cc = rgb(CURTAIN_TINTS[int(self.frng.integers(len(CURTAIN_TINTS)))])
            buf.quad("paint", (*pa, h0), (*pb, h0), (*pb, h1), (*pa, h1), [[0, 0], [1, 0], [1, 1], [0, 1]], cc)

    @staticmethod
    def _frame_bars(buf, a, u, nrm, x0, x1, h0, h1, col):
        """The aluminium frame itself: outer frame, mullions between sliding panes, a transom."""
        d, t = 0.16, 0.05  # set back into the 0.22 m opening, frame width

        def bar(xa, xb, za, zb, dd=d):
            pa, pb = a + u * xa - nrm * dd, a + u * xb - nrm * dd
            buf.quad("frame", (*pa, za), (*pb, za), (*pb, zb), (*pa, zb), [[0, 0], [1, 0], [1, 1], [0, 1]], col)
            # thin side face so the frame reads with depth in raking light
            qa, qb = pa + nrm * 0.03, pb + nrm * 0.03
            buf.quad("frame", (*pa, zb), (*pb, zb), (*qb, zb), (*qa, zb), [[0, 0], [1, 0], [1, 1], [0, 1]], _shade(col, 0.8))

        w, h = x1 - x0, h1 - h0
        bar(x0, x1, h0, h0 + t)
        bar(x0, x1, h1 - t, h1)
        bar(x0, x0 + t, h0, h1)
        bar(x1 - t, x1, h0, h1)
        panes = 2 if w < 1.05 else 3
        for k in range(1, panes):
            xm = x0 + w * k / panes
            bar(xm - t * 0.45, xm + t * 0.45, h0, h1, d - 0.02 * (k % 2))
        if h > 1.1:
            zt = h1 - h * 0.24
            bar(x0, x1, zt - t * 0.4, zt + t * 0.4)

    def _unit(self, a, u, nrm, x0, x1, h0, h1, frame=False, bars=False, blades=None):
        """Place one shared window part (frame, bars, louvre blades) in this opening. The part is
        built once per distinct size and colour (PARTS) and placed here as a copy: +X of the part
        faces out along nrm, +Y runs along the wall, its origin is the middle of the sill line."""
        if not (frame or bars or blades):
            return
        w, h = round(float(x1 - x0), 2), round(float(h1 - h0), 2)
        fc = tuple(round(float(c), 3) for c in self.frame_col[:3]) if frame else None
        bl = (tuple(round(float(c), 3) for c in blades[0][:3]), blades[1]) if blades else None
        key = repr((w, h, frame, fc, bars, bl))
        import hashlib
        name = "win_" + hashlib.md5(key.encode()).hexdigest()[:10]
        if name not in PARTS:
            pb = Buf()
            A, U, N = np.array([0.0, -w / 2]), np.array([0.0, 1.0]), np.array([1.0, 0.0])
            if bl:
                self._louvre_blades(pb, A, U, N, 0.0, w, 0.0, h, blades[0], mat=blades[1])
            if frame:
                self._frame_bars(pb, A, U, N, 0.0, w, 0.0, h, self.frame_col)
            if bars:
                self._bars(pb, A, U, N, 0.0, w, 0.0, h)
            PARTS[name] = pb
        p = a + u * ((x0 + x1) / 2)
        self.kit_spots.append({"kind": "win_part", "file": f"parts/{name}.npz", "x": round(float(p[0]), 3),
                               "y": round(float(p[1]), 3), "z": round(float(h0), 3),
                               "heading": round(math.atan2(nrm[1], nrm[0]), 5)})

    def _sill(self, buf, a, u, nrm, x0, x1, z, col):
        """Cast concrete sill: a 9 cm slab standing 13 cm proud, with ends and a shaded underside."""
        out, t = 0.13, 0.09
        heading = math.atan2(u[1], u[0])
        mid = a + u * ((x0 + x1) / 2) + nrm * (out / 2 - 0.02)
        box_oriented(buf, "plaster", (mid[0], mid[1], z - t), (x1 - x0, out + 0.04, t), heading, _shade(col, 0.95),
                     uvscale=3.0, faces=("all", "bottom"))

    def _surround(self, buf, a, u, nrm, x0, x1, h0, h1, col):
        """Plaster band round the window opening, 9 cm wide and 2.5 cm proud, as Lagos masons finish them."""
        w, o = 0.09, 0.025
        heading = math.atan2(u[1], u[0])
        for xc, zz, sx, sz in (((x0 + x1) / 2, h1, x1 - x0 + 2 * w, w),
                               (x0 - w / 2, h0, w, h1 - h0), (x1 + w / 2, h0, w, h1 - h0)):
            p = a + u * xc + nrm * (o / 2)
            box_oriented(buf, "plaster", (p[0], p[1], zz), (sx, o, sz), heading, col, uvscale=3.0)

    def _bars_card(self, buf, a, u, nrm, x0, x1, h0, h1):
        """Burglar-proof bars: real iron close up; far off (LOD1) they are too thin to see and left out."""
        if self.detail:
            return
        self._bars(buf, a, u, nrm, x0, x1, h0, h1)

    def _louvre_blades(self, buf, a, u, nrm, x0, x1, h0, h1, col, mat="paint"):
        """Louvre blades as real strips, each tilted out at the bottom to shed rain."""
        def P(x, z, d):
            return (a[0] + u[0] * x - nrm[0] * d, a[1] + u[1] * x - nrm[1] * d, z)
        zb = h0 + 0.03
        while zb + 0.085 < h1 - 0.02:
            buf.quad(mat, P(x0, zb, 0.03), P(x1, zb, 0.03), P(x1, zb + 0.085, 0.11), P(x0, zb + 0.085, 0.11),
                     [[0, 0], [1, 0], [1, 1], [0, 1]], col)
            zb += 0.115

    def _bars(self, buf, a, u, nrm, x0, x1, h0, h1):
        """Burglar-proof bars: a welded iron grid set just in front of the glass."""
        d = -0.05
        t = 0.025
        nv = max(3, int((x1 - x0) / 0.22))
        heading = math.atan2(u[1], u[0])
        for k in range(1, nv):
            x = x0 + (x1 - x0) * k / nv
            p = a + u * x - nrm * d
            box_oriented(buf, "iron", (p[0], p[1], h0), (t, t, h1 - h0), heading, IRON)
        for z in (h0 + (h1 - h0) * 0.33, h0 + (h1 - h0) * 0.66):
            p = a + u * ((x0 + x1) / 2) - nrm * d
            box_oriented(buf, "iron", (p[0], p[1], z - t / 2), (x1 - x0, t, t), heading, IRON)

    def _ledge(self, buf, a, c, u, nrm, z, hgt, out, col):
        L = float(np.hypot(*(c - a)))
        if L < 0.05:
            return
        mid = (a + c) / 2 + nrm * (out / 2)
        heading = math.atan2(u[1], u[0])
        box_oriented(buf, "plaster", (mid[0], mid[1], z), (L, out, hgt), heading, col, uvscale=3.0,
                     faces=("all", "bottom"))

    def _shops(self, buf, a, c, u, nrm, zb, fz, h, base, s, wall, band, trim, grime, u0, L, rng, bays=None):
        nb = bays or max(1, int(round(L / 3.3)))
        bay = L / nb
        if bay < 1.8:
            nb = max(1, int(L // 1.8))
            bay = L / nb
        oh = min(2.75, h - 0.55)
        holes = [((k + 0.5) * bay - (bay - 0.5) / 2, (k + 0.5) * bay + (bay - 0.5) / 2, fz + 0.05, fz + oh)
                 for k in range(nb)]
        self._wall_with_holes(buf, a, c, u, nrm, zb, fz + h, base, holes, wall, band, grime, u0, L)
        shutter = rgb(s["shutter_color"])
        glazed = self.rules.get("shopfronts") == "glazed"
        if glazed:
            tones = self.rules.get("shopfront_colors", ["#1f3b2d", "#1c2533", "#141414", "#4a1c22"])
            front_col = rgb(tones[int(self.krng.integers(len(tones)))])
        trade = {}      # hole -> the stock on its shelves, so its sign can say what it sells
        for hi, (x0, x1, h0, h1) in enumerate(holes):
            if glazed:
                # a painted timber shopfront: low panel under a big display window, thin glazing bars
                # stock on real shelves seen through the display window
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 1.2, "plaster" if self.goods["back"] else "interior",
                              SHOP_WALL if self.goods["back"] else INTERIOR, front_col)
                trade[hi] = self._stock(a, u, nrm, x0, x1, h0, h1, 1.2, buf)
                p0, p1 = a + u * x0, a + u * x1
                strip_between(buf, "paint", p0, p1, h0, h0 + 0.55, nrm, -0.04, front_col, uvscale=1.0)
                strip_between(buf, "shopglass", p0, p1, h0 + 0.55, h1 - 0.04, nrm, -0.07, WHITE)
                nbars = max(1, int((x1 - x0) / 1.1))
                for k in range(1, nbars):
                    xm = x0 + (x1 - x0) * k / nbars
                    strip_between(buf, "paint", a + u * (xm - 0.04), a + u * (xm + 0.04), h0 + 0.55, h1 - 0.04,
                                  nrm, -0.03, front_col, uvscale=1.0)
                strip_between(buf, "paint", p0, p1, h1 - 0.3, h1 - 0.22, nrm, -0.03, front_col, uvscale=1.0)
                continue
            if rng.random() < self.rules.get("shop_open_chance", 0.75 if self.goods["back"] else 0.45):
                # open shop, shutter rolled up in a box at the top; with stock photos the back of the
                # shop is packed with goods and cloth hangs outside on the pillars, as in a Lagos market
                depth = 1.5 if self.goods["back"] else 0.9
                # a painted room under the shop's tube light, its stock on shelves at the back
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, depth, "plaster" if self.goods["back"] else "interior",
                              SHOP_WALL if self.goods["back"] else INTERIOR, band)
                trade[hi] = self._stock(a, u, nrm, x0, x1, h0, h1, depth, buf)
                hangs = self.goods["hang"]
                if hangs and trade[hi] in CLOTH_STOCK:
                    # garments on hangers down the pillars either side of the opening
                    for side in (0, 1):
                        if self.krng.random() < 0.7:
                            f = hangs[int(self.krng.integers(len(hangs)))]
                            gw, gh, _gd = STOCK[f]
                            xm = x0 - 0.05 - gw / 2 if side == 0 else x1 + 0.05 + gw / 2
                            if gw / 2 < xm < L - gw / 2:
                                self._kit("goods", f, a, u, nrm, xm, max(h0, h1 - 0.15 - gh), out=0.14)
                p0 = a + u * x0
                p1 = a + u * x1
                strip_between(buf, "shutter", p0, p1, h1 - 0.35, h1, nrm, -0.12, shutter, uvscale=1.2)
                r = self.krng.random() if self.rules.get("shop_kit", True) else 1.0
                if r < 0.15:
                    self._kit("generator", "generator.glb", a, u, nrm, x0 + 0.5, base, out=0.7)
                elif r < 0.4:
                    for k in range(1 + int(self.krng.random() < 0.5)):
                        self._kit("chair", "chair.glb", a, u, nrm, x1 - 0.45 - 0.7 * k, base, out=0.6)
                        self.kit_spots[-1]["heading"] += float(self.krng.uniform(-0.6, 0.6))
            else:
                w = x1 - x0
                self._opening(buf, a, u, nrm, x0, x1, h0, h1, 0.12, "shutter", shutter, band,
                              back_uv=[[0, 0], [w / 1.2, 0], [w / 1.2, (h1 - h0) / 1.2], [0, (h1 - h0) / 1.2]])
                self._kit("shutter_door", shutter_model(s["shutter_color"]), a, u, nrm, (x0 + x1) / 2, h0,
                          out=-0.1, scale=(1.0, w / 1.08, (h1 - h0) / 2.4))
        # sign board across the front above the openings
        if s.get("sign_color") and L > 2.5:
            sz = fz + oh + 0.08
            top = min(fz + h - 0.05, sz + 0.62)
            self._ledge(buf, a + u * 0.15, c - u * 0.15, u, nrm, sz, top - sz, 0.12, rgb(s["sign_color"]))
            if not self.detail:
                # each shop paints its own name on its part of the board
                used = set()
                for hi, (x0, x1, h0, h1) in enumerate(holes):
                    if self.drng.random() < 0.85:
                        # a stocked shop's sign names its own trade; a shut or empty one may be any
                        # other trade. Neighbours along one front never share a name.
                        stocked = SIGN_FOR_STOCK.get(trade.get(hi))
                        pool = stocked or [k for k in range(SIGN_COUNT) if k not in (0, 9, 11)]
                        fresh = [k for k in pool if k not in used] or list(pool)
                        k = int(fresh[int(self.drng.integers(len(fresh)))])
                        used.add(k)
                        self._decal(buf, "signs", a, u, nrm, max(0.2, x0 - 0.1), min(L - 0.2, x1 + 0.1),
                                    sz + 0.04, top - 0.04, out=0.125, v=(1 - (k + 1) / 12, 1 - k / 12))
        if s.get("awning", "none") != "none" and L > 2.0:
            self._awning(buf, a, c, u, nrm, fz + h - 0.12, s)

    def _stock(self, a, u, nrm, x0, x1, h0, h1, depth, buf=None):
        """Stocked shelf units standing against the back of a shop opening, as many as fit across,
        under a strip light on the shop's ceiling."""
        backs = self.goods["back"]
        if not backs:
            return None
        if buf is not None:
            def P(x, z, d):
                return (a[0] + u[0] * x - nrm[0] * d, a[1] + u[1] * x - nrm[1] * d, z)
            z = h1 - 0.02
            buf.quad("shop_tube", P(x0 + 0.3, z, depth * 0.35 + 0.12), P(x1 - 0.3, z, depth * 0.35 + 0.12),
                     P(x1 - 0.3, z, depth * 0.35), P(x0 + 0.3, z, depth * 0.35),
                     [[0, 0], [1, 0], [1, 1], [0, 1]], WHITE)
        f = backs[int(self.krng.integers(len(backs)))]
        w, h, d = STOCK[f]
        room_w, room_h = x1 - x0 - 0.12, h1 - h0 - 0.12
        k = min(1.0, room_h / h, room_w / w, (depth - 0.1) / d)
        if k < 0.55:
            return None
        n = max(1, int(room_w // (w * k)))
        gap = (room_w - n * w * k) / n
        for i in range(n):
            xm = x0 + 0.06 + gap / 2 + (i + 0.5) * (w * k + gap)
            self._kit("goods", f, a, u, nrm, xm, h0 + 0.01, out=-(depth - 0.05 - d * k / 2), scale=float(round(k, 3)))
        return f

    def _garage(self, buf, a, c, u, nrm, zb, fz, h, base, s, wall, band, trim, grime, u0, L):
        gw = min(L - 1.0, 3.2)
        if gw < 2.0:
            self._plain(buf, a, c, nrm, zb, fz + h, base, wall, band, grime, u0)
            return
        x0 = (L - gw) / 2
        holes = [(x0, x0 + gw, fz + 0.02, fz + 2.6)]
        self._wall_with_holes(buf, a, c, u, nrm, zb, fz + h, base, holes, wall, band, grime, u0, L)
        self._opening(buf, a, u, nrm, x0, x0 + gw, fz + 0.02, fz + 2.6, 0.1, "shutter", rgb(s["shutter_color"]), band)
        self._kit("iron_gate", "iron_gate.glb", a, u, nrm, x0 + gw / 2, fz + 0.02, out=-0.09,
                  scale=(1.0, gw / 2.92, 2.58 / 2.9))

    def _awning(self, buf, a, c, u, nrm, z, s):
        depth, drop = 1.45, 0.38
        if s["awning"] == "zinc":
            mat, col = "zinc_rust" if s.get("roof_color") == "rusty" else "zinc_galv", WHITE
        else:
            mat, col = "paint", rgb(s.get("awning_color") or "#c8302b")
        a0, c0 = a + u * 0.05, c - u * 0.05
        a1, c1 = a0 + nrm * depth, c0 + nrm * depth
        L = float(np.hypot(*(c0 - a0)))
        uv = [[0, 0], [L / 1.0, 0], [L / 1.0, depth / 1.0], [0, depth / 1.0]]
        # corrugations run down the slope: u along the slope for the zinc texture
        uvz = [[0, 0], [0, L / 1.2], [depth / 1.2, L / 1.2], [depth / 1.2, 0]]
        # top, bottom
        buf.quad(mat, (*a0, z), (*a1, z - drop), (*c1, z - drop), (*c0, z),
                 [uvz[0], uvz[3], uvz[2], uvz[1]] if mat.startswith("zinc") else uv, col)
        buf.quad(mat, (*c0, z - 0.03), (*c1, z - drop - 0.03), (*a1, z - drop - 0.03), (*a0, z - 0.03),
                 uv, _shade(col, 0.6))
        # front lip
        buf.quad(mat, (*a1, z - drop - 0.03), (*c1, z - drop - 0.03), (*c1, z - drop), (*a1, z - drop),
                 [[0, 0], [L, 0], [L, 0.05], [0, 0.05]], col)
        # slim posts every 3 bays for long awnings
        heading = math.atan2(u[1], u[0])
        if L > 6:
            n = int(L // 6) + 1
            for k in range(n + 1):
                p = a0 + u * (L * k / n) + nrm * (depth - 0.1)
                box_oriented(buf, "iron", (p[0], p[1], z - drop - 2.6), (0.06, 0.06, 2.6), heading, IRON)

    def _balcony(self, buf, a, c, u, nrm, fz, L, trim, wall):
        m = L * 0.15
        a0, c0 = a + u * m, c - u * m
        heading = math.atan2(u[1], u[0])
        mid = (a0 + c0) / 2 + nrm * 0.55
        LL = L - 2 * m
        box_oriented(buf, "concrete", (mid[0], mid[1], fz - 0.15), (LL, 1.1, 0.15), heading, wall, faces=("all", "bottom"))
        rail_mid = (a0 + c0) / 2 + nrm * 1.05
        box_oriented(buf, "iron", (rail_mid[0], rail_mid[1], fz + 0.95), (LL, 0.05, 0.05), heading, IRON)
        if self.hero:
            n = max(2, int(LL / 0.18))
            for k in range(n + 1):
                p = a0 + u * (LL * k / n) + nrm * 1.05
                box_oriented(buf, "iron", (p[0], p[1], fz), (0.025, 0.025, 0.95), heading, IRON)
        else:
            pa, pc = a0 + nrm * 1.05, c0 + nrm * 1.05
            nv = max(3, round(LL / 0.18))
            buf.quad("bars", (*pa, fz), (*pc, fz), (*pc, fz + 0.95), (*pa, fz + 0.95),
                     [[0, 0], [nv / 6, 0], [nv / 6, 0.5], [0, 0.5]], WHITE)
        for side in (a0, c0):
            p = side + nrm * 0.55
            box_oriented(buf, "iron", (p[0], p[1], fz + 0.95), (0.05, 1.0, 0.05), heading, IRON)

    def _facade_kind(self, b, s, floors):
        return facade_kind_for(b, self.campus, self.flats)

    @staticmethod
    def _facade_bands(fac, floors):
        """The (v0, v1) band of the photo for each floor: a ground floor, the top floor, and the
        middle floors cycling the photo's middle floors."""
        bd = fac["bands"]
        pairs = [(bd[k], bd[k + 1]) for k in range(len(bd) - 1)]
        if fac.get("ground", "photo") == "photo" and len(pairs) > 1:
            g, ups = pairs[0], pairs[1:]
        else:
            g, ups = pairs[0], pairs
        top = ups[-1]
        mid = ups[:-1] or [ups[-1]]
        return [g if f == 0 else top if f == floors - 1 else mid[(f - 1) % len(mid)] for f in range(floors)]

    def _facade_wall(self, buf, a, c, u, nrm, L, z0, base, gh, fh, floors, fac, front=True, skip_ground=False):
        """Lay a photo facade on one wall: whole photo widths on fronts, one bay on sides, floor
        bands stacked so the photo's ground floor sits on the ground and its top floor under the eave.
        A wall shorter than the photo shows part of the photo rather than all of it squeezed.
        skip_ground leaves the ground floor to the coded shop fronts."""
        side = fac.get("side") or {"u": [0.0, 1.0], "width_m": fac["width_m"]}
        if front:
            ua, ub, w = 0.0, 1.0, fac["width_m"]
        else:
            ua, ub, w = side["u"][0], side["u"][1], side["width_m"]
        n = L / max(w, 0.1)
        if n < 0.8:
            ub = ua + (ub - ua) * max(n, 0.25)
            R = 1
        else:
            R = max(1, int(round(n)))
        if fac.get("mirror"):
            ua, ub = ub, ua
        per_floor = self._facade_bands(fac, floors)
        out = nrm * 0.005
        for f in range(floors):
            if f == 0 and skip_ground:
                continue
            va, vb = per_floor[f]
            if f == 0:
                za, zb = z0, base + gh
                va = va - (base - z0) / max(gh, 1e-3) * (vb - va)  # the strip below the ground line
            else:
                za = base + gh + (f - 1) * fh
                zb = za + fh
            for k in range(R):
                p0 = a + u * (L * k / R) + out
                p1 = a + u * (L * (k + 1) / R) + out
                buf.quad(fac["mat"], (*p0, za), (*p1, za), (*p1, zb), (*p0, zb),
                         [[ua, va], [ub, va], [ub, vb], [ua, vb]], WHITE)

    def _photo_wall(self, buf, a, c, nrm, z0, base, top, b, tex_name):
        L = float(np.hypot(*(c - a)))
        buf.add(tex_name, [(*a, z0), (*c, z0), (*c, top), (*a, top)],
                [[0, -0.5 / (top - base)], [1, -0.5 / (top - base)], [1, 1], [0, 1]],
                WHITE, [[0, 1, 2], [0, 2, 3]])

    # ----------------------------------------------------------- roofs
    def _flat_roof(self, buf, poly, ext, top, wall, trim, b, simple):
        par = 0.0 if simple else 0.95
        if self.rules.get("roof_deck"):
            dr = np.random.default_rng(b["style"].get("seed", 1) + 424243)
            tints = self.rules.get("roof_deck_tints", ["#ffffff"])
            dt = rgb(tints[int(dr.integers(len(tints)))])
            if b["style"].get("sat_roof") and (self.rules.get("roof_finish_means") or {}).get("roofdeck"):
                m = rgb(self.rules["roof_finish_means"]["roofdeck"])[:3]
                t = np.clip(rgb(b["style"]["sat_roof"])[:3] / np.maximum(m, 0.03), 0.55, 1.8)
                dt = np.array([*(t / max(1.0, t.max() / 1.5)), 1.0])
            cap_polygon(buf, "roofdeck", poly, flat(top + 0.02), dt, uvscale=4.0)
        else:
            cap_polygon(buf, "concrete", poly, flat(top + 0.02), self.roof_tint, uvscale=4.0)
        if simple:
            return
        inner = poly.buffer(-0.22, join_style="mitre")
        inner = max([p for p in getattr(inner, "geoms", [inner]) if p.geom_type == "Polygon"],
                    key=lambda p: p.area, default=None) if not inner.is_empty else None
        n_e = len(ext)
        # outer face of the parapet, continuing the wall
        for i in range(n_e):
            a, c = ext[i], ext[(i + 1) % n_e]
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            nrm = np.array([d[1], -d[0]]) / L
            self._wall_rect(buf, a, c, nrm, top, top + par, top - 10, wall, 0.0, 0.0)
        if inner is None or inner.area < 1:
            cap_polygon(buf, "plaster", poly, flat(top + par), trim)
            return
        ring = Polygon(poly.exterior, [inner.exterior.coords])
        cap_polygon(buf, "plaster", ring, flat(top + par), trim, uvscale=2.0)
        ie = np.asarray(inner.exterior.coords)[:-1]
        if shapely.geometry.polygon.LinearRing(ie).is_ccw:
            ie = ie[::-1]  # inner faces look inward: walk clockwise
        for i in range(len(ie)):
            a, c = ie[i], ie[(i + 1) % len(ie)]
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            nrm = np.array([d[1], -d[0]]) / L
            self._wall_rect(buf, a, c, nrm, top, top + par, top - 10, _shade(wall, 0.85), 0.0, 0.0)
        # spots for water tanks
        n_t = int(b["style"].get("water_tanks", 0))
        rng = np.random.default_rng(b["style"].get("seed", 3) + 11)
        spot_area = inner.buffer(-0.9)
        for _ in range(n_t):
            for _try in range(12):
                if spot_area.is_empty:
                    break
                mnx, mny, mxx, mxy = spot_area.bounds
                p = Point(rng.uniform(mnx, mxx), rng.uniform(mny, mxy))
                if spot_area.contains(p):
                    self.tank_spots.append({"file": "water_tank.glb", "x": round(p.x, 2), "y": round(p.y, 2),
                                            "z": round(top + 0.02, 2), "heading": float(rng.uniform(0, 6.28)),
                                            "scale": float(rng.uniform(0.9, 1.15))})
                    spot_area = spot_area.difference(p.buffer(1.4))
                    break
        # air handling boxes and a stair bulkhead on big flat roofs (schools, stores, offices)
        ru = self.rules.get("roof_units")
        if ru and inner.area > ru.get("min_area", 500):
            ur = np.random.default_rng(b["style"].get("seed", 1) + 1299709)
            room = inner.buffer(-1.5)
            n = int(min(ru.get("max", 7), inner.area / 350))
            for _ in range(n):
                for _try in range(10):
                    if room.is_empty:
                        break
                    mnx, mny, mxx, mxy = room.bounds
                    q = Point(ur.uniform(mnx, mxx), ur.uniform(mny, mxy))
                    if room.contains(q):
                        sx, sy = float(ur.uniform(1.6, 4.0)), float(ur.uniform(1.2, 2.6))
                        sz = float(ur.uniform(1.0, 2.4))
                        grey = rgb(["#9ea3a6", "#b7b9b8", "#8c9093", "#c4c2bc"][int(ur.integers(4))])
                        box_oriented(buf, "concrete", (q.x, q.y, top + 0.02), (sx, sy, sz),
                                     float(ur.choice([0.0, 1.5708])), grey, uvscale=2.0)
                        room = room.difference(q.buffer(max(sx, sy) + 1.0))
                        break
        # New York's wooden water tower on a walk-up roof (own rng)
        wt = self.rules.get("water_towers")
        if wt and int(b["floors"]) >= int(wt.get("min_floors", 4)):
            wr = np.random.default_rng(b["style"].get("seed", 1) + 5381)
            room = inner.buffer(-2.4)
            if wr.random() < wt.get("chance", 0.3) and not room.is_empty:
                p = room.representative_point()
                self.tank_spots.append({"file": wt.get("file", "water_tower_nyc.glb"), "x": round(p.x, 2),
                                        "y": round(p.y, 2), "z": round(top + 0.02, 2),
                                        "heading": float(wr.uniform(0, 6.28)),
                                        "scale": float(wr.uniform(0.85, 1.1))})

    def _pitched(self, buf, poly, top, roof, zmat, ztint, wall, b, ceiling=True):
        mrr = poly.minimum_rotated_rectangle
        if ceiling and roof != "shed_zinc" and mrr.geom_type == "Polygon" and poly.area / max(mrr.area, 1e-6) < 0.82:
            # L, T and stepped footprints: hipped roofs over overlapping rectangles (see roofs.py)
            from .roofs import rect_parts
            parts = rect_parts(poly)
            if parts and len(parts) > 1:
                cap_polygon(buf, "concrete", poly, flat(top - 0.01), rgb("#8f8a80"))
                for part in parts:
                    self._pitched(buf, part, top, "hipped_zinc", zmat, ztint, wall, b, ceiling=False)
                return
        if mrr.geom_type == "Polygon":
            mrr = shapely.geometry.polygon.orient(mrr, 1.0)
        if mrr.geom_type != "Polygon":
            cap_polygon(buf, "concrete", poly, flat(top), WHITE)
            return
        if ceiling:
            cap_polygon(buf, "concrete", poly, flat(top - 0.01), rgb("#8f8a80"))  # ceiling seen from below
        r = np.asarray(mrr.exterior.coords)[:-1]
        e0 = r[1] - r[0]
        e1 = r[2] - r[1]
        if np.hypot(*e0) < np.hypot(*e1):
            r = np.roll(r, -1, axis=0)
            e0, e1 = r[1] - r[0], r[2] - r[1]
        A, B = float(np.hypot(*e0)), float(np.hypot(*e1))
        ua, ub = e0 / A, e1 / B
        oh = getattr(self, "eave_oh", 0.45) if roof != "shed_zinc" else 0.3
        o = r[0] - ua * oh - ub * oh
        A2, B2 = A + 2 * oh, B + 2 * oh
        pitch = math.radians(24 if roof == "hipped_zinc" else 22 if roof == "gable_zinc" else 7)
        eave = top - 0.05

        def P(x, y, z):
            q = o + ua * x + ub * y
            return (q[0], q[1], z)

        S = 1.2  # zinc texture metres per tile
        T = 0.05  # sheet thickness shown at the eaves
        if roof == "shed_zinc":
            rise = B2 * math.tan(pitch)
            slope_len = math.hypot(B2, rise)
            buf.quad(zmat, P(0, 0, eave), P(A2, 0, eave), P(A2, B2, eave + rise), P(0, B2, eave + rise),
                     [[0, 0], [0, A2 / S], [slope_len / S, A2 / S], [slope_len / S, 0]], ztint)
            buf.quad(zmat, P(0, B2, eave + rise - T), P(A2, B2, eave + rise - T), P(A2, 0, eave - T), P(0, 0, eave - T),
                     [[0, 0], [1, 0], [1, 1], [0, 1]], _shade(ztint, 0.55))
            # fill the gap between wall top and the sloped sheet
            for (x0, y0, z0a), (x1, y1, z1a) in (((0, 0, eave), (0, B2, eave + rise)),
                                                ((A2, B2, eave + rise), (A2, 0, eave))):
                pass
            self._gable_fill(buf, poly, top, eave, rise, o, ua, ub, B2, wall, mode="shed")
            return
        h = (B2 / 2) * math.tan(pitch)
        ridge_z = eave + h
        slope_len = math.hypot(B2 / 2, h)
        if roof == "gable_zinc":
            r0, r1 = 0.0, A2
        else:
            inset = min(B2 / 2, A2 / 2 - 0.01)
            r0, r1 = inset, A2 - inset
        # long slopes
        buf.quad(zmat, P(0, 0, eave), P(A2, 0, eave), P(r1, B2 / 2, ridge_z), P(r0, B2 / 2, ridge_z),
                 [[0, 0], [0, A2 / S], [slope_len / S, r1 / S], [slope_len / S, r0 / S]], ztint)
        buf.quad(zmat, P(A2, B2, eave), P(0, B2, eave), P(r0, B2 / 2, ridge_z), P(r1, B2 / 2, ridge_z),
                 [[0, A2 / S], [0, 0], [slope_len / S, r0 / S], [slope_len / S, r1 / S]], ztint)
        if roof == "hipped_zinc":
            hip_len = math.hypot(r0, h)
            buf.add(zmat, [P(0, B2, eave), P(0, 0, eave), P(r0, B2 / 2, ridge_z)],
                    [[0, B2 / S], [0, 0], [hip_len / S, B2 / 2 / S]], ztint, [[0, 1, 2]])
            buf.add(zmat, [P(A2, 0, eave), P(A2, B2, eave), P(r1, B2 / 2, ridge_z)],
                    [[0, 0], [0, B2 / S], [hip_len / S, B2 / 2 / S]], ztint, [[0, 1, 2]])
        else:
            # gable ends in wall paint
            for x in (0.0, A2):
                xx = min(max(x, oh), A2 - oh)
                pts = [P(xx, oh, top), P(xx, B2 - oh, top), P(xx, B2 / 2, ridge_z - 0.05)]
                if x == 0.0:
                    pts = pts[::-1]
                buf.add("plaster", pts, [[0, 0], [1, 0], [0.5, 0.5]], wall, [[0, 1, 2]])
            # barge boards
        # underside (soffit) so the overhang is not see-through
        under = _shade(ztint, 0.5)
        buf.quad(zmat, P(0, B2, eave - T), P(A2, B2, eave - T), P(A2, 0, eave - T), P(0, 0, eave - T),
                 [[0, 0], [1, 0], [1, 1], [0, 1]], under)
        # fascia board round the eaves (deep eaves on blocks of flats show it from the street)
        if getattr(self, "flats", False) and ceiling is not None:
            fc = _shade(ztint, 0.62)
            corners = [P(0, 0, 0), P(A2, 0, 0), P(A2, B2, 0), P(0, B2, 0)]
            for k in range(4):
                pa, pb = corners[k], corners[(k + 1) % 4]
                Lf = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                buf.quad("paint", (pa[0], pa[1], eave - 0.24), (pb[0], pb[1], eave - 0.24), (pb[0], pb[1], eave + 0.02),
                         (pa[0], pa[1], eave + 0.02), [[0, 0], [Lf, 0], [Lf, 0.1], [0, 0.1]], fc)
        # fill walls up to the eave where the footprint is smaller than the rectangle
        # ridge cap
        if r1 - r0 > 0.1:
            mid = o + ua * ((r0 + r1) / 2) + ub * (B2 / 2)
            box_oriented(buf, zmat, (mid[0], mid[1], ridge_z - 0.06), (r1 - r0 + 0.1, 0.32, 0.1),
                         math.atan2(ua[1], ua[0]), _shade(ztint, 0.8))

    def _shaped_roof(self, buf, poly, top, roof, zmat, ztint, wall, b):
        """Roofs built from the map's own tags (OSM roof:shape, roof:height, roof:direction,
        roof:orientation, as Overture carries them): pyramid, half-hipped, gambrel, mansard, barrel
        (round), dome, onion and cone, and gabled, hipped and skillion roofs with the mapped
        height, ridge direction or slope direction. Rectangle roofs are rings of levels over the
        footprint's oriented rectangle (each level inset from the long sides and, for the hipped
        family, from the ends), joined by sloped faces; round roofs are lathes; pyramids and
        cones fan from the footprint's edge to an apex, so they fit any outline."""
        s = b["style"]
        rh = s.get("roof_height")
        cap_polygon(buf, "concrete", poly, flat(top - 0.01), rgb("#8f8a80"))
        if roof in ("dome", "onion"):
            from .landmark_shapes import dome
            c = poly.centroid
            R = min(math.sqrt(poly.area / math.pi), _inradius(poly)) * 0.98
            cap_polygon(buf, "concrete", poly, flat(top), _shade(ztint, 0.85) if zmat.startswith("zinc") else rgb("#a59f92"))
            dcol = rgb(s["roof_color"]) if str(s.get("roof_color") or "").startswith("#") else rgb("#9aa3a8")
            if roof == "onion":   # an onion dome stands on a drum, narrower than the roof it crowns
                dome(buf, c.x, c.y, top, min(R * 0.55, 4.5), dcol, shape="onion", drum=min(R * 0.35, 2.5),
                     drum_col=_shade(wall, 0.95), finial="none")
            else:
                dome(buf, c.x, c.y, top, R, dcol, shape="low" if R > 9 else "round", finial="none")
            return
        if roof in ("pyramid", "cone"):
            ring = poly.buffer(0.3, join_style="mitre") if roof == "pyramid" else poly
            ext = np.asarray(shapely.geometry.polygon.orient(ring, 1.0).exterior.coords)[:-1]
            c = np.asarray(poly.centroid.coords[0])
            rad = max(float(np.max(np.hypot(*(ext - c).T))), 0.5)
            h = rh or (rad * (1.6 if roof == "cone" else math.tan(math.radians(30))))
            apex = (c[0], c[1], top + h)
            for i in range(len(ext)):
                a, q = ext[i], ext[(i + 1) % len(ext)]
                L = float(np.hypot(*(q - a)))
                sl = math.hypot(rad, h)
                buf.add(zmat, [(a[0], a[1], top - 0.05), (q[0], q[1], top - 0.05), apex],
                        [[0, 0], [L / 1.2, 0], [L / 2.4, sl / 1.2]], ztint, [[0, 1, 2]])
            return
        mrr = poly.minimum_rotated_rectangle
        if mrr.geom_type != "Polygon":
            cap_polygon(buf, "concrete", poly, flat(top), WHITE)
            return
        r = np.asarray(shapely.geometry.polygon.orient(mrr, 1.0).exterior.coords)[:-1]
        e0, e1 = r[1] - r[0], r[2] - r[1]
        if np.hypot(*e0) < np.hypot(*e1):
            r = np.roll(r, -1, axis=0)
            e0, e1 = r[1] - r[0], r[2] - r[1]
        if s.get("roof_across"):   # roof:orientation=across: the ridge runs across the long side
            r = np.roll(r, -1, axis=0)
            e0, e1 = r[1] - r[0], r[2] - r[1]
        if roof == "shed_zinc" and s.get("roof_dir") is not None:
            # roof:direction: the way the slope faces (downhill). The low side is that way.
            d = np.array([math.cos(s["roof_dir"]), math.sin(s["roof_dir"])])
            best = max(range(4), key=lambda k: float(np.dot(_unit(np.roll(r, -k, axis=0)[2] - np.roll(r, -k, axis=0)[1]), -d)))
            r = np.roll(r, -best, axis=0)
            e0, e1 = r[1] - r[0], r[2] - r[1]
        elif s.get("roof_dir") is not None and roof != "shed_zinc":
            # a ridge direction given for a gable or hip: run the ridge that way
            d = np.array([math.cos(s["roof_dir"]), math.sin(s["roof_dir"])])
            if abs(float(np.dot(_unit(e0), d))) < abs(float(np.dot(_unit(e1), d))):
                r = np.roll(r, -1, axis=0)
                e0, e1 = r[1] - r[0], r[2] - r[1]
        A, B = float(np.hypot(*e0)), float(np.hypot(*e1))
        ua, ub = e0 / A, e1 / B
        oh = getattr(self, "eave_oh", 0.45)
        o = r[0] - ua * oh - ub * oh
        A2, B2 = A + 2 * oh, B + 2 * oh
        eave = top - 0.05
        half = B2 / 2
        # levels: (inset from the ends, inset from the long sides, height above the eave)
        if roof == "shed_zinc":
            h = rh or B2 * math.tan(math.radians(9))
            levels, hip = [(0.0, 0.0, 0.0), (0.0, B2, h)], False
        elif roof == "round":
            h = rh or half * 0.7
            levels = [(0.0, half * (1 - math.cos(t)), h * math.sin(t)) for t in np.linspace(0, math.pi / 2, 9)]
            hip = False
        elif roof == "gambrel":
            h = rh or half * math.tan(math.radians(40))
            levels, hip = [(0.0, 0.0, 0.0), (0.0, half * 0.22, h * 0.62), (0.0, half, h)], False
        elif roof == "mansard":
            h = rh or min(3.2, half * 0.9)
            d1 = min(half * 0.3, 1.4)
            levels = [(0.0, 0.0, 0.0), (d1, d1, h * 0.78), (half, half, h)]
            hip = True
        elif roof == "half_hipped":
            h = rh or half * math.tan(math.radians(30))
            levels = [(0.0, 0.0, 0.0), (0.0, half * 0.6, h * 0.6), (half * 0.4, half, h)]
            hip = False
        else:
            pitch = 24 if roof in ("hipped_zinc", "pyramid") else 22
            h = rh or half * math.tan(math.radians(pitch))
            ends = half if roof == "hipped_zinc" else 0.0
            levels, hip = [(0.0, 0.0, 0.0), (ends, half, h)], roof == "hipped_zinc"
        levels = [(min(dx, A2 / 2 - 0.01), dy, z) for dx, dy, z in levels]

        def P(x, y, z):
            q = o + ua * x + ub * y
            return (q[0], q[1], eave + z)

        S = 1.2
        for (dx0, dy0, z0), (dx1, dy1, z1) in zip(levels[:-1], levels[1:]):
            far0, far1 = B2 - dy0, B2 - dy1
            if roof == "shed_zinc":
                far0, far1 = B2, B2
            sl = math.hypot(dy1 - dy0, z1 - z0) if dy1 != dy0 else math.hypot(dx1 - dx0, z1 - z0)
            # the two long slopes (one for a skillion)
            buf.quad(zmat, P(dx0, dy0, z0), P(A2 - dx0, dy0, z0), P(A2 - dx1, dy1, z1), P(dx1, dy1, z1),
                     [[0, dx0 / S], [0, (A2 - dx0) / S], [sl / S, (A2 - dx1) / S], [sl / S, dx1 / S]], ztint)
            if roof != "shed_zinc":
                buf.quad(zmat, P(A2 - dx0, far0, z0), P(dx0, far0, z0), P(dx1, far1, z1), P(A2 - dx1, far1, z1),
                         [[0, (A2 - dx0) / S], [0, dx0 / S], [sl / S, dx1 / S], [sl / S, (A2 - dx1) / S]], ztint)
            # the ends: sloped where the level steps in from the end, else a wall up to the roof
            for x0, x1, sgn in ((dx0, dx1, 1), (A2 - dx0, A2 - dx1, -1)):
                c0 = [P(x0, far0, z0), P(x0, dy0, z0)]
                c1 = [P(x1, far1, z1), P(x1, dy1, z1)]
                if sgn < 0:
                    c0, c1 = c0[::-1], c1[::-1]
                if abs(x1 - x0) > 1e-3 or (dx1 > 0 and hip):
                    esl = math.hypot(x1 - x0, z1 - z0)
                    buf.add(zmat, [c0[0], c0[1], c1[1], c1[0]], [[0, 0], [B2 / S, 0], [B2 / S, esl / S], [0, esl / S]],
                            ztint, [[0, 1, 2], [0, 2, 3]])
                else:
                    xx = min(max(x0, oh), A2 - oh)
                    w0 = [P(xx, far0, z0), P(xx, dy0, z0)]
                    w1 = [P(xx, far1, z1), P(xx, dy1, z1)]
                    if sgn < 0:
                        w0, w1 = w0[::-1], w1[::-1]
                    buf.add("plaster", [w0[0], w0[1], w1[1], w1[0]], [[0, 0], [1, 0], [1, 1], [0, 1]], wall,
                            [[0, 1, 2], [0, 2, 3]])
        dxl, dyl, zl = levels[-1]
        if roof != "shed_zinc" and B2 - 2 * dyl > 0.05 and A2 - 2 * dxl > 0.05:   # a flat top (mansard)
            buf.quad(zmat, P(dxl, dyl, zl), P(A2 - dxl, dyl, zl), P(A2 - dxl, B2 - dyl, zl), P(dxl, B2 - dyl, zl),
                     [[0, 0], [1, 0], [1, 1], [0, 1]], _shade(ztint, 0.9))
        if roof == "shed_zinc":   # close the two side triangles and the high wall
            self._gable_fill(buf, poly, top, eave, h, o, ua, ub, B2, wall, mode="shed")
        # soffit under the overhang
        buf.quad(zmat, P(0, B2, -0.05), P(A2, B2, -0.05), P(A2, 0, -0.05), P(0, 0, -0.05),
                 [[0, 0], [1, 0], [1, 1], [0, 1]], _shade(ztint, 0.5))

    def _gable_fill(self, buf, poly, top, eave, rise, o, ua, ub, B2, wall, mode):
        """For shed roofs: close the triangle between wall top and sheet on the two short sides."""
        ext = np.asarray(poly.exterior.coords)[:-1]
        for i in range(len(ext)):
            a, c = ext[i], ext[(i + 1) % len(ext)]
            ya = float(np.dot(a - o, ub))
            yc = float(np.dot(c - o, ub))
            za = eave + rise * ya / B2 - 0.04
            zc = eave + rise * yc / B2 - 0.04
            if max(za, zc) - top < 0.05:
                continue
            buf.add("plaster", [(*a, top), (*c, top), (*c, max(zc, top)), (*a, max(za, top))],
                    [[0, 0], [1, 0], [1, 1], [0, 1]], wall, [[0, 1, 2], [0, 2, 3]])


# ------------------------------------------------------------------ streets
CAMPUS_LANDUSE = {"university", "college", "education", "school"}


def is_flats(b) -> bool:
    """An ordinary walk-up block of flats (see BuildingMaker._flats_front)."""
    s = b["style"]
    if b.get("recipe") or b.get("landmark"):
        return False
    r = np.random.default_rng(s.get("seed", 1) + 271828)
    return (s.get("flats", True) is not False and s.get("ground_floor") != "shops"
            and 2 <= int(b["floors"]) <= 5 and r.random() < float(s.get("flats_share", 0.8)))


def campus_of(layout):
    camp = [_poly_from(d).buffer(0) for d in layout.get("landuse", []) if d.get("class") in CAMPUS_LANDUSE]
    return shapely.union_all(camp) if camp else None


def facade_kind_for(b, campus=None, flats=None):
    """Which sort of photo facade suits a building (see facades.KINDS), or None to keep the coded
    walls (landmarks, one-storey shop rows)."""
    if b.get("recipe") or b.get("landmark"):
        return None
    s = b["style"]
    floors = max(1, int(b["floors"]))
    flats = is_flats(b) if flats is None else flats
    k = s.get("facade_kind")
    if k:
        return None if k == "none" else k
    if s.get("facade"):  # a facade named for this building (a recipe or an edit)
        return "flats" if flats else "house"
    gf = s.get("ground_floor")
    if flats:
        return "flats"
    if floors >= 2 and campus is not None and campus.contains(Polygon(b["footprint"]).representative_point()):
        return "campus"
    if floors >= 9:
        return "tower"
    if gf == "shops":
        return "shops" if floors >= 2 else None
    if b.get("class") in ("warehouse", "industrial", "shed", "garage", "garages") or (
            gf == "plain" and s.get("roof") == "shed_zinc" and floors <= 2):
        return "warehouse"
    if floors == 1:
        return "bungalow"
    if floors <= 3:
        return "house"
    return "office"
# when the library has no photo of a sort, the nearest sort stands in
FACADE_FALLBACK = {"house": ("flats",), "tower": ("campus", "office"), "office": ("campus", "shops"),
                   "campus": ("office",), "shops": ("office",), "warehouse": ()}


def chunk_of(x, y, frame, size):
    return (int((x - frame[0]) // size), int((y - frame[1]) // size))


def _poly_from(d):
    return Polygon(d["exterior"], d.get("holes") or [])


KERB_PAINT = (rgb("#2a2826"), rgb("#d9d4c6"))
SIDEWALK_TONES = [rgb(c) for c in ("#c9bfae", "#bcb3a3", "#d2cab9", "#b3ab9b", "#c4b8a2")]
CAMPUS_LANDUSE = ("university", "college", "education", "school", "government", "stadium", "pitch",
                  "sports_centre", "recreation", "golf_course", "military", "landmark_grounds")
GREEN_LANDUSE = ("park", "grass", "garden", "recreation_ground", "village_green", "meadow", "cemetery")


def _rng_for(cbox, salt):
    x0, y0, _, _ = cbox.bounds
    return np.random.default_rng(abs(int(x0 * 7 + y0 * 13)) + salt)


def _blob(rng, x, y, r):
    """An irregular patch: a few overlapping circles, softened."""
    parts = [Point(x + rng.uniform(-r, r) * 0.8, y + rng.uniform(-r, r) * 0.8).buffer(rng.uniform(0.3, 0.9) * r, 8)
             for _ in range(6)]
    return shapely.union_all(parts).buffer(0.2).simplify(0.25)


def _grass_area(layout, cbox, ground, roads, bldg_cover=None):
    """Grass in green land use, along road verges in broken stretches, and in patches on open ground."""
    rng = _rng_for(cbox, 17)
    parts = [ _poly_from(d).buffer(0) for d in layout.get("landuse", []) if d.get("class") in GREEN_LANDUSE]
    if ground.is_empty or ground.area < 1:
        return Polygon()
    if layout.get("ground_cover") == "satellite":
        # the satellite photo already says where the ground is green: nothing to guess
        return shapely.union_all(parts).intersection(ground) if parts else Polygon()
    minx, miny, maxx, maxy = ground.bounds
    n = int(ground.area / 260)
    for _ in range(min(n // 3, 20)):
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if ground.contains(Point(x, y)):
            parts.append(_blob(rng, x, y, rng.uniform(1.5, 4.5)))
    # a spacious chunk (campus, estates, government grounds) is lawn wherever nothing is built
    # or paved, with worn paths and bare patches; dense market chunks keep the bare earth
    # only grounds that really are kept green: campus, government and sports grounds. Lagos
    # neighbourhoods are built wall to wall, and their open bits are bare earth and concrete.
    campus = [_poly_from(d).buffer(0) for d in layout.get("landuse", []) if d.get("class") in CAMPUS_LANDUSE]
    if bldg_cover is not None and bldg_cover < 0.22 and campus:
        lawn = ground.intersection(shapely.union_all(campus)).difference(roads.buffer(0.8))
        worn = [_blob(rng, rng.uniform(minx, maxx), rng.uniform(miny, maxy), rng.uniform(2.0, 5.0))
                for _ in range(min(25, int(ground.area / 1500)))]
        if worn:
            lawn = lawn.difference(shapely.union_all(worn))
        parts.append(lawn)
    verge = roads.buffer(2.4).intersection(ground)
    if not verge.is_empty:
        breaks = [_blob(rng, rng.uniform(minx, maxx), rng.uniform(miny, maxy), rng.uniform(6, 12))
                  for _ in range(max(1, int(cbox.area / 900)))]
        parts.append(verge.intersection(shapely.union_all(breaks)))
    if not parts:
        return Polygon()
    return shapely.union_all(parts).intersection(ground)


GRASS_CLUMPS = ("grass_medium_02.glb", "grass_medium_01.glb", "grass_medium_02.glb")
WEEDS = ("weed_plant_02.glb", "nettle_plant.glb", "grass_medium_02.glb")


def _scatter_plants(grass, bare, cbox, zf, extra, grass_density=0.9, weed_density=0.05, cap=3000):
    rng = _rng_for(cbox, 31)
    for area, files, dens, smin, smax in ((grass, GRASS_CLUMPS, grass_density, 0.8, 1.5),
                                         (bare, WEEDS, weed_density, 0.6, 1.1)):
        if area is None or area.is_empty:
            continue
        n = min(cap, int(area.area * dens))
        if n <= 0:
            continue
        x0, y0, x1, y1 = area.bounds
        pts = []
        prepared = shapely.prepared.prep(area)
        tries = 0
        while len(pts) < n and tries < n * 8:
            k = max(64, n - len(pts)) * 2
            xs, ys = rng.uniform(x0, x1, k), rng.uniform(y0, y1, k)
            tries += k
            for x, y in zip(xs, ys):
                if prepared.contains(Point(x, y)):
                    pts.append((x, y))
                    if len(pts) >= n:
                        break
        if not pts:
            continue
        arr = np.asarray(pts)
        zs = zf(arr[:, 0], arr[:, 1])
        for (x, y), z in zip(pts, zs):
            sc = float(rng.uniform(smin, smax))
            extra.append({"kind": "grass_clump", "file": str(files[int(rng.integers(len(files)))]),
                          "x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z) - 0.02, 3),
                          "heading": round(float(rng.uniform(0, 6.283)), 3), "scale": round(sc, 2)})


LAWN_TREES = ("tree_a.glb", "tree_b.glb", "tree_c.glb", "tree_a.glb", "tree_young.glb", "palm_a.glb", "palm_royal.glb")


def _scatter_trees(layout, lawn, bldg, paved, cbox, zf, extra, per_m2=1 / 170.0, cap=110):
    """Shade trees and palms across open lawns, as on Lagos campuses and estates: clear of
    buildings, roads and the trees already there."""
    if lawn is None or lawn.is_empty or layout.get("canopy_trees"):
        return  # trees already stand where the canopy map shows them
    keep = lawn
    if not bldg.is_empty:
        keep = keep.difference(bldg.buffer(5.0))
    if not paved.is_empty:
        keep = keep.difference(paved.buffer(2.5))
    if keep.is_empty:
        return
    rng = _rng_for(cbox, 53)
    have = [(p["x"], p["y"]) for k in ("tree", "palm") for p in (layout.get("props") or {}).get(k, [])
            if cbox.buffer(10).contains(Point(p["x"], p["y"]))]
    n = min(cap, int(keep.area * per_m2))
    prepared = shapely.prepared.prep(keep)
    x0, y0, x1, y1 = keep.bounds
    pts = []
    for _ in range(n * 12):
        if len(pts) >= n:
            break
        x, y = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
        if not prepared.contains(Point(x, y)):
            continue
        if any((x - a) ** 2 + (y - b) ** 2 < 36 for a, b in have + pts):
            continue
        pts.append((x, y))
    if not pts:
        return
    arr = np.asarray(pts)
    zs = zf(arr[:, 0], arr[:, 1])
    for (x, y), z in zip(pts, zs):
        f = LAWN_TREES[int(rng.integers(len(LAWN_TREES)))]
        extra.append({"kind": "palm" if f.startswith("palm") else "tree", "file": f,
                      "x": round(x, 2), "y": round(y, 2), "z": round(float(z), 3),
                      "heading": round(float(rng.uniform(0, 6.283)), 3), "scale": round(float(rng.uniform(0.85, 1.25)), 2)})


def streets_for_chunk(layout, cbox: Polygon, terr, buf: Buf, detail: int = 0):
    """Ground, water, roads, sidewalks with open drains, potholes, compound fences, lane marks.
    Returns extra props (gates in the fences) for the chunk.
    The style pack's street_rules switch the regional parts on and off (open drains, potholes,
    sand on the road edges, compound walls), so New York or Dubai do not get Lagos streets."""
    rules = layout.get("street_rules") or {}
    zf = terr
    extra = []

    def drape(off):
        return lambda x, y: zf(x, y) + off

    def each(key):
        for d in layout[key]:
            p = _poly_from(d)
            if not p.is_valid:
                p = p.buffer(0)
            g = p.intersection(cbox)
            for q in getattr(g, "geoms", [g]):
                if q.geom_type == "Polygon" and q.area > 0.05:
                    yield shapely.segmentize(q, 5.0)

    # Surfaces are cut into 10 m cells so every piece follows the terrain closely: one big
    # triangulated road would cut through bumps and let the ground show through it.
    def cells(q, step=None):
        # ground follows the terrain in cells; far copies use bigger cells (fewer triangles)
        step = step or (10.0, 10.0, 25.0, 40.0)[min(detail, 3)]
        minx, miny, maxx, maxy = q.bounds
        xs = np.arange(np.floor(minx / step) * step, maxx, step)
        ys = np.arange(np.floor(miny / step) * step, maxy, step)
        X, Y = np.meshgrid(xs, ys)
        boxes = shapely.box(X.ravel(), Y.ravel(), X.ravel() + step, Y.ravel() + step)
        for g in shapely.intersection(boxes, q):
            for piece in getattr(g, "geoms", [g]):
                if piece.geom_type == "Polygon" and piece.area > 0.01:
                    yield piece

    def surface(key, mat, off, col, uvscale):
        for q in each(key):
            if key == "roads" and drives:
                q = q.difference(shapely.union_all(drives))  # the entrance drive is laid by precinct.py
                if q.is_empty:
                    continue
            for piece in cells(q):
                cap_polygon(buf, mat, piece, drape(off), col, uvscale=uvscale)

    water = shapely.union_all([_poly_from(d) for d in layout["water"]]) if layout["water"] else Polygon()
    # open sea (a region pack's "sea" rule): a sand beach slopes into water that pales near the
    # shore and deepens offshore, instead of a lagoon's concrete embankment
    sea_cfg = rules.get("sea") or None
    sea_u = shapely.union_all([_poly_from(d).buffer(0) for d in layout.get("sea") or []]) \
        if sea_cfg and layout.get("sea") else Polygon()
    shore = Polygon()
    if not sea_u.is_empty:
        fx0, fy0, fx1, fy1 = layout["frame"]
        fbox = shapely.box(fx0, fy0, fx1, fy1)
        land = fbox.difference(water.buffer(0.5)) if not water.is_empty else fbox
        # the shore is where the sea meets land: not the frame's cut edge, not a canal mouth
        shore = sea_u.boundary.intersection(land.buffer(1.5)).difference(fbox.exterior.buffer(1.0))
    beach_w = float((sea_cfg or {}).get("beach_width", 40.0))
    pool_u = shapely.union_all([_poly_from(d).buffer(0) for d in layout.get("pools") or []]) \
        if rules.get("pool_water") and layout.get("pools") else Polygon()
    paved = shapely.union_all([_poly_from(d).buffer(0) for k in ("roads", "walkways", "sidewalks")
                               for d in layout[k]]) if any(layout[k] for k in ("roads", "walkways", "sidewalks")) else Polygon()
    ground = cbox.difference(water).difference(paved)
    # an entrance's own drive (precinct.py) lays its asphalt there: no ground or grass under it
    drives = [Polygon(b["landmark"]["precinct"]["corridor"]["exterior"]).buffer(0.2) for b in layout["buildings"]
              if (b.get("landmark") or {}).get("precinct")]
    if drives:
        ground = ground.difference(shapely.union_all(drives))
    # a landmark kit that draws its own floor (a stadium's pitch) keeps the ground out
    from .landmark_shapes import BODYLESS
    own = [Polygon(b["footprint"]).buffer(-0.5) for b in layout["buildings"]
           if ((b.get("landmark") or {}).get("shape") or {}).get("kit") in BODYLESS]
    if own:
        ground = ground.difference(shapely.union_all(own))
    roads_u = shapely.union_all([_poly_from(d).buffer(0) for d in layout["roads"]]) if layout["roads"] else Polygon()
    near = cbox.buffer(6)
    bfp = [Polygon(b["footprint"]) for b in layout["buildings"]]
    bfp = [q for q in bfp if q.intersects(near)]
    bldg = shapely.union_all(bfp) if bfp else Polygon()
    cover = bldg.intersection(cbox).area / max(cbox.area, 1.0) if not bldg.is_empty else 0.0
    grass = _grass_area(layout, cbox, ground.difference(bldg.buffer(0.3)), roads_u, bldg_cover=cover)
    if not shore.is_empty and not grass.is_empty:
        grass = grass.difference(shore.buffer(beach_w * 0.8))
    # bare laterite and sand everywhere; grass lies over it as a cut-out layer, so worn holes and
    # ragged edges show the earth beneath, as on Lagos verges and compounds
    # ground follows a fine terrain grid (open land, dunes) with cells as small as the grid
    cell_step = min(10.0, float((layout.get("terrain_grid") or {}).get("step", 10.0)))
    g_us = 28.0 if layout.get("open_land") else 10.0   # open sand: a larger scan repeat hides the tiling
    for g_, mat, us, off in ((ground, "ground", g_us, -0.02), (grass, "grass", 8.0, -0.008)):
        for gpart in getattr(g_, "geoms", [g_]):
            if gpart.geom_type != "Polygon" or gpart.area < 0.05:
                continue
            for piece in cells(gpart, step=cell_step * (1, 1, 2.5, 4)[min(detail, 3)]):
                cap_polygon(buf, mat, piece, drape(off), WHITE, uvscale=us)
    # real scanned grass clumps and weeds (Poly Haven models) stand in the grass and dot the bare
    # earth, so verges read as grass and not as a painted floor
    # 3D clumps only where a camera on the street sees them (within 7 m of paving); far lawn is
    # the scanned texture alone, which keeps big campuses light
    near_paved = paved.buffer(7.0) if not paved.is_empty else Polygon()
    _scatter_plants(grass.intersection(near_paved) if not near_paved.is_empty else grass,
                    ground.difference(bldg.buffer(0.6)).difference(grass).intersection(near_paved)
                    if not near_paved.is_empty else Polygon(), cbox, zf, extra,
                    weed_density=float(rules.get("weed_density", 0.05)))
    if cover < 0.22:
        _scatter_trees(layout, grass, bldg, paved, cbox, zf, extra)
    # slow variation over tens of metres: redder earth, paler dust, greyer worn patches; grass
    # greener in damp spots and sun-dried elsewhere
    g_tones = tuple(rules.get("ground_tones") or ("#dedad3", "#d6cfc6", "#cfccc7"))
    for mat, tones in (("ground", g_tones), ("grass", ("#f2f4e6", "#d9d3b0", "#c9d6a8"))):
        if not buf.v[mat]:
            continue
        verts = np.concatenate(buf.v[mat])
        x, y = verts[:, 0], verts[:, 1]
        n1 = np.clip((np.sin(x * 0.043 + 1.3) * np.cos(y * 0.037 - 0.4) + 0.5 * np.sin((x + y) * 0.11)) * 0.4 + 0.5, 0, 1)
        n2 = np.clip((np.sin(x * 0.071 - 2.1) * np.sin(y * 0.059 + 0.7) + 0.4 * np.cos((x - y) * 0.13)) * 0.45 + 0.4, 0, 1)
        c0, c1, c2 = (np.asarray(rgb(t)) for t in tones)
        cols = c0 * (1 - n1)[:, None] + c1 * n1[:, None]
        cols = cols * (1 - n2 * 0.6)[:, None] + c2 * (n2 * 0.6)[:, None]
        sizes = [len(v) for v in buf.v[mat]]
        buf.c[mat] = list(np.split(cols.astype(np.float32), np.cumsum(sizes)[:-1]))
    # water sits a little below the lowest ground on its shore, and a concrete embankment closes
    # the gap between the cut ground and the water, so no dark slit shows around ponds and lagoons
    sea_shores = []
    for d in layout["water"]:
        wp = _poly_from(d)
        if not wp.is_valid:
            wp = wp.buffer(0)
        if not wp.intersects(cbox):
            continue
        rim = np.asarray(shapely.segmentize(wp.exterior, 3.0).coords)
        zl = float(np.min(zf(rim[:, 0], rim[:, 1]))) - 0.6
        g = wp.intersection(cbox)
        if not sea_u.is_empty and sea_u.intersection(wp).area > 0.5 * wp.area:
            # the sea: level with the lowest tenth of its shore, a sand slope under the waterline
            zl = float(np.percentile(zf(rim[:, 0], rim[:, 1]), 10)) - 0.45
            line = shore.intersection(wp.buffer(1.5)) if not shore.is_empty else Polygon()
            if line.is_empty:  # no land along this water inside the frame: open sea only
                line = shapely.Point(1e7, 1e7)
            sea_shores.append(line)
            slope_w = 12.0

            def slope_z(x, y, line=line, zl=zl):
                dd = shapely.distance(shapely.points(x, y), line)
                t = np.clip(dd / slope_w, 0, 1)
                return (1 - t) * zf(x, y) + t * (zl - 1.2)
            band = g.intersection(line.buffer(slope_w + 2.0)) if line.geom_type != "Point" else Polygon()
            for q in getattr(band, "geoms", [band]):
                if q.geom_type == "Polygon" and q.area > 0.05:
                    for piece in cells(q, 3.0):
                        cap_polygon(buf, "ground", piece, slope_z, WHITE, uvscale=10.0)
            for q in getattr(g, "geoms", [g]):
                if q.geom_type == "Polygon" and q.area > 0.05:
                    for piece in cells(q, 6.0):
                        cap_polygon(buf, "sea", piece, flat(zl), WHITE, uvscale=20.0)
            continue
        if not pool_u.is_empty and pool_u.intersection(wp).area > 0.5 * wp.area:
            # a swimming pool: clear blue a hand's depth below the coping, light stone rim
            zl = float(np.min(zf(rim[:, 0], rim[:, 1]))) - 0.25
            for q in getattr(g, "geoms", [g]):
                if q.geom_type == "Polygon" and q.area > 0.05:
                    cap_polygon(buf, "pool", q, flat(zl), WHITE, uvscale=4.0)
            for ring in [wp.exterior] + list(wp.interiors):
                seg = LineString(ring.coords).intersection(cbox)
                for ls in getattr(seg, "geoms", [seg]):
                    if ls.geom_type != "LineString":
                        continue
                    c = np.asarray(ls.coords)
                    for i in range(len(c) - 1):
                        a, b = c[i], c[i + 1]
                        L = float(np.hypot(*(b - a)))
                        if L < 1e-3:
                            continue
                        za, zb = float(zf(a[0:1], a[1:2])[0]), float(zf(b[0:1], b[1:2])[0])
                        for p0, p1, z0, z1 in ((a, b, za, zb), (b, a, zb, za)):
                            buf.quad("concrete", (*p0, zl - 0.1), (*p1, zl - 0.1), (*p1, z1 + 0.06), (*p0, z0 + 0.06),
                                     [[0, 0], [L / 3, 0], [L / 3, 0.3], [0, 0.3]], rgb("#e4e0d6"))
            continue
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and q.area > 0.05:
                cap_polygon(buf, "water", shapely.segmentize(q, 5.0), flat(zl), WHITE, uvscale=20.0)
        for ring in [wp.exterior] + list(wp.interiors):
            seg = shapely.segmentize(LineString(ring.coords), 4.0).intersection(cbox)
            for ls in getattr(seg, "geoms", [seg]):
                if ls.geom_type != "LineString":
                    continue
                c = np.asarray(ls.coords)
                for i in range(len(c) - 1):
                    a, b = c[i], c[i + 1]
                    L = float(np.hypot(*(b - a)))
                    if L < 1e-3:
                        continue
                    za, zb = float(zf(a[0:1], a[1:2])[0]), float(zf(b[0:1], b[1:2])[0])
                    for p0, p1, z0, z1 in ((a, b, za, zb), (b, a, zb, za)):  # both faces: ring direction varies
                        buf.quad("concrete", (*p0, zl - 0.4), (*p1, zl - 0.4), (*p1, z1 + 0.05), (*p0, z0 + 0.05),
                                 [[0, 0], [L / 3, 0], [L / 3, 0.4], [0, 0.4]], rgb("#8d877b"))
    if sea_shores:
        line = shapely.union_all(sea_shores)
        sh = rgb(sea_cfg.get("shallow", "#6fc2bd")); dp = rgb(sea_cfg.get("deep", "#1e5e74"))
        fm = rgb(sea_cfg.get("foam", "#e6efe9")); sd = rgb(sea_cfg.get("sand", "#e6d6b4"))
        if buf.v["sea"]:
            v = np.concatenate(buf.v["sea"])
            dd = shapely.distance(shapely.points(v[:, 0], v[:, 1]), line)
            t = np.clip(dd / float(sea_cfg.get("depth_run", 60.0)), 0, 1) ** 0.7
            cols = sh[None] * (1 - t)[:, None] + dp[None] * t[:, None]
            f = np.clip(1 - dd / 2.5, 0, 1) * 0.7  # a pale wash where the waves break
            cols = cols * (1 - f)[:, None] + fm[None] * f[:, None]
            sizes = [len(a) for a in buf.v["sea"]]
            buf.c["sea"] = list(np.split(cols.astype(np.float32), np.cumsum(sizes)[:-1]))
        if buf.v["ground"]:
            v = np.concatenate(buf.v["ground"])
            old = np.concatenate(buf.c["ground"])
            dd = shapely.distance(shapely.points(v[:, 0], v[:, 1]), line)
            w = np.clip(1 - (dd - 0.6 * beach_w) / (0.4 * beach_w), 0, 1)
            ripple = 0.96 + 0.04 * np.sin(v[:, 0] * 0.9 + v[:, 1] * 0.4)
            cols = old * (1 - w)[:, None] + (sd[None] * ripple[:, None]) * w[:, None]
            cols[:, 3] = 1.0
            sizes = [len(a) for a in buf.v["ground"]]
            buf.c["ground"] = list(np.split(cols.astype(np.float32), np.cumsum(sizes)[:-1]))
    surface("roads", "asphalt", 0.02, WHITE, 6.0)
    # sand blown and washed onto the road edges, thickest by the kerb
    far = detail >= 2   # seen from 600 m and more: no sand drifts, kerb faces, drain walls or potholes
    if not roads_u.is_empty and rules.get("road_dust", True) and not far:
        rc = roads_u.intersection(cbox)
        for w_, off in ((0.7, 0.03),):
            edge = rc.difference(roads_u.buffer(-w_))
            for eq in getattr(edge, "geoms", [edge]):
                if eq.geom_type == "Polygon" and eq.area > 0.05:
                    for piece in cells(shapely.segmentize(eq, 5.0)):
                        cap_polygon(buf, "dust", piece, drape(off), WHITE, uvscale=7.0 if w_ > 1 else 5.0)
    surface("walkways", "paving", 0.06, rgb("#c9c2b4"), 3.0)
    # open drains: the 0.6 m of sidewalk next to the road is a concrete channel with dark water,
    # bridged now and then by cover slabs, as along most Lagos streets
    drng = _rng_for(cbox, 29)
    road_edge = roads_u.buffer(0.75) if rules.get("open_drains", True) else Polygon()
    side_tones = [rgb(c) for c in rules["sidewalk_tones"]] if rules.get("sidewalk_tones") else SIDEWALK_TONES
    for q in each("sidewalks"):
        drain = q.intersection(road_edge)
        walk = q.difference(road_edge) if not drain.is_empty else q
        for wq in getattr(walk, "geoms", [walk]):
            if wq.geom_type == "Polygon" and wq.area > 0.02:
                for piece in cells(wq):
                    # worn, stained concrete, a little different slab to slab, with sand in places
                    cap_polygon(buf, "paving", piece, drape(0.16), side_tones[int(drng.integers(len(side_tones)))],
                                uvscale=3.0)
                    if rules.get("sidewalk_dust", True) and not far:
                        cap_polygon(buf, "dust", piece, drape(0.168), WHITE, uvscale=6.0)
        for dq in getattr(drain, "geoms", [drain]):
            if dq.geom_type != "Polygon" or dq.area < 0.05:
                continue
            for piece in cells(dq):
                cap_polygon(buf, "water", piece, drape(-0.24), WHITE, uvscale=20.0)
                cap_polygon(buf, "concrete", piece, drape(-0.32), rgb("#4a463e"), uvscale=3.0)
            if far:
                continue
            for ring in [dq.exterior] + list(dq.interiors):
                c = np.asarray(ring.coords)
                for i in range(len(c) - 1):
                    a, b = c[i], c[i + 1]
                    L = float(np.hypot(*(b - a)))
                    if L < 1e-3:
                        continue
                    za, zb = float(zf(a[0:1], a[1:2])[0]), float(zf(b[0:1], b[1:2])[0])
                    # the road-side wall stops at road level so the channel reads from the street
                    top = 0.03 if roads_u.distance(Point(*(a + b) / 2)) < 0.05 else 0.16
                    for p0, p1, z0_, z1_ in ((a, b, za, zb), (b, a, zb, za)):
                        buf.quad("concrete", (*p0, z0_ - 0.34), (*p1, z1_ - 0.34), (*p1, z1_ + top), (*p0, z0_ + top),
                                 [[0, 0], [L / 3, 0], [L / 3, 0.2], [0, 0.2]], rgb("#77716a"))
            # cover slabs every few metres along the channel
            mrr = dq.minimum_rotated_rectangle
            if mrr.geom_type != "Polygon":
                continue
            rc = np.asarray(mrr.exterior.coords)[:4]
            e1, e2 = rc[1] - rc[0], rc[2] - rc[1]
            axis, wid = (e1, float(np.hypot(*e2))) if np.hypot(*e1) >= np.hypot(*e2) else (e2, float(np.hypot(*e1)))
            La = float(np.hypot(*axis))
            if La < 2 or wid > 1.6:
                continue
            ax = axis / La
            heading = math.atan2(ax[1], ax[0])
            ctr = np.asarray(mrr.centroid.coords[0])
            t = -La / 2 + float(drng.uniform(1, 5))
            while t < La / 2 - 0.5:
                pnt = ctr + ax * t
                if dq.buffer(0.05).contains(Point(*pnt)) and drng.random() < 0.55:
                    z = float(zf(pnt[0:1], pnt[1:2])[0])
                    box_oriented(buf, "concrete", (pnt[0], pnt[1], z + 0.06), (0.9, wid + 0.2, 0.1), heading,
                                 rgb("#8f897e"), uvscale=1.0)
                t += float(drng.uniform(3.5, 9.0))
    for q in (each("sidewalks") if not far else []):
        q = shapely.geometry.polygon.orient(q, 1.0)
        # many Lagos kerbs are painted in black and white blocks, the paint worn and dusty
        striped = drng.random() < 0.55 and rules.get("kerb_paint", True)
        # kerb faces: with ccw shells and cw holes the outside is always on the right
        for ring in [q.exterior] + list(q.interiors):
            c = np.asarray(ring.coords)
            for i in range(len(c) - 1):
                a, b = c[i], c[i + 1]
                L = float(np.hypot(*(b - a)))
                if L < 1e-3:
                    continue
                if roads_u.distance(Point(*(a + b) / 2)) < 0.05 and q.intersection(road_edge).area > 0.05:
                    continue  # this edge is the open drain's lip, drawn with the drain
                za, zb = float(zf(a[0:1], a[1:2])[0]), float(zf(b[0:1], b[1:2])[0])
                near_road = roads_u.distance(Point(*(a + b) / 2)) < 0.3
                if not (striped and near_road):
                    buf.quad("concrete", (*a, za - 0.05), (*b, zb - 0.05), (*b, zb + 0.16), (*a, za + 0.16),
                             [[0, 0], [L / 3, 0], [L / 3, 0.07], [0, 0.07]], rgb("#a8a397"))
                    continue
                n_ = max(1, int(round(L / 1.0)))
                for k in range(n_):
                    t0, t1 = k / n_, (k + 1) / n_
                    pa, pb = a + (b - a) * t0, a + (b - a) * t1
                    z0_, z1_ = za + (zb - za) * t0, za + (zb - za) * t1
                    col = KERB_PAINT[(k + int(a[0] * 7)) % 2]
                    buf.quad("concrete", (*pa, z0_ - 0.05), (*pb, z1_ - 0.05), (*pb, z1_ + 0.16), (*pa, z0_ + 0.16),
                             [[t0 * L / 3, 0], [t1 * L / 3, 0], [t1 * L / 3, 0.07], [t0 * L / 3, 0.07]], col)
    # potholes on the smaller streets: ragged patches of wet laterite, some holding water
    prng = _rng_for(cbox, 41)
    for r in (layout["road_lines"] if rules.get("potholes", True) and not far else []):
        if r["class"] not in ("residential", "unclassified", "tertiary", "service"):
            continue
        line = LineString(r["coords"])
        if not line.intersects(cbox):
            continue
        n = prng.poisson(1.4 * line.length / 100)
        for _ in range(n):
            d = prng.uniform(0, line.length)
            pt = line.interpolate(d)
            q2 = line.interpolate(min(d + 1, line.length))
            h = math.atan2(q2.y - pt.y, q2.x - pt.x)
            off = prng.uniform(-r["width"] / 2 + 0.9, r["width"] / 2 - 0.9) if r["width"] > 2 else 0
            x, y = pt.x - math.sin(h) * off, pt.y + math.cos(h) * off
            if not cbox.contains(Point(x, y)) or not roads_u.contains(Point(x, y)):
                continue
            rad = prng.uniform(0.35, 1.2)
            k = 14
            ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
            rr = rad * (0.65 + 0.35 * prng.random(k)) * np.array([1.0 if i % 2 else 0.85 for i in range(k)])
            sx = 1.0 + prng.uniform(0, 0.8)
            ca, sa = math.cos(h), math.sin(h)
            pts = [(x + (np.cos(t) * sx * ca - np.sin(t) * sa) * r_, y + (np.cos(t) * sx * sa + np.sin(t) * ca) * r_)
                   for t, r_ in zip(ang, rr)]
            ph = Polygon(pts).buffer(0)
            ph = ph.intersection(roads_u)
            for pq in getattr(ph, "geoms", [ph]):
                if pq.geom_type == "Polygon" and pq.area > 0.05:
                    cap_polygon(buf, "ground", pq, drape(0.026), rgb("#4a3626"), uvscale=2.0)

    # compound fences: block walls along the back of the sidewalk where no building stands,
    # with an iron gate in longer runs
    frng = _rng_for(cbox, 53)
    # keep the photo-matched fronts open to view
    heroes = [Polygon(b["footprint"]).buffer(14) for b in layout["buildings"] if b.get("recipe")]
    hero_zone = shapely.union_all(heroes) if heroes else Polygon()
    # never wall off a row of shops
    shopb = [Polygon(b["footprint"]).buffer(15) for b in layout["buildings"]
             if (b.get("style") or {}).get("ground_floor") == "shops" and Polygon(b["footprint"]).intersects(near)]
    hero_zone = shapely.union_all([hero_zone] + shopb) if shopb else hero_zone
    tints = [rgb(c) for c in rules.get("wall_tints", ["#e8e2d4", "#d9c9a8", "#c8d2d4", "#d8b99a", "#b9c2a4"])]
    for d in (layout["sidewalks"] if rules.get("compound_walls", True) else []):
        sp = _poly_from(d)
        if not sp.is_valid:
            sp = sp.buffer(0)
        if not sp.intersects(cbox):
            continue
        for ring in [getattr(g, "exterior", None) for g in getattr(sp, "geoms", [sp])]:
            if ring is None:
                continue
            ln = shapely.segmentize(LineString(ring.coords), 1.0).intersection(cbox)
            tint = tints[int(frng.integers(len(tints)))]
            for ls in getattr(ln, "geoms", [ln]):
                if ls.geom_type != "LineString":
                    continue
                c = np.asarray(ls.coords)
                run = []
                for i in range(len(c) - 1):
                    a, b = c[i], c[i + 1]
                    L = float(np.hypot(*(b - a)))
                    m = Point(*(a + b) / 2)
                    ok = L > 1e-3 and roads_u.distance(m) > 0.9 and bldg.distance(m) > 2.2 and not water.contains(m) \
                        and not hero_zone.contains(m)
                    if ok:
                        v = (b - a) / L
                        nr = np.array([-v[1], v[0]])
                        back = Point(*((a + b) / 2 + nr * 1.0))
                        back2 = Point(*((a + b) / 2 - nr * 1.0))
                        # the side away from the road must be open ground (not paved, not water)
                        if roads_u.distance(back) < roads_u.distance(back2):
                            nr = -nr
                            back = back2
                        deep = Point(*((a + b) / 2 + nr * 8.0))
                        # a compound: open yard behind the wall with a house a few metres in
                        ok = (not paved.contains(back) and not water.contains(back)
                              and bldg.distance(deep) < 10.0)
                    if ok:
                        run.append((a, b, nr))
                    if (not ok or i == len(c) - 2) and run:
                        _fence_run(buf, run, zf, tint, frng, extra, rules)
                        run = []

    # walls round landmark grounds, with an iron gate where they come closest to the road
    for fz in layout.get("fences", []):
        c = np.asarray(fz["coords"], dtype=float)
        if len(c) < 2 or not LineString(c).intersects(cbox):
            continue
        poly_ = Polygon(c) if len(c) >= 4 else None
        gi = fz.get("gate")
        run = []
        tint = rgb("#e6e1d4")
        for i in range(len(c) - 1):
            a, b = c[i], c[i + 1]
            m = Point(*(a + b) / 2)
            L = float(np.hypot(*(b - a)))
            if L < 1e-3 or not cbox.contains(m):
                continue
            wide = 2 if fz.get("entrance") else 1
            if gi is not None and abs(i - gi) <= wide:        # the gate opening
                if fz.get("entrance") and abs(i - gi) == wide:
                    # gate pillars either side of the way in, the gate itself slid open along the wall
                    v = (b - a) / L
                    nr = np.array([-v[1], v[0]])
                    if poly_ is not None and poly_.contains(Point(*(np.asarray(m.coords[0]) + nr * 0.5))):
                        nr = -nr
                    end = a if i > gi else b
                    pz = float(zf(end[0:1], end[1:2])[0]) + 0.1
                    hd = math.atan2(v[1], v[0])
                    box_oriented(buf, "plaster", (end[0], end[1], pz), (0.7, 0.7, 2.7), hd, _shade(tint, 0.92), uvscale=2.0)
                    box_oriented(buf, "concrete", (end[0], end[1], pz + 2.7), (0.85, 0.85, 0.12), hd, rgb("#a9a397"))
                    if i > gi:
                        far = b + v * 0.0
                        mid_l = (a + far) / 2 - nr * 0.55
                        gz = float(zf(mid_l[0:1], mid_l[1:2])[0]) + 0.16
                        extra.append({"kind": "iron_gate", "file": "iron_gate.glb", "x": round(float(mid_l[0]), 3),
                                      "y": round(float(mid_l[1]), 3), "z": round(gz, 3),
                                      "heading": round(math.atan2(-nr[1], -nr[0]), 4), "scale": [1.0, 3.0 / 2.92, 2.1 / 2.9]})
                    _fence_piece(buf, a, b, nr, zf, tint)
                    continue
                if fz.get("entrance"):
                    continue
                if i == gi:
                    v = (b - a) / L
                    nr = np.array([-v[1], v[0]])
                    if poly_ is not None and poly_.contains(Point(*(np.asarray(m.coords[0]) + nr * 0.5))):
                        nr = -nr
                    gz = float(zf(np.array([m.x]), np.array([m.y]))[0]) + 0.16
                    extra.append({"kind": "iron_gate", "file": "iron_gate.glb", "x": round(m.x, 3), "y": round(m.y, 3),
                                  "z": round(gz, 3), "heading": round(math.atan2(-nr[1], -nr[0]), 4),
                                  "scale": [1.0, 3.0 / 2.92, 2.1 / 2.9]})
                continue
            v = (b - a) / L
            nr = np.array([-v[1], v[0]])
            if poly_ is not None and poly_.contains(Point(*(np.asarray(m.coords[0]) + nr * 0.5))):
                nr = -nr
            _fence_piece(buf, a, b, nr, zf, tint)

    _road_markings(layout, cbox, zf, buf)

    if rules.get("villa_pools"):
        _villa_yards(layout, cbox, zf, buf, paved, rules["villa_pools"])
    return extra

MARKED = ("primary", "secondary", "tertiary", "trunk")
ZEBRA = ("primary", "secondary", "trunk")


def _villa_yards(layout, cbox, zf, buf, paved, spec):
    """Gulf villa plots: a pool with its paved surround and a patch of lawn in the back yard,
    on the side of the house away from the street. Its own rng per building, so other
    regions and the rest of the chunk draw what they drew before."""
    blds = [(b, Polygon(b["footprint"])) for b in layout["buildings"]]
    bu = shapely.union_all([p.buffer(0.9) for _, p in blds]) if blds else Polygon()
    keep_out = bu.union(paved.buffer(1.8))
    for b, poly in blds:
        c = poly.centroid
        if not cbox.contains(c) or b.get("landmark") or b["style"].get("ground_floor") == "shops":
            continue
        if int(b["floors"]) > spec.get("max_floors", 2) or not (spec.get("min_area", 110) <= poly.area <= spec.get("max_area", 900)):
            continue
        r = np.random.default_rng(int(b["style"].get("seed", 1)) + 982451653)
        if r.random() > spec.get("chance", 0.55):
            continue
        # away from the street: the far side from the nearest paving
        near = shapely.ops.nearest_points(c, paved)[1] if not paved.is_empty else None
        if near is None or near.distance(c) < 1e-3:
            continue
        v = np.array([c.x - near.x, c.y - near.y]); v /= np.hypot(*v)
        heading = math.atan2(v[1], v[0])
        pl, pw = float(r.uniform(5.5, 9.0)), float(r.uniform(3.0, 4.2))
        mrr = poly.minimum_rotated_rectangle
        reach = max(mrr.bounds[2] - mrr.bounds[0], mrr.bounds[3] - mrr.bounds[1]) / 2
        for dist in np.arange(reach * 0.6, reach + 9, 1.0):
            pc = np.array([c.x, c.y]) + v * dist
            side = np.array([-v[1], v[0]])
            # long side across the yard
            corners = [pc + v * (pw / 2 + 0.6) * sa + side * (pl / 2 + 0.6) * sb
                       for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            rect = Polygon(corners)
            if cbox.contains(rect) and not keep_out.intersects(rect):
                z = float(zf(np.array([pc[0]]), np.array([pc[1]]))[0]) if callable(zf) else 0.0
                lawn = rect.buffer(2.5, join_style="mitre").difference(keep_out).intersection(cbox)
                for q in getattr(lawn, "geoms", [lawn]):
                    if q.geom_type == "Polygon" and q.area > 1:
                        cap_polygon(buf, "grass", q, lambda x, y, z=z: z + 0.05 + 0 * x, rgb("#9fb36a"), uvscale=3.0)
                box_oriented(buf, "concrete", (pc[0], pc[1], z), (pw + 1.2, pl + 1.2, 0.16), heading,
                             rgb("#efe9df"), uvscale=1.0)
                box_oriented(buf, "pool", (pc[0], pc[1], z + 0.05), (pw, pl, 0.12), heading,
                             rgb("#ffffff"))
                break


def _junctions(layout):
    """Junctions: road ends shared by three or more car road pieces (Overture splits roads at
    every connector). Returns [(x, y, radius)], radius from the widest road meeting there.
    Kept on the layout dict so each chunk does not redo it."""
    if "_junctions" in layout:
        return layout["_junctions"]
    ends: dict = {}
    for r in layout["road_lines"]:
        if r["class"] in ("footway", "path", "steps", "cycleway", "pedestrian", "track", "service"):
            continue
        c = r["coords"]
        for p in (c[0], c[-1]):
            ends.setdefault((round(p[0] / 3), round(p[1] / 3)), []).append((p, r["width"]))
    out = []
    for v in ends.values():
        if len(v) >= 3:
            ws = sorted((w for _, w in v), reverse=True)
            out.append((float(np.mean([p[0] for p, _ in v])), float(np.mean([p[1] for p, _ in v])),
                        ws[0] / 2 + 1.0))
    layout["_junctions"] = out
    return out


def _paint_quad(buf, zf, pa, pb, half, col):
    """A flat painted strip from pa to pb, `half` wide each side, draped on the road."""
    v = pb - pa
    n = float(np.hypot(*v))
    if n < 1e-6:
        return
    nrm = np.array([-v[1], v[0]]) / n * half
    za = float(zf(pa[0:1], pa[1:2])[0]) + 0.035
    zb = float(zf(pb[0:1], pb[1:2])[0]) + 0.035
    buf.quad("paint", (*(pa - nrm), za), (*(pb - nrm), zb), (*(pb + nrm), zb), (*(pa + nrm), za),
             [[0, 0], [1, 0], [1, 1], [0, 1]], col)


def _road_markings(layout, cbox, zf, buf):
    """Centre dashes that stop short of junctions, and at junctions on main roads a zebra crossing
    with a stop line before it. After osm2streets' intersection and lane markings (Apache-2.0):
    markings belong to the road, never painted across the junction itself."""
    white = rgb("#cdc8b9")  # old paint, half worn away
    yellow = rgb("#c9a43a")
    rules = layout.get("street_rules") or {}
    juncs = _junctions(layout)
    jpts = [Point(x, y) for x, y, _ in juncs]
    # entrance grounds lay plain asphalt of their own: no OSM centre dashes across them
    pcs = [Polygon(b["landmark"]["precinct"]["corridor"]["exterior"]).buffer(2.0) for b in layout["buildings"]
           if (b.get("landmark") or {}).get("precinct")]
    pc = unary_union(pcs) if pcs else None
    for r in layout["road_lines"]:
        if r["class"] not in MARKED:
            continue
        line = LineString(r["coords"])
        if not line.intersects(cbox.buffer(5)):
            continue
        L = line.length
        # junctions at each end of this piece
        clear = []
        for end, pt in ((0.0, Point(r["coords"][0])), (L, Point(r["coords"][-1]))):
            for (jx, jy, jr), jp in zip(juncs, jpts):
                if jp.distance(pt) < 4.5:
                    clear.append((end, jr))
                    break
        lo = max([jr + 6.5 for e, jr in clear if e == 0.0] + [1.5])
        hi = L - max([jr + 6.5 for e, jr in clear if e == L] + [3.0])
        # the pack says how the middle of the road is painted: Lagos' worn white dashes, New
        # York's double yellow on avenues and nothing down its one-way side streets
        cl = rules.get("centre_line") or {}
        mode = cl.get(r["class"], cl.get("default", "dash")) if isinstance(cl, dict) else cl
        d = lo
        while mode != "none" and d < hi - 3:
            p, q = line.interpolate(d), line.interpolate(d + 3)
            if cbox.contains(p) and not (pc is not None and (pc.contains(p) or pc.contains(q))):
                pa, pb = np.array([p.x, p.y]), np.array([q.x, q.y])
                if mode == "double_yellow":
                    v = pb - pa
                    nv = np.array([-v[1], v[0]]) / (np.hypot(*v) + 1e-9)
                    for o in (-0.13, 0.13):
                        _paint_quad(buf, zf, pa + nv * o, pb + nv * o, 0.06, yellow)
                else:
                    _paint_quad(buf, zf, pa, pb, 0.07, white)
            d += 3.0 if mode == "double_yellow" else 7.0
        if r["class"] not in ZEBRA or L < 20:
            continue
        w = r["width"]
        for end, jr in clear:
            # direction pointing into the junction
            s0 = jr + 0.6
            a = line.interpolate(end - s0 if end else s0)
            b_ = line.interpolate(end - s0 - 3.0 if end else s0 + 3.0)
            if not cbox.contains(a):
                continue
            pa, pb = np.array([a.x, a.y]), np.array([b_.x, b_.y])
            v = pa - pb
            n = float(np.hypot(*v))
            if n < 1e-6:
                continue
            v /= n
            side = np.array([-v[1], v[0]])
            # zebra: stripes along the road, 0.5 m wide with 0.5 m gaps, across the carriageway
            k = -w / 2 + 0.5
            while k < w / 2 - 0.4:
                c0 = pb + side * (k + 0.25)
                _paint_quad(buf, zf, c0, c0 + v * 3.0, 0.25, white)
                k += 1.0
            # stop line on the approach half (traffic keeps right in Nigeria), 1 m before the crossing
            s1 = pb - v * 1.0
            _paint_quad(buf, zf, s1 - side * 0.15, s1 - side * (w / 2 - 0.3), 0.2, white)


# Lagos compound walls (the Gbagada street look): block wall with a darker base band and a
# moulded line or two, square pillars every few metres with caps, and one steel gate per plot.
_FENCE_BASES = [(0.61, 0.33, 0.22), (0.46, 0.45, 0.42), (0.55, 0.50, 0.40), None]


def _fence_style(tint, rng, rules=None):
    """One compound wall's look. The region pack can change it through street_rules:
    wall_bases (hex colours, null for none), wall_heights, wall_lines (most groove lines)."""
    rules = rules or {}
    bases = [None if c is None else tuple(rgb(c)[:3]) for c in rules["wall_bases"]] if "wall_bases" in rules else _FENCE_BASES
    base = bases[int(rng.integers(len(bases)))]
    st = {"tint": tint, "base": None if base is None else rgb_tuple(base),
          "h": float(rng.choice(rules.get("wall_heights", [2.1, 2.4, 2.7]))),
          "lines": int(rng.integers(0, rules.get("wall_lines", 2) + 1)),
          "pier": float(rng.choice([2.8, 3.2, 3.6])), "top": None}
    tops = rules.get("wall_tops")   # [[kind, share], ...]: electric strands, steel palisade
    if tops:
        # its own stream, so packs without wall tops draw exactly what they drew before
        r = float(np.random.default_rng(int(rng.integers(1 << 30)) + 7703).random())
        tot = sum(w for _, w in tops)
        for kind, w in tops:
            r -= w / tot
            if r < 0:
                st["top"] = None if kind == "none" else kind
                break
        if st["top"] == "palisade":
            # a low plinth wall with steel pales above it, as along Johannesburg's suburban streets
            st["palisade_h"] = st["h"] + 0.1
            st["h"] = float(rng.choice([0.5, 0.7, 0.9]))
            st["lines"] = 0
            cols = rules.get("palisade_colors", ["#8e9396", "#2d2f30", "#2e4a3a"])
            st["palisade_col"] = rgb(cols[int(rng.integers(len(cols)))])
    return st


def rgb_tuple(c):
    return np.array([float(x) for x in c] + [1.0])


# most Lagos compounds close with a solid steel sheet gate, painted or gone to rust; some with a
# see-through grille. The pick hangs on the gate's position, not the wall's random stream, so
# walls and gates stay where they were.
_GATE_FILES = [["steel_gate_paint.glb", 0.5], ["steel_gate_rust.glb", 0.25], ["iron_gate.glb", 0.25]]


def _gate_file(q, rules=None):
    opts = (rules or {}).get("gate_files") or _GATE_FILES
    h = (math.sin(float(q[0]) * 12.9898 + float(q[1]) * 78.233) * 43758.5453) % 1.0
    tot = sum(w for _, w in opts)
    acc = 0.0
    for f, w in opts:
        acc += w / tot
        if h < acc:
            return f
    return opts[-1][0]


def _fence_run(buf, run, zf, tint, rng, extra, rules=None):
    total = sum(float(np.hypot(*(b - a))) for a, b, _ in run)
    if total < 3:
        return
    st = _fence_style(tint, rng, rules)
    # one gate per plot: plots are 12 to 20 m wide along the street
    gates = []
    if total > 9:
        plot = float(rng.uniform(12.0, 20.0))
        g = min(plot / 2, total / 2)
        while g < total - 2.5:
            if rng.random() < 0.85:
                gates.append(g + float(rng.uniform(-2.0, 2.0)))
            g += plot
    gw = 3.0
    t = 0.0
    next_pier = 0.0
    for a, b, nr in run:
        L = float(np.hypot(*(b - a)))
        if L <= 0:
            continue
        v = (b - a) / L
        cuts = [(0.0, L)]
        for gpos in gates:
            if t - gw / 2 - 0.3 < gpos < t + L + gw / 2 + 0.3:
                k = gpos - t
                if 0 <= k <= L:
                    p = a + v * k
                    gz = float(zf(p[0:1], p[1:2])[0]) + 0.16
                    q = p + nr * 0.1
                    extra.append({"kind": "iron_gate", "file": _gate_file(q, rules), "x": round(float(q[0]), 3),
                                  "y": round(float(q[1]), 3), "z": round(gz, 3),
                                  "heading": round(math.atan2(-nr[1], -nr[0]), 4),
                                  "scale": [1.0, gw / 2.92, min(st["h"], 2.4) / 2.9]})
                    # gate pillars either side, a little taller than the wall
                    for e in (-1, 1):
                        pp = p + v * e * (gw / 2 + 0.2)
                        _fence_pier(buf, pp, nr, v, zf, st, tall=0.35)
                new = []
                for s0, s1 in cuts:
                    lo, hi = k - gw / 2 - 0.2, k + gw / 2 + 0.2
                    if hi <= s0 or lo >= s1:
                        new.append((s0, s1))
                        continue
                    if lo - s0 > 0.05:
                        new.append((s0, lo))
                    if s1 - hi > 0.05:
                        new.append((hi, s1))
                cuts = new
        for s0, s1 in cuts:
            _fence_piece(buf, a + v * s0, a + v * s1, nr, zf, tint, st)
        # piers at a steady spacing along the whole run, skipping gate openings
        while next_pier <= t + L:
            k = next_pier - t
            if all(abs(next_pier - gpos) > gw / 2 + 0.6 for gpos in gates):
                _fence_pier(buf, a + v * k, nr, v, zf, st)
            next_pier += st["pier"]
        t += L


def _fence_pier(buf, p, nr, v, zf, st, tall=0.15):
    z = float(zf(p[0:1], p[1:2])[0]) + 0.1
    q = p + nr * 0.12
    heading = math.atan2(v[1], v[0])
    h = st["h"] + tall
    box_oriented(buf, "plaster", (q[0], q[1], z), (0.36, 0.36, h), heading, st["tint"], uvscale=2.0)
    if st["base"] is not None:
        box_oriented(buf, "plaster", (q[0], q[1], z), (0.39, 0.39, 0.62), heading, st["base"], uvscale=2.0)
    box_oriented(buf, "concrete", (q[0], q[1], z + h), (0.44, 0.44, 0.1), heading, rgb("#b1ab9f"), uvscale=1.0)


def _fence_piece(buf, a, b, nr, zf, tint, st=None):
    L = float(np.hypot(*(b - a)))
    if L < 0.1:
        return
    h = 2.1 if st is None else st["h"]
    mid = (a + b) / 2 + nr * 0.12
    z = float(zf(mid[0:1], mid[1:2])[0]) + 0.1
    heading = math.atan2(b[1] - a[1], b[0] - a[0])
    box_oriented(buf, "plaster", (mid[0], mid[1], z), (L + 0.02, 0.2, h), heading, tint, uvscale=3.0)
    if st is not None and st["base"] is not None:
        # darker painted base band, as on most Lagos compound walls
        box_oriented(buf, "plaster", (mid[0], mid[1], z), (L + 0.02, 0.23, 0.6), heading, st["base"], uvscale=3.0)
    if st is not None:
        # moulded grooves two thirds of the way up
        dark = np.array([tint[0] * 0.72, tint[1] * 0.72, tint[2] * 0.72, 1.0])
        for i in range(st["lines"]):
            box_oriented(buf, "plaster", (mid[0], mid[1], z + h * 0.62 + i * 0.12), (L + 0.02, 0.215, 0.035),
                         heading, dark, uvscale=3.0)
    box_oriented(buf, "concrete", (mid[0], mid[1], z + h), (L + 0.04, 0.28, 0.07), heading, rgb("#a9a397"),
                 uvscale=1.5)
    if st is not None and st.get("top"):
        _wall_top(buf, a, b, nr, z + h + 0.07, st)


def _wall_top(buf, a, b, nr, z, st):
    """What tops a compound wall in Johannesburg and much of southern Africa: an electric fence
    (four steel strands on brackets) or a steel palisade (flat pales with pointed heads on two rails)."""
    L = float(np.hypot(*(b - a)))
    if L < 0.2:
        return
    v = (b - a) / L
    heading = math.atan2(v[1], v[0])
    base = (a + b) / 2 + nr * 0.12
    if st["top"] == "electric":
        steel = rgb("#9a9ea1")
        for k in range(int(L // 2.5) + 1):
            q = a + v * min(L, k * 2.5) + nr * 0.12
            box_oriented(buf, "iron", (q[0], q[1], z), (0.03, 0.05, 0.82), heading, rgb("#3a3c3e"))
        for dz in (0.2, 0.4, 0.6, 0.8):
            box_oriented(buf, "iron", (base[0], base[1], z + dz), (L, 0.012, 0.012), heading, steel)
    elif st["top"] == "palisade":
        col = st["palisade_col"]
        H = st["palisade_h"] - st["h"]
        for dz in (0.15, H - 0.35):
            box_oriented(buf, "iron", (base[0], base[1], z + dz), (L, 0.05, 0.04), heading, col)
        n = max(1, int(L / 0.14))
        for k in range(n):
            q = a + v * ((k + 0.5) * L / n) + nr * 0.12
            box_oriented(buf, "iron", (q[0], q[1], z), (0.065, 0.02, H - 0.12), heading, col)
            # the pale's pointed head
            tip = np.array([q[0], q[1], z + H])
            l0 = np.array([q[0] - v[0] * 0.0325, q[1] - v[1] * 0.0325, z + H - 0.12])
            r0 = np.array([q[0] + v[0] * 0.0325, q[1] + v[1] * 0.0325, z + H - 0.12])
            buf.add("iron", [tuple(l0), tuple(r0), tuple(tip)], [(0, 0), (1, 0), (0.5, 1)], col, [(0, 1, 2), (0, 2, 1)])


def wires_for_chunk(layout, cbox, buf):
    """Sagging overhead power lines between poles: three conductors on the cross arm and one
    lower service cable, as thin four-sided tubes so they read from the street and export to GLB."""
    for x0, y0, z0, x1, y1, z1, h in layout.get("wires", []):
        if not cbox.contains(Point((x0 + x1) / 2, (y0 + y1) / 2)):
            continue
        n = np.array([np.cos(h), np.sin(h)])  # across the street (the cross arm's spread)
        L = float(np.hypot(x1 - x0, y1 - y0))
        for off, dz, r, sag in ((-0.45, 0.0, 0.012, 0.012), (0.0, 0.0, 0.012, 0.013), (0.45, 0.0, 0.012, 0.011),
                                (0.1, -1.6, 0.018, 0.02)):
            a = np.array([x0, y0]) + n * off
            b = np.array([x1, y1]) + n * off
            k = 10
            ts = np.linspace(0, 1, k + 1)
            pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
                    z0 + dz + (z1 - z0) * t - 4 * sag * L * t * (1 - t)) for t in ts]
            for p, q in zip(pts[:-1], pts[1:]):
                for (ux, uy, uz), (vx, vy, vz) in (((0, 0, r), (0, 0, -r)), ((n[0] * r, n[1] * r, 0), (-n[0] * r, -n[1] * r, 0))):
                    buf.quad("iron", (p[0] + vx, p[1] + vy, p[2] + vz), (q[0] + vx, q[1] + vy, q[2] + vz),
                             (q[0] + ux, q[1] + uy, q[2] + uz), (p[0] + ux, p[1] + uy, p[2] + uz),
                             [[0, 0], [1, 0], [1, 1], [0, 1]], WHITE)
                    buf.quad("iron", (p[0] + ux, p[1] + uy, p[2] + uz), (q[0] + ux, q[1] + uy, q[2] + uz),
                             (q[0] + vx, q[1] + vy, q[2] + vz), (p[0] + vx, p[1] + vy, p[2] + vz),
                             [[0, 0], [1, 0], [1, 1], [0, 1]], WHITE)


def _deck_edges(layout):
    """Per elevated line, per point: (lo, hi, skip). lo and hi are the deck's edges (metres to the
    left of the line, negative to the right). Two carriageways of a divided flyover that run close
    meet at a median barrier instead of overlapping; the two tracks of a twin-track viaduct share
    one deck (the first line draws it across both, the second draws none)."""
    els = layout["elevated"]
    key = id(els)
    if _EDGES_CACHE.get("key") == key:
        return _EDGES_CACHE["val"]
    lines = [LineString(e["coords"]) if len(e["coords"]) > 1 else None for e in els]
    ok = [i for i, g in enumerate(lines) if g is not None]
    tree = shapely.STRtree([lines[i] for i in ok]) if ok else None
    out = []
    for i, e in enumerate(els):
        c = np.asarray(e["coords"], dtype=np.float64)
        z = np.asarray(e["z"], dtype=np.float64)
        w = e["width"] / 2
        lo, hi = np.full(len(c), -w), np.full(len(c), w)
        skip = np.zeros(len(c), dtype=bool)
        if tree is None or len(c) < 2:
            out.append((lo, hi, skip))
            continue
        for k in range(len(c)):
            a = c[max(k - 1, 0)]
            b = c[min(k + 1, len(c) - 1)]
            u = b - a
            ul = float(np.hypot(*u)) or 1.0
            u = u / ul
            n = np.array([-u[1], u[0]])
            p = Point(c[k])
            reach = 7.5 if e["kind"] == "rail" else w + 10.0
            for jj in tree.query(p.buffer(reach)):
                j = ok[int(jj)]
                o = els[j]
                if j == i or o["kind"] != e["kind"]:
                    continue
                g = lines[j]
                t = g.project(p)
                q = g.interpolate(t)
                dist = p.distance(q)
                wo = o["width"] / 2
                if dist < 1.0 or dist > (7.5 if e["kind"] == "rail" else w + wo + 2.0):
                    continue
                q0, q1 = g.interpolate(max(0, t - 3)), g.interpolate(min(g.length, t + 3))
                v = np.array([q1.x - q0.x, q1.y - q0.y])
                vl = float(np.hypot(*v)) or 1.0
                if abs(float(np.dot(u, v / vl))) < 0.94:
                    continue
                oz = np.asarray(o["z"], dtype=np.float64)
                zo = float(np.interp(t, np.r_[0, np.cumsum(np.hypot(*np.diff(np.asarray(o["coords"]), axis=0).T))], oz))
                if abs(zo - z[k]) > 2.0 or z[k] < 0.3:
                    continue
                side = 1 if float(np.dot(n, [q.x - p.x, q.y - p.y])) > 0 else -1
                if e["kind"] == "rail":
                    if i < j:   # this line draws the shared deck, 3.2 m past each track
                        if side > 0:
                            lo[k], hi[k] = -3.2, dist + 3.2
                        else:
                            lo[k], hi[k] = -(dist + 3.2), 3.2
                    else:
                        skip[k] = True
                else:           # meet the other carriageway at a median barrier
                    half = max(1.5, dist / 2)
                    if side > 0:
                        hi[k] = min(hi[k], half)
                    else:
                        lo[k] = max(lo[k], -half)
        out.append((lo, hi, skip))
    _EDGES_CACHE.update(key=key, val=out)
    return out


_EDGES_CACHE = {}


def elevated_for_chunk(layout, cbox, terr, buf, detail=0):
    """Bridges, flyovers and viaducts: the deck with its barriers, piers with a cap beam under the
    deck, lane lines on road decks and lamp posts along them. Returns the lamp props."""
    lamps = []
    pack_lamp = ((layout.get("street_rules") or {}).get("bridge_lamp") or "streetlight.glb")
    edges = _deck_edges(layout)
    for ei, e in enumerate(layout["elevated"]):
        c = np.asarray(e["coords"], dtype=np.float64)
        z = np.asarray(e["z"], dtype=np.float64)
        if len(c) < 2:
            continue
        LO, HI, SKIP = edges[ei]
        # smooth ramps: blend over 45 m either side of a level change
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        zs = np.interp(s, s, z)
        k = 8
        if len(zs) > 3:
            kern = np.ones(k) / k
            zp = np.pad(zs, (k, k), mode="edge")
            zs = np.convolve(zp, kern, mode="same")[k:-k]
        zg = terr(c[:, 0], c[:, 1])
        top = zg + np.maximum(zs, 0)
        # a normal at each point, the average of the pieces either side, so neighbouring pieces of
        # deck and barrier meet edge to edge on a bend instead of leaving a wedge-shaped gap
        segd = np.diff(c, axis=0)
        segn = np.stack([-segd[:, 1], segd[:, 0]], 1) / (np.hypot(*segd.T)[:, None] + 1e-9)
        NV = np.zeros_like(c)
        NV[:-1] += segn
        NV[1:] += segn
        NV /= (np.hypot(*NV.T)[:, None] + 1e-9)
        for i in range(len(c) - 1):
            a, b = c[i], c[i + 1]
            mid = (a + b) / 2
            if not cbox.contains(Point(mid)):
                continue
            if zs[i] < 0.3 and zs[i + 1] < 0.3:
                continue
            if SKIP[i] or SKIP[i + 1]:
                continue   # the twin track's line carries the deck here
            d = b - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            u = d / L
            n = np.array([-u[1], u[0]])
            za, zb = top[i], top[i + 1]
            # the deck's edges at each end of this piece, so the next piece starts exactly where
            # this one stops (a twin-track deck widens and narrows smoothly, with no steps or holes)
            la, lb, ha, hb = float(LO[i]), float(LO[i + 1]), float(HI[i]), float(HI[i + 1])
            wd = (ha - la + hb - lb) / 2
            mat = "asphalt" if e["kind"] == "road" else "concrete"
            A_lo, B_lo, A_hi, B_hi = a + NV[i] * la, b + NV[i + 1] * lb, a + NV[i] * ha, b + NV[i + 1] * hb
            buf.quad(mat, (*A_lo, za), (*B_lo, zb), (*B_hi, zb), (*A_hi, za),
                     [[0, s[i] / 6], [0, s[i + 1] / 6], [wd / 6, s[i + 1] / 6], [wd / 6, s[i] / 6]], WHITE)
            # underside and sides
            buf.quad("concrete", (*A_hi, za - 1.0), (*B_hi, zb - 1.0), (*B_lo, zb - 1.0),
                     (*A_lo, za - 1.0), [[0, 0], [1, 0], [1, 1], [0, 1]], rgb("#8c877d"))
            for sgn, oa, ob in ((-1, la, lb), (1, ha, hb)):
                p0, p1 = a + NV[i] * oa, b + NV[i + 1] * ob
                if sgn > 0:
                    p0, p1 = p1, p0
                    zz0, zz1 = zb, za
                else:
                    zz0, zz1 = za, zb
                buf.quad("concrete", (*p0, zz0 - 1.0), (*p1, zz1 - 1.0), (*p1, zz1 + 0.9), (*p0, zz0 + 0.9),
                         [[0, 0], [L / 3, 0], [L / 3, 0.6], [0, 0.6]], rgb("#c7c1b5"))
            # barrier inner faces and tops
            for sgn, oa, ob in ((-1, la, lb), (1, ha, hb)):
                ia, ib = oa - 0.25 * sgn, ob - 0.25 * sgn
                p0, p1 = a + NV[i] * ia, b + NV[i + 1] * ib
                if sgn < 0:
                    p0, p1 = p1, p0
                    zz0, zz1 = zb, za
                else:
                    zz0, zz1 = za, zb
                buf.quad("concrete", (*p0, zz0), (*p1, zz1), (*p1, zz1 + 0.9), (*p0, zz0 + 0.9),
                         [[0, 0], [L / 3, 0], [L / 3, 0.3], [0, 0.3]], rgb("#bdb7ab"))
                q0, q1 = a + NV[i] * oa, b + NV[i + 1] * ob
                r0, r1 = a + NV[i] * ia, b + NV[i + 1] * ib
                if sgn > 0:
                    q0, q1, r0, r1 = r0, r1, q0, q1
                buf.quad("concrete", (*q0, za + 0.9), (*q1, zb + 0.9), (*r1, zb + 0.9), (*r0, za + 0.9),
                         [[0, 0], [1, 0], [1, 1], [0, 1]], rgb("#d2ccc0"))
                # close the barrier where the deck ends (a ramp foot, the twin line taking over)
                for pt, nv, o_, zz, end, fwd in ((a, NV[i], oa, za, i == 0 or SKIP[i - 1] or zs[i - 1] < 0.3, -1),
                                                 (b, NV[i + 1], ob, zb, i + 2 >= len(c) or SKIP[min(i + 2, len(c) - 1)]
                                                  or zs[min(i + 2, len(c) - 1)] < 0.3, 1)):
                    if not end:
                        continue
                    o2, i2 = pt + nv * o_, pt + nv * (o_ - 0.25 * sgn)
                    quad = [(*o2, zz - 1.0), (*i2, zz - 1.0), (*i2, zz + 0.9), (*o2, zz + 0.9)]
                    if (fwd > 0) == (sgn > 0):
                        quad = quad[::-1]
                    buf.quad("concrete", *quad, [[0, 0], [0.1, 0], [0.1, 0.6], [0, 0.6]], rgb("#c7c1b5"))
        # piers under the deck: one column, a cap beam the width of the deck on top of it
        L = s[-1]
        d = 12.0
        while d < L:
            i = int(np.searchsorted(s, d) - 1)
            i = max(0, min(i, len(c) - 2))
            t = (d - s[i]) / max(s[i + 1] - s[i], 1e-6)
            p = c[i] + (c[i + 1] - c[i]) * t
            zz = top[i] + (top[i + 1] - top[i]) * t
            g = float(terr(p[0:1], p[1:2])[0])
            if zz - g > 3.5 and cbox.contains(Point(p)) and not (SKIP[i] or SKIP[i + 1]):
                u = c[i + 1] - c[i]
                hd = math.atan2(u[1], u[0])
                un = u / (float(np.hypot(*u)) or 1.0)
                n = np.array([-un[1], un[0]])
                lo, hi = LO[i], HI[i]
                wd = hi - lo
                pc = p + n * (lo + hi) / 2
                colw = min(wd * 0.35, 2.4) if e["kind"] == "road" else min(1.8 + (wd - e["width"]) * 0.3, 3.2)
                box_oriented(buf, "concrete", (pc[0], pc[1], g - 0.3), (1.5, colw, zz - 2.2 - g + 0.3), hd, rgb("#bfb9ad"))
                box_oriented(buf, "concrete", (pc[0], pc[1], zz - 2.2), (1.9, wd * 0.9, 1.2), hd, rgb("#b5afa3"))
            d += 24.0 if e["kind"] == "road" else 30.0
        # road decks: edge lines, dashed lane lines and lamp posts, as the street below has them
        if e["kind"] == "road" and L > 20 and e.get("class") not in ("path", "footway", "pedestrian", "steps", "cycleway"):
            d = 0.0
            while d < L - 1.0:
                i = int(np.searchsorted(s, d) - 1)
                i = max(0, min(i, len(c) - 2))
                seg = c[i + 1] - c[i]
                sl = float(np.hypot(*seg)) or 1.0
                u = seg / sl
                n = np.array([-u[1], u[0]])
                t = (d - s[i]) / max(s[i + 1] - s[i], 1e-6)
                p = c[i] + seg * t
                zz = top[i] + (top[i + 1] - top[i]) * t
                lo, hi = LO[i], HI[i]
                wd = hi - lo
                lanes = max(1, int(round(wd / 3.5)))
                if zs[i] >= 0.3 and cbox.contains(Point(p)):
                    hd = math.atan2(u[1], u[0])
                    for k in range(1, lanes):
                        q = p + n * (lo + k * wd / lanes)
                        box_oriented(buf, "paint", (q[0] + u[0] * 1.5, q[1] + u[1] * 1.5, zz + 0.01), (3.0, 0.14, 0.01),
                                     hd, rgb("#e9e7df"))
                    for off in (lo + 0.55, hi - 0.55):
                        q = p + n * off
                        box_oriented(buf, "paint", (q[0] + u[0] * 3, q[1] + u[1] * 3, zz + 0.01), (6.0, 0.15, 0.01),
                                     hd, rgb("#e9e7df"))
                    if int(d // 6) % 7 == 0 and detail == 0:
                        side = 1 if int(d // 42) % 2 == 0 else -1
                        q = p + n * ((hi if side > 0 else lo) - 0.25 * side)
                        lamps.append({"kind": "streetlight", "file": pack_lamp, "x": round(float(q[0]), 3),
                                      "y": round(float(q[1]), 3), "z": round(float(zz + 0.9), 3),
                                      "heading": round(math.atan2(-n[1] * side, -n[0] * side), 4), "scale": 1.0})
                d += 6.0
    return lamps


_ROADS_CACHE = {}


def rails_for_chunk(layout, cbox, terr, buf, detail=0):
    """Railway track, on the ground and on viaducts: two steel rails at standard gauge on concrete
    sleepers, set in a ballast bed where the line runs on the ground. Across a road the rails lie
    flush in the asphalt (a level crossing). Far chunks keep the ballast and the rails only."""
    from .traffic import deck_top
    if not layout.get("rail_lines"):
        return
    key = id(layout)
    if key not in _ROADS_CACHE:
        _ROADS_CACHE.clear()
        _ROADS_CACHE[key] = shapely.union_all([_poly_from(d).buffer(0) for d in layout["roads"]]) \
            if layout["roads"] else Polygon()
    roads = _ROADS_CACHE[key]
    G = 1.435 / 2 + 0.035
    steel, sleeper, ball = rgb("#6d6a66"), rgb("#9d978c"), rgb("#8a8378")
    for rl in layout.get("rail_lines", []):
        if len(rl["coords"]) < 2:
            continue
        line = LineString(rl["coords"])
        if not line.intersects(cbox):
            continue
        if max(rl["z"]) > 0:
            c, top = deck_top({"coords": rl["coords"], "z": rl["z"]}, terr)
        else:
            c, top = np.asarray(rl["coords"], float), None
        zg = terr(c[:, 0], c[:, 1])
        zs = (top - zg) if top is not None else np.zeros(len(c))
        s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        for i in range(len(c) - 1):
            a, b = c[i], c[i + 1]
            mid = (a + b) / 2
            if not cbox.contains(Point(mid)):
                continue
            d = b - a
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            u = d / L
            n = np.array([-u[1], u[0]])
            hd = math.atan2(u[1], u[0])
            up = zs[i] > 0.3 or zs[i + 1] > 0.3
            # trams run in the street: rails flush with the paving, never a ballast bed on the asphalt
            crossing = not up and (rl.get("class") == "tram" or roads.contains(Point(mid)))
            if up:          # on the deck: slab track
                za, zb = top[i] + 0.02, top[i + 1] + 0.02
            elif crossing:  # flush with the road
                za, zb = zg[i] + 0.02, zg[i + 1] + 0.02
            else:           # ballast bed: 3 m across the top, sloping out to 4.4 m
                za, zb = zg[i] + 0.35, zg[i + 1] + 0.35
                for sgn in (-1, 1):
                    p0, p1 = a + n * 1.5 * sgn, b + n * 1.5 * sgn
                    q0, q1 = a + n * 2.2 * sgn, b + n * 2.2 * sgn
                    pts = [(*q0, zg[i] - 0.05), (*q1, zg[i + 1] - 0.05), (*p1, zb), (*p0, za)]
                    if sgn > 0:
                        pts = pts[::-1]
                    buf.add("ballast", pts, [[0, 0], [L / 2, 0], [L / 2, 0.4], [0, 0.4]], ball, [[0, 1, 2], [0, 2, 3]])
                tp = [(*(a - n * 1.5), za), (*(b - n * 1.5), zb), (*(b + n * 1.5), zb), (*(a + n * 1.5), za)]
                buf.add("ballast", tp, [[0, s_[i] / 2], [0, s_[i + 1] / 2], [1.5, s_[i + 1] / 2], [1.5, s_[i] / 2]],
                        ball, [[0, 1, 2], [0, 2, 3]])
            if detail == 0 and not crossing:
                k0 = int(math.ceil(s_[i] / 0.65))
                k1 = int(s_[i + 1] / 0.65)
                for k in range(k0, k1 + 1):
                    t = (k * 0.65 - s_[i]) / L
                    if not 0 <= t <= 1:
                        continue
                    q = a + d * t
                    box_oriented(buf, "concrete", (q[0], q[1], za + (zb - za) * t), (0.26, 2.6, 0.16), hd, sleeper)
            zr = 0.16 if not crossing else 0.0
            for sgn in (-1, 1):
                q0, q1 = a + n * G * sgn, b + n * G * sgn
                pts = [(*(q0 - n * 0.035), za + zr), (*(q1 - n * 0.035), zb + zr), (*(q1 + n * 0.035), zb + zr),
                       (*(q0 + n * 0.035), za + zr)]
                tops = [(x, y, z + 0.15) for x, y, z in pts]
                buf.add("iron", tops, [[0, 0], [L, 0], [L, 0.1], [0, 0.1]], steel, [[0, 1, 2], [0, 2, 3]])
                for j0, j1 in ((0, 1), (2, 3)):
                    side = [pts[j0], pts[j1], tops[j1], tops[j0]]
                    buf.add("iron", side if j0 == 2 else side[::-1], [[0, 0], [L, 0], [L, 0.15], [0, 0.15]], steel,
                            [[0, 1, 2], [0, 2, 3]])


def barriers_for_chunk(layout, cbox, terr, buf, detail=0):
    """Walls, fences, hedges, retaining walls and guard rails mapped as lines: a plastered wall
    with a coping, a steel fence on posts, a clipped hedge, a concrete retaining wall, a steel
    guard rail on posts. Each follows the ground along its line."""
    for bar in layout.get("barriers", []):
        c = np.asarray(bar["coords"], dtype=np.float64)
        cls, H = bar["class"], float(bar["height"])
        for i in range(len(c) - 1):
            a, b = c[i], c[i + 1]
            mid = (a + b) / 2
            if not cbox.contains(Point(mid)):
                continue
            d = b - a
            L = float(np.hypot(*d))
            if L < 0.05:
                continue
            hd = math.atan2(d[1], d[0])
            z = float(terr(mid[0:1], mid[1:2])[0])
            if cls in ("wall", "city_wall"):
                t = 0.3 if cls == "wall" else 0.9
                box_oriented(buf, "plaster", (mid[0], mid[1], z - 0.2), (L + 0.02, t, H + 0.2), hd, rgb("#d7cfbf"), uvscale=2.0)
                box_oriented(buf, "concrete", (mid[0], mid[1], z + H), (L + 0.05, t + 0.1, 0.08), hd, rgb("#bdb5a5"))
            elif cls == "retaining_wall":
                box_oriented(buf, "concrete", (mid[0], mid[1], z - 0.3), (L + 0.02, 0.4, H + 0.3), hd, rgb("#a9a397"), uvscale=2.0)
            elif cls == "hedge":
                box_oriented(buf, "grass", (mid[0], mid[1], z), (L + 0.1, 0.8, H), hd, rgb("#3f6a32"), uvscale=0.5)
            else:   # fence, guard rail, handrail, jersey barrier
                if cls == "jersey_barrier":
                    box_oriented(buf, "concrete", (mid[0], mid[1], z), (L + 0.02, 0.5, H), hd, rgb("#c9c3b6"))
                    continue
                col = rgb("#3b3d3f") if cls == "fence" else rgb("#a8acae")
                rails = (0.15, H - 0.08) if cls == "fence" else (H - 0.35,)
                for rz in rails:
                    box_oriented(buf, "iron", (mid[0], mid[1], z + rz), (L + 0.02, 0.05, 0.06 if cls == "fence" else 0.3),
                                 hd, col)
                u = d / L
                n_posts = max(1, int(L / (2.5 if cls == "fence" else 4.0)))
                for k in range(n_posts + 1):
                    q = a + u * (L * k / n_posts)
                    zq = float(terr(q[0:1], q[1:2])[0])
                    box_oriented(buf, "iron", (q[0], q[1], zq), (0.06, 0.06, H), hd, col)
                if cls == "fence" and detail == 0:   # the bars between the rails
                    nb = int(L / 0.14)
                    for k in range(nb):
                        q = a + u * (L * (k + 0.5) / max(nb, 1))
                        box_oriented(buf, "iron", (q[0], q[1], z + 0.15), (0.02, 0.02, H - 0.23), hd, col)


# ------------------------------------------------------------------ driver
def build_chunks(layout: dict, out_dir: Path, photo_textures: dict | None = None, log=print,
                 facades: list | None = None, goods: list | None = None) -> dict:
    """Write one .npz per chunk and LOD, plus a props list. Returns the manifest."""
    from .signage import add_signs
    out_dir.mkdir(parents=True, exist_ok=True)
    terr = TerrainField(layout)
    frame = layout["frame"]
    size = layout["chunk_size"]
    nx = int(math.ceil((frame[2] - frame[0]) / size))
    ny = int(math.ceil((frame[3] - frame[1]) / size))
    fps = [Polygon(b["footprint"]) for b in layout["buildings"]]
    tree = shapely.STRtree(fps)
    # four looks of every chunk: full detail, then plainer and plainer copies for the distance
    makers = [BuildingMaker(layout, tree, fps, detail=d) for d in range(LODS)]
    camp = campus_of(layout)
    for mk in makers:
        mk.facades = facades or []
        mk.goods = goods or {"back": [], "hang": []}
        mk.campus = camp
    by_chunk = defaultdict(list)
    for i, b in enumerate(layout["buildings"]):
        c = fps[i].centroid
        by_chunk[chunk_of(c.x, c.y, frame, size)].append(i)
    props_by_chunk = defaultdict(list)
    for kind, items in layout["props"].items():
        for p in items:
            props_by_chunk[chunk_of(p["x"], p["y"], frame, size)].append({**p, "kind": kind})
    manifest = {"slug": layout["slug"], "chunk_size": size, "frame": frame, "chunks": []}
    PARTS.clear()
    photo_textures = photo_textures or {}
    for cx in range(nx):
        for cy in range(ny):
            x0, y0 = frame[0] + cx * size, frame[1] + cy * size
            cbox = box(x0, y0, min(x0 + size, frame[2]), min(y0 + size, frame[3]))
            entry = {"id": f"c{cx}_{cy}", "bounds": list(cbox.bounds), "files": {}}
            for lod, maker in enumerate(makers):
                buf = Buf()
                maker.tank_spots = []
                maker.kit_spots = []
                for i in by_chunk.get((cx, cy), []):
                    b = layout["buildings"][i]
                    if b.get("model"):   # a real building model stands here (a prop)
                        continue
                    tex = photo_textures.get(b["id"]) if lod == 0 else None
                    buf.tag = i + 1
                    maker.make(b, i, buf, photo_tex=tex)
                    if b.get("landmark"):
                        add_signs(layout, b, buf, terr)
                buf.tag = 0
                street_props = streets_for_chunk(layout, cbox, terr, buf, detail=lod)
                deck_lamps = elevated_for_chunk(layout, cbox, terr, buf, detail=lod)
                rails_for_chunk(layout, cbox, terr, buf, detail=lod)
                barriers_for_chunk(layout, cbox, terr, buf, detail=lod)
                street_props = list(street_props or []) + (deck_lamps or [])
                if lod <= 1:
                    wires_for_chunk(layout, cbox, buf)
                path = out_dir / f"{entry['id']}_lod{lod}.npz"
                save_buf(buf, path)
                entry["files"][f"lod{lod}"] = path.name
                entry[f"tris_lod{lod}"] = buf.tri_count()
                if lod == 0:
                    tanks = list(maker.tank_spots)
                    kit = list(maker.kit_spots)
                    gates = list(street_props or [])
            props = props_by_chunk.get((cx, cy), []) + [{**t, "kind": "water_tank"} for t in tanks] + kit + gates
            entry["props"] = props
            entry["buildings"] = len(by_chunk.get((cx, cy), []))
            manifest["chunks"].append(entry)
            log(f"  chunk {entry['id']}: {entry['buildings']} buildings, "
                f"{entry['tris_lod0']:,} tris (lod1 {entry['tris_lod1']:,}, lod2 {entry['tris_lod2']:,}, "
                f"lod3 {entry['tris_lod3']:,}), {len(props)} props")
    # the shared window parts every chunk placed copies of
    (out_dir / "parts").mkdir(exist_ok=True)
    for name, pb in PARTS.items():
        save_buf(pb, out_dir / "parts" / f"{name}.npz")
    n_win = sum(1 for e in manifest["chunks"] for p in e["props"] if p.get("kind") == "win_part")
    manifest["parts"] = len(PARTS)
    log(f"  shared window parts: {len(PARTS)} parts, {n_win:,} copies placed")
    return manifest


def save_buf(buf: "Buf", path: Path) -> None:
    """One mesh buffer as .npz: per material, vertices, uvs, colours, triangles, building tags."""
    flat_arr = {}
    for m, d in buf.arrays().items():
        for k, v in d.items():
            flat_arr[f"{m}|{k}"] = v
    np.savez_compressed(path, **flat_arr)


def far_sea_mesh(layout, path):
    """The open sea past the build's edge (render only): the same sea surface and colours as the
    water inside, out to the horizon ring, at the level the build's own sea takes."""
    cfg = (layout.get("street_rules") or {}).get("sea") or {}
    far = shapely.union_all([_poly_from(d).buffer(0) for d in layout["sea_far"]])
    near = shapely.union_all([_poly_from(d).buffer(0) for d in layout.get("sea") or []]) if layout.get("sea") else Polygon()
    if far.is_empty:
        return None
    zf = TerrainField(layout)
    fx0, fy0, fx1, fy1 = layout["frame"]
    fbox = shapely.box(fx0, fy0, fx1, fy1)
    # the build's sea level: as streets_for_chunk sets it for the biggest sea water
    wps = [_poly_from(d).buffer(0) for d in layout["water"]]
    wps = [w for w in wps if not near.is_empty and near.intersection(w).area > 0.5 * w.area]
    if wps:
        w = max(wps, key=lambda q: q.area)
        rim = np.asarray(shapely.segmentize(w.exterior, 3.0).coords)
        zl = float(np.percentile(zf(rim[:, 0], rim[:, 1]), 10)) - 0.45
    else:
        c = np.asarray(fbox.exterior.coords)
        zl = float(np.min(zf(c[:, 0], c[:, 1]))) - 0.45
    # where this far sea meets land (not the frame, not the outer box)
    outer = shapely.box(*far.bounds).exterior.buffer(2.0)
    shore = far.boundary.difference(fbox.exterior.buffer(2.0)).difference(outer)
    buf = Buf()
    step = 60.0
    minx, miny, maxx, maxy = far.bounds
    xs = np.arange(np.floor(minx / step) * step, maxx, step)
    ys = np.arange(np.floor(miny / step) * step, maxy, step)
    X, Y = np.meshgrid(xs, ys)
    boxes = shapely.box(X.ravel(), Y.ravel(), X.ravel() + step, Y.ravel() + step)
    for g in shapely.intersection(boxes, far):
        for piece in getattr(g, "geoms", [g]):
            if piece.geom_type == "Polygon" and piece.area > 1.0:
                cap_polygon(buf, "sea", piece, flat(zl - 0.02), WHITE, uvscale=20.0)
    if not buf.v["sea"]:
        return None
    v = np.concatenate(buf.v["sea"])
    sh = rgb(cfg.get("shallow", "#6fc2bd")); dp = rgb(cfg.get("deep", "#1e5e74"))
    if not shore.is_empty:
        dd = shapely.distance(shapely.points(v[:, 0], v[:, 1]), shore)
        t = np.clip(dd / float(cfg.get("depth_run", 60.0)), 0, 1) ** 0.7
    else:
        t = np.ones(len(v))
    cols = (sh[None] * (1 - t)[:, None] + dp[None] * t[:, None]).astype(np.float32)
    sizes = [len(a) for a in buf.v["sea"]]
    buf.c["sea"] = list(np.split(cols, np.cumsum(sizes)[:-1]))
    flat_arr = {f"{m}|{k}": val for m, d in buf.arrays().items() for k, val in d.items()}
    np.savez_compressed(path, **flat_arr)
    return path
