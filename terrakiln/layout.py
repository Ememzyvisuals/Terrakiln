"""Merge the raw map layers into one game layout in local metres.

The layout is plain JSON so an agent (or a person) can read and edit it:
every building has a footprint, a floor count, a style and where its fronts are.
A building's recipe (from a photo) overrides the style pack defaults.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box, mapping
from shapely.ops import unary_union

from .fetch import Area, area_dir, load_layer
from .recipes import load_recipes
from .stylepack import load_stylepack

ROAD_WIDTH = {  # carriageway width in metres by Overture road class
    "motorway": 16.0, "trunk": 14.0, "primary": 12.0, "secondary": 10.0, "tertiary": 8.5,
    "residential": 7.0, "unclassified": 6.5, "living_street": 5.5, "service": 4.5,
    "pedestrian": 6.0, "footway": 2.5, "path": 2.0, "steps": 2.0, "cycleway": 2.5,
    "track": 3.5, "unknown": 5.0,
}
RAIL_WIDTH = {"subway": 9.0, "standard_gauge": 6.0, "light_rail": 8.0, "tram": 6.0}
WALK_ONLY = {"footway", "path", "steps", "pedestrian", "cycleway"}
LEVEL_HEIGHT = 7.0     # metres per Overture level for bridges and elevated rail
SIDEWALK = 2.2         # sidewalk width each side of a road
CHUNK = 200.0          # chunk size in metres


def seeded(key: str, salt: str = "") -> np.random.Generator:
    h = int(hashlib.sha1((key + salt).encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def local_crs(lon: float, lat: float):
    from pyproj import CRS, Transformer
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    return epsg, fwd


class Projector:
    def __init__(self, bbox):
        w, s, e, n = bbox
        self.lon0, self.lat0 = (w + e) / 2, (s + n) / 2
        self.epsg, self.fwd = local_crs(self.lon0, self.lat0)
        from pyproj import Transformer
        self.inv = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        self.x0, self.y0 = self.fwd.transform(self.lon0, self.lat0)

    def geom(self, g):
        def f(coords):
            x, y = self.fwd.transform(coords[:, 0], coords[:, 1])
            return np.column_stack([np.asarray(x) - self.x0, np.asarray(y) - self.y0])
        return shapely.transform(g, f)

    def to_lonlat(self, x, y):
        return self.inv.transform(x + self.x0, y + self.y0)

    def from_lonlat(self, lon, lat):
        x, y = self.fwd.transform(lon, lat)
        return x - self.x0, y - self.y0


# ---------------------------------------------------------------- terrain
class Terrain:
    """Smoothed Copernicus surface. It is a surface model (it sees roofs), so it is
    blurred hard and clamped to the low end, which keeps slopes and lagoon edges
    but drops building bumps."""

    def __init__(self, folder: Path, proj: Projector, size: tuple, open_land: bool = False):
        self.flat = True
        self.base = 0.0
        self.open_land = open_land
        p = folder / "raw" / "elevation.npy"
        if not p.exists():
            return
        meta = json.loads((folder / "raw" / "elevation.json").read_text())
        arr = np.load(p)
        arr = np.where(arr < -50, np.nan, arr)
        fill = np.nanpercentile(arr, 10)
        arr = np.nan_to_num(arr, nan=fill)
        from scipy.ndimage import gaussian_filter, minimum_filter
        if open_land:
            # open land with almost no buildings (desert dunes, hills): the surface model is the
            # ground itself, so keep its real shape and only take the 30 m pixel noise off
            g = gaussian_filter(arr, sigma=0.7)
        else:
            # remove building bumps: local minimum then blur
            g = minimum_filter(arr, size=5)
            g = gaussian_filter(g, sigma=3)
        rows, cols = g.shape
        lats = meta["north"] + (np.arange(rows) + 0.5) * meta["dy"]
        lons = meta["west"] + (np.arange(cols) + 0.5) * meta["dx"]
        self._grid = None
        if open_land:   # smooth (cubic) between the 30 m samples, so dune crests are curves, not facets
            from scipy.interpolate import RegularGridInterpolator
            order = np.argsort(lats)
            self._grid = (RegularGridInterpolator((lats[order], lons), g[order], method="cubic",
                                                  bounds_error=False, fill_value=None), proj)
        LON, LAT = np.meshgrid(lons, lats)
        X, Y = proj.fwd.transform(LON.ravel(), LAT.ravel())
        self.pts = np.column_stack([np.asarray(X) - proj.x0, np.asarray(Y) - proj.y0])
        self.vals = g.ravel()
        self.base = float(np.percentile(self.vals, 5))
        relief = float(np.percentile(self.vals, 95) - self.base)
        self.flat = relief < 1.5
        self.relief = relief
        from scipy.interpolate import LinearNDInterpolator
        self._f = LinearNDInterpolator(self.pts, self.vals - self.base, fill_value=0.0)

    def z(self, x, y):
        if self.flat:
            return np.zeros_like(np.asarray(x, dtype=float))
        if self._grid is not None:
            f, proj = self._grid
            x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
            lon, lat = proj.to_lonlat(x.ravel(), y.ravel())
            v = f(np.column_stack([np.asarray(lat), np.asarray(lon)])) - self.base
            return np.clip(v.reshape(x.shape), 0.0, None)
        return np.clip(self._f(np.asarray(x), np.asarray(y)), 0.0, None)


# ---------------------------------------------------------------- helpers
def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if hasattr(g, "geoms"):
        out = []
        for x in g.geoms:
            out += _polys(x)
        return out
    return []


def _road_rules(r: dict) -> dict:
    """What the map says about driving on a segment: one-way (+1 along its points, -1 against),
    the speed limit (m/s) and its real width (m), each only when it holds for the whole segment."""
    out = {}
    for a in r.get("access_restrictions") or []:
        w = a.get("when") or {}
        if a.get("access_type") != "denied" or a.get("between") or w.get("heading") not in ("forward", "backward"):
            continue
        if w.get("using") or w.get("during") or w.get("recognized") or w.get("vehicle"):
            continue
        modes = set(w.get("mode") or [])
        if modes and not modes & {"motor_vehicle", "car", "vehicle", "motorcar"}:
            continue
        out["oneway"] = 1 if w["heading"] == "backward" else -1
        break
    for sl in r.get("speed_limits") or []:
        mx = (sl or {}).get("max_speed") or {}
        if sl.get("between") or not mx.get("value"):
            continue
        v = float(mx["value"]) * (0.44704 if mx.get("unit") == "mph" else 1 / 3.6)
        if 2.0 < v < 45.0:
            out["speed"] = round(v, 2)
            break
    for wr in r.get("width_rules") or []:
        if wr.get("between") or not wr.get("value"):
            continue
        v = float(wr["value"])
        if 2.0 < v < 60.0:
            out["width"] = v
            break
    return out


def _level_profile(line: LineString, level_rules) -> np.ndarray | None:
    """Per-vertex height (m) from Overture level rules, with 45 m ramps."""
    if not level_rules:
        return None
    coords = np.asarray(line.coords)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(coords, axis=0).T))]
    L = seg[-1] if seg[-1] > 0 else 1.0
    t = seg / L
    z = np.zeros(len(coords))
    for r in level_rules:
        a, b = (r.get("between") or [0.0, 1.0])
        z[(t >= a - 1e-9) & (t <= b + 1e-9)] = max(0, r["value"]) * LEVEL_HEIGHT
    if z.max() <= 0:
        return None
    return z


RIVER_BRIDGE_Z = 2.5    # a short bridge over a river or canal sits just above its banks
CLEARANCE = LEVEL_HEIGHT  # a deck clears what it crosses by this much


def _settle_heights(elevated, road_lines, rail_lines, water):
    """Turn map layers into real deck heights. A map layer only says what goes over what, not how
    high: a Berlin railway viaduct marked layer 3 runs 7 m up, not 21 m. So each raised span, lowest
    layer first, sits one clearance above the highest thing it really crosses (the ground, a road, a
    track or a lower deck). A short span that crosses only water is a river bridge and stays just
    above its banks instead of climbing on steep ramps."""
    from shapely import STRtree
    ground = [r["line"] for r in road_lines if r["class"] not in WALK_ONLY]
    ground += [LineString(rl["coords"]) for rl in rail_lines if "_deck" not in rl and len(rl["coords"]) > 1]
    gtree = STRtree(ground) if ground else None
    spans = []      # (level, deck, i0, i1)
    for e in elevated:
        z = np.asarray(e["z"], float)
        lv = np.round(z / LEVEL_HEIGHT).astype(int)
        i = 0
        while i < len(lv):
            if lv[i] <= 0:
                i += 1
                continue
            j = i
            while j + 1 < len(lv) and lv[j + 1] == lv[i]:
                j += 1
            spans.append((int(lv[i]), e, i, j))
            i = j + 1
    spans.sort(key=lambda t: t[0])
    done = []       # (level, LineString, height)
    new_z = {id(e): np.asarray(e["z"], float).copy() for e in elevated}
    for lv, e, i0, i1 in spans:
        c = np.asarray(e["coords"], float)[max(0, i0 - 1):i1 + 2]
        if len(c) < 2:
            continue
        span = LineString(c)
        under = 0.0
        crosses = False
        if gtree is not None:
            for k in gtree.query(span):
                if ground[int(k)].crosses(span):
                    crosses = True
                    break
        for lv2, ln2, h2 in done:
            if lv2 < lv and ln2.crosses(span):
                crosses = True
                under = max(under, h2)
        wet = 0.0 if water.is_empty or not span.intersects(water) else span.intersection(water).length / span.length
        # over a river: a quay road or towpath under the bridge doesn't lift it to flyover height
        if span.length < 400 and lv <= 2 and under == 0 and (wet > 0.35 or (wet > 0.15 and not crosses)):
            h = RIVER_BRIDGE_Z
        else:
            h = under + CLEARANCE
        new_z[id(e)][i0:i1 + 1] = h
        done.append((lv, LineString(np.asarray(e["coords"], float)[i0:i1 + 1]) if i1 > i0 else span, h))
    for e in elevated:
        e["z"] = new_z[id(e)].tolist()


UNDER_DECK = ("tree", "street_tree", "palm", "plantain", "streetlight", "electric_pole", "billboard",
              "traffic_signal", "bus_shelter", "bush")


def _clear_under_decks(props, elevated, terrain):
    """Nothing tall grows or stands where a raised deck passes over: a palm in the median under a
    flyover would poke up through the carriageway."""
    from shapely import STRtree
    foots = []
    for e in elevated:
        c = np.asarray(e["coords"], float)
        z = np.asarray(e["z"], float)
        for i in range(len(c) - 1):
            if z[i] > 2.0 and z[i + 1] > 2.0:
                foots.append(LineString(c[i:i + 2]).buffer(e.get("width", 8.0) / 2 + 2.5, cap_style="flat"))
    if not foots:
        return
    tree = STRtree(foots)
    for kind in UNDER_DECK:
        items = props.get(kind)
        if not items:
            continue
        keep = []
        for q in items:
            pt = Point(q["x"], q["y"])
            if any(foots[int(j)].contains(pt) for j in tree.query(pt)):
                continue
            keep.append(q)
        props[kind] = keep


def _open_air_pieces(line: LineString, level_rules, flags):
    """Split a segment at its tunnels (negative level or is_tunnel) and return each open-air piece with
    its per-vertex height profile (None when it all sits on the ground)."""
    coords = np.asarray(line.coords)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(coords, axis=0).T))]
    L = seg[-1] if seg[-1] > 0 else 1.0
    t = seg / L
    under = np.zeros(len(coords), bool)
    for r in level_rules or []:
        if (r.get("value") or 0) < 0:
            a, b = (r.get("between") or [0.0, 1.0])
            under |= (t >= a - 1e-9) & (t <= b + 1e-9)
    for f in flags or []:
        if "is_tunnel" in (f.get("values") or []):
            a, b = (f.get("between") or [0.0, 1.0])
            under |= (t > a + 1e-9) & (t < b - 1e-9) if (a > 0 or b < 1) else np.ones(len(coords), bool)
    prof = _level_profile(line, level_rules)
    if not under.any():
        yield line, prof
        return
    i, n = 0, len(coords)
    while i < n:
        if under[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not under[j + 1]:
            j += 1
        if j > i:
            piece = LineString(coords[i:j + 1])
            if piece.length > 2:
                pp = None if prof is None else prof[i:j + 1]
                yield piece, (pp if pp is not None and pp.max() > 0 else None)
        i = j + 1


def _densify(line: LineString, step: float = 6.0) -> LineString:
    return shapely.segmentize(line, step)


ROOF_SHAPES = {"flat": "flat_parapet", "gabled": "gable_zinc", "hipped": "hipped_zinc",
               "pyramidal": "pyramid", "half_hipped": "half_hipped", "skillion": "shed_zinc",
               "lean_to": "shed_zinc", "saltbox": "gable_zinc", "gambrel": "gambrel", "mansard": "mansard",
               "dome": "dome", "onion": "onion", "round": "round", "cone": "cone", "conical": "cone",
               "side_hipped": "hipped_zinc", "side_half_hipped": "half_hipped", "crosspitched": "hipped_zinc"}
ROOF_MATERIALS = {"roof_tiles": "tile", "tile": "tile", "tiles": "tile", "clay": "tile", "slate": "slate",
                  "metal": "metal", "metal_sheet": "metal", "copper": "metal", "concrete": "concrete"}
CSS_COLOURS = {"white": "#f1efe9", "grey": "#9b9b97", "gray": "#9b9b97", "red": "#a8432f", "brown": "#7a5a3f",
               "yellow": "#e3c25a", "beige": "#ddd0b0", "blue": "#4f74a8", "green": "#5e8a55", "black": "#2a2a2a",
               "orange": "#d98a3e", "pink": "#d9a3a8", "cream": "#ece2c6", "maroon": "#6e2630", "silver": "#c0c0c0"}


def _colour(v):
    if not v or not isinstance(v, str):
        return None
    v = v.strip().lower()
    if v.startswith("#") and len(v) in (4, 7):
        return v if len(v) == 7 else "#" + "".join(ch * 2 for ch in v[1:])
    return CSS_COLOURS.get(v)


def _mapped_style(r) -> dict:
    """Style keys taken from the map itself (OSM roof:shape, roof:colour and building:colour, as
    Overture carries them). OSM2World and streets-gl build from these tags; here they override
    the style pack's guesses, and the building lists which keys came from the map."""
    out = {}
    rs = ROOF_SHAPES.get(str(r.get("roof_shape") or "").lower())
    if rs:
        out["roof"] = rs
    rc = _colour(r.get("roof_color"))
    if rc:
        out["roof_color"] = rc
    rm = ROOF_MATERIALS.get(str(r.get("roof_material") or "").lower())
    if rm:
        out["roof_material"] = rm
    try:
        rh = float(r.get("roof_height")) if r.get("roof_height") is not None else None
    except (TypeError, ValueError):
        rh = None
    if rh and 0.3 < rh < 40:
        out["roof_height"] = rh
    if r.get("roof_direction") is not None:
        try:   # compass degrees (0 north, clockwise) to an angle in the map's metres (0 east, anticlockwise)
            out["roof_dir"] = round(math.radians(90.0 - float(r["roof_direction"])), 4)
        except (TypeError, ValueError):
            pass
    if str(r.get("roof_orientation") or "").lower() == "across":
        out["roof_across"] = True
    fc = _colour(r.get("facade_color"))
    if fc:
        out["wall_color"] = fc
    fm = str(r.get("facade_material") or "").lower()
    fm = {"bricks": "brick", "sandstone": "stone", "limestone": "stone", "timber_framing": "wood",
          "wood": "wood", "timber": "wood", "render": "plaster", "plaster": "plaster", "stucco": "plaster",
          "concrete": "concrete", "cement_block": "concrete", "brick": "brick", "stone": "stone",
          "glass": "glass", "metal": "concrete"}.get(fm)
    if fm:
        out["wall_material"] = fm
    return out


def _parts(rows, proj, outline) -> list:
    """A building's mapped 3D parts, projected: footprint, min_height and height in metres above
    the ground (None where the map leaves them out) and roof kind. Parts that fall outside the
    building's own outline by much are dropped (a part filed under the wrong building)."""
    out = []
    near = outline.buffer(25)
    for r in rows:
        g = proj.geom(r["geometry"])
        for p in _polys(g):
            if p.area < 2.0 or not near.contains(p.representative_point()):
                continue
            p = shapely.geometry.polygon.orient(p.simplify(0.15), 1.0)
            if p.is_empty or p.geom_type != "Polygon":
                continue
            rs = str(r.get("roof_shape") or "").lower()
            roof = "dome" if rs in ("dome", "onion") else ROOF_SHAPES.get(rs)
            mh = r.get("min_height")
            h = r.get("height")
            out.append({"footprint": np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist(),
                        "min_height": float(mh) if mh else 0.0,
                        "height": float(h) if h else None, "roof": roof,
                        "floors": int(r["num_floors"]) if r.get("num_floors") else None})
    return out


def _rectangularity(poly: Polygon):
    mrr = poly.minimum_rotated_rectangle
    return poly.area / max(mrr.area, 1e-6), mrr


def _hex(c):
    return c if c.startswith("#") else "#" + c


# ---------------------------------------------------------------- main
# what a land-use class says a building is for: the walls, ground floor and roof follow from it,
# anywhere in the world (each style pack supplies its own colours for each use)
USE_OF = {"residential": "residential", "retail": "commercial", "commercial": "commercial",
          "industrial": "industrial", "works": "industrial", "port": "industrial", "depot": "industrial",
          "education": "institutional", "university": "institutional", "college": "institutional",
          "school": "institutional", "hospital": "institutional", "clinic": "institutional",
          "government": "institutional", "religious": "institutional", "military": "institutional"}


def _use_at(poly, tree, lst):
    if tree is None:
        return None
    c = poly.representative_point()
    best = None
    for i in tree.query(c):
        p, u = lst[int(i)]
        if p.contains(c) and (best is None or p.area < best[0]):
            best = (p.area, u)
    return best[1] if best else None


def _apply_use(style: dict, use, area_m2: float, has_front: bool, cfg: dict, rng) -> None:
    """Make a building look like what it is used for: sheds and plain walls in industrial land,
    shopfronts along the road in commercial land, institutional blocks on campuses and hospitals."""
    style["use"] = use or "mixed"
    if use == "industrial":
        style.update(ground_floor="plain", awning="none", sign_color=None, balconies="none",
                     window_style="louvre_bars", ground_height=cfg.get("industrial_ground_height", 4.5),
                     wall_color=str(rng.choice(cfg.get("industrial_wall_colors", ["#a7a59e", "#b9b4a8", "#8f9497"]))))
        if area_m2 > 200 and style.get("roof") != "flat_parapet":
            style["roof"] = "gable_zinc"
    elif use == "commercial" and has_front and area_m2 >= 25:
        if style.get("ground_floor") != "shops":
            style.update(ground_floor="shops", ground_height=cfg["ground_height"],
                         awning=str(rng.choice(["zinc", "fabric", "none"])))
    elif use == "institutional":
        style.update(ground_floor="plain" if area_m2 < 30 else "residential", awning="none", sign_color=None,
                     window_style=str(rng.choice(["glass_bars", "louvre_bars", "glass"])))
        if style.get("balconies") == "every_floor":
            style["balconies"] = "none"


def _norm_name(s):
    """A building or article name for matching: no brackets, spaces or punctuation, lower case."""
    if not s:
        return ""
    s = re.sub(r"[(（].*?[)）]", "", str(s))
    return re.sub(r"[\s\-_.,'·・]", "", s).lower()


def build_layout(slug: str, pack_name: str = "lagos", log=print) -> dict:
    folder = area_dir(slug)
    area = Area.load(folder)
    proj = Projector(area.bbox)
    pack = load_stylepack(pack_name)
    recipes = load_recipes(folder)
    w, s, e, n = area.bbox
    x1, y1 = proj.from_lonlat(w, s)
    x2, y2 = proj.from_lonlat(e, n)
    frame = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    # open land (desert, dunes, bare hills): so few buildings that the elevation model is the
    # ground itself, and its real shape is kept (3D dunes) instead of blurred flat
    try:
        n_bld = len(load_layer(folder, "buildings"))
    except Exception:
        n_bld = 0
    km2 = frame.area / 1e6
    open_land = bool((pack.cfg.get("street_rules") or {}).get("open_land", n_bld / max(km2, 0.01) < 25))
    terrain = Terrain(folder, proj, None, open_land=open_land)
    if open_land:
        log(f"  open land ({n_bld} buildings in {km2:.1f} km2): real terrain shape kept, relief {getattr(terrain, 'relief', 0):.0f} m")
    from .heights import HeightSampler
    heights = HeightSampler(folder / "raw", proj)
    if heights.obt is None and heights.ghsl is None:
        heights = None

    # ---- water
    water_polys, sea_polys, pool_polys, sea_far = [], [], [], []
    far_box = box(*frame.buffer(2800).bounds)
    water_wide = []     # rivers past the frame too: a bridge at the edge still knows it crosses water
    for r in load_layer(folder, "water"):
        g = proj.geom(r["geometry"])
        if g.geom_type in ("Polygon", "MultiPolygon"):
            got = _polys(g.intersection(frame))
            water_polys += got
            if r.get("class") not in ("swimming_pool",):
                water_wide.append(g.intersection(far_box))
            # open sea and swimming pools are drawn apart from lakes and lagoons (style pack rules)
            if r.get("class") in ("ocean", "sea", "bay", "strait") or r.get("is_salt"):
                sea_polys += got
                # the sea past the build's edge too, so the water runs on to the horizon
                far = g.intersection(far_box).difference(frame)
                if not far.is_empty:
                    sea_far.append(far.simplify(4.0))
            elif r.get("class") == "swimming_pool":
                pool_polys += got
    water = unary_union(water_polys) if water_polys else Polygon()
    sea = unary_union(sea_polys) if sea_polys else Polygon()
    pools = unary_union(pool_polys) if pool_polys else Polygon()
    sea_far = unary_union(sea_far) if sea_far and (pack.cfg.get("street_rules") or {}).get("sea") else Polygon()

    # ---- land use (clip, drop huge bogus polygons)
    landuse = []
    for r in load_layer(folder, "land_use"):
        g = proj.geom(r["geometry"])
        if g.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if g.area > frame.area * 40:  # a polygon for a whole port or ocean park
            continue
        clipped = g.intersection(frame)
        for p in _polys(clipped):
            if p.area > 20:
                landuse.append({"class": r.get("class"), "subtype": r.get("subtype"),
                                "name": (r.get("names") or {}).get("primary"), "poly": p})

    # ---- what the ground really is: green where the satellite photo is green
    from .imagery import fetch_imagery, green_ground
    sat_green = []
    if fetch_imagery(folder / "raw", area.bbox, log=log):
        sat_green = green_ground(folder / "raw", proj, frame.difference(water), log=log)

    # ---- roads and rail
    ground_roads, elevated, road_lines, rail_lines = [], [], [], []
    for r in load_layer(folder, "segments"):
        g = proj.geom(r["geometry"])
        if g.geom_type != "LineString" or g.length < 1:
            continue
        sub, cls = r.get("subtype"), r.get("class") or "unknown"
        if sub == "water":
            continue
        rr = _road_rules(r)
        if sub == "rail" and cls == "unknown" and not r.get("rail_flags") and not r.get("level_rules"):
            continue    # a line with no kind and no other tags: old, planned or under construction, no service
        g = _densify(g)
        # tunnels and underground stretches are cut out: only the open-air pieces are built
        for g, prof in _open_air_pieces(g, r.get("level_rules"), r.get("rail_flags") or r.get("road_flags")):
            if sub == "rail":
                if prof is not None and prof.max() > 0:
                    elevated.append({"kind": "rail", "class": cls, "width": RAIL_WIDTH.get(cls, 7.0),
                                     "coords": np.asarray(g.coords).tolist(), "z": prof.tolist(),
                                     "name": (r.get("names") or {}).get("primary")})
                # every track, on the ground or up on its viaduct: rails, sleepers and ballast
                rail_lines.append({"class": cls, "name": (r.get("names") or {}).get("primary"),
                                   "coords": np.round(np.asarray(g.coords), 3).tolist(),
                                   "z": (prof if prof is not None else np.zeros(len(g.coords))).round(2).tolist(),
                                   **({"_deck": elevated[-1]} if prof is not None and prof.max() > 0 else {})})
                continue
            if prof is not None and prof.max() > 0:
                # split: elevated part becomes a deck, ground part stays a road polygon
                coords = np.asarray(g.coords)
                up = prof > 0.01
                elevated.append({"kind": "road", "class": cls, "width": rr.get("width", ROAD_WIDTH.get(cls, 7)),
                                 "coords": coords.tolist(), "z": prof.tolist(),
                                 "name": (r.get("names") or {}).get("primary"),
                                 **{k: v for k, v in rr.items() if k != "width"}})
                # the ground runs either side of the deck, each its own road line (never a straight
                # line under the deck joining the two ramp feet)
                runs, cur = [], []
                for i in range(len(coords)):
                    if not up[i]:
                        cur.append(coords[i])
                    else:
                        if len(cur) >= 2:
                            runs.append(cur)
                        cur = []
                if len(cur) >= 2:
                    runs.append(cur)
                runs = [LineString(r_) for r_ in runs if LineString(r_).length > 1.0]
                if not runs:
                    continue
                g = runs[0] if len(runs) == 1 else MultiLineString(runs)
            width = rr.get("width", ROAD_WIDTH.get(cls, 6.0))
            for g1 in (g.geoms if g.geom_type == "MultiLineString" else [g]):
                road_lines.append({"class": cls, "line": g1, "width": width,
                                   "name": (r.get("names") or {}).get("primary"),
                                   **{k: v for k, v in rr.items() if k != "width"}})
                ground_roads.append((cls, g1.buffer(width / 2, cap_style="round", join_style="round", quad_segs=4)))

    _settle_heights(elevated, road_lines, rail_lines,
                    unary_union(water_wide) if water_wide else water)
    for rl in rail_lines:
        d = rl.pop("_deck", None)
        if d is not None:
            rl["z"] = np.round(np.asarray(d["z"]), 2).tolist()

    roads_union = unary_union([p for c, p in ground_roads if c not in WALK_ONLY]).intersection(frame)
    walks_union = unary_union([p for c, p in ground_roads if c in WALK_ONLY]).intersection(frame)
    walks_union = walks_union.difference(roads_union)
    car_lines = [r for r in road_lines if r["class"] not in WALK_ONLY]

    # ---- buildings
    places = []
    for r in load_layer(folder, "places"):
        g = proj.geom(r["geometry"])
        cat = r.get("basic_category") or ((r.get("categories") or {}).get("primary") if r.get("categories") else None)
        places.append((g, cat, (r.get("names") or {}).get("primary")))
    place_tree = shapely.STRtree([p[0] for p in places]) if places else None
    road_tree = shapely.STRtree([r["line"] for r in car_lines]) if car_lines else None

    lu_list = [(l["poly"], USE_OF.get(l["class"] or "", None)) for l in landuse]
    lu_list = [x for x in lu_list if x[1]]
    lu_tree = shapely.STRtree([x[0] for x in lu_list]) if lu_list else None
    raw_b = load_layer(folder, "buildings")
    # 3D parts mappers drew for a building (a tower's setbacks, a TV tower's spheres, a dome on a
    # hall): Overture building_part rows, each with its own footprint, height and min_height
    parts_of = {}
    for r in load_layer(folder, "building_parts"):
        if r.get("building_id"):
            parts_of.setdefault(r["building_id"], []).append(r)
    # the map misses many real buildings: add the built ground Google's 2.5D data shows
    from .infill import missing_buildings
    _ll = lambda g: shapely.transform(g, lambda a: np.column_stack(
        proj.inv.transform(a[:, 0] + proj.x0, a[:, 1] + proj.y0)))
    _ko = unary_union([roads_union.buffer(1.0), walks_union, water]).intersection(frame)
    raw_b = raw_b + missing_buildings(folder / "raw", raw_b, _ll(_ko), log=log)
    buildings = []
    occupied = []
    # an outline drawn round a whole compound (a secretariat, a campus) is not one building
    _cents = []
    for r in raw_b:
        try:
            _cents.append(proj.geom(r["geometry"]).centroid)
        except Exception:
            _cents.append(Point(1e9, 1e9))
    _ctree = shapely.STRtree(_cents)
    # real heights of named towers (Wikipedia): the 90 m height grid flattens a skyline
    wiki_pts = []
    if pack.cfg.get("street_rules", {}).get("wiki_heights", True):
        try:
            from .wiki_heights import wiki_heights, tower_height
            wnames = [(rr.get("names") or {}).get("primary") for rr in raw_b if rr.get("names")]
            for t_ in wiki_heights(folder, area.bbox, wnames, log=log):
                h_ = tower_height(t_)
                if h_ and t_.get("lat") is not None:
                    pt_ = Point(*proj.from_lonlat(t_["lon"], t_["lat"]))
                    # a tower the map already measures (its own height or 3D parts) needs no help,
                    # and its podium next door must not take the tower's height
                    known = False
                    for i_ in _ctree.query(pt_.buffer(60)):
                        rr = raw_b[int(i_)]
                        mh_ = max([float(rr.get("height") or 0)] +
                                  [float(q.get("height") or 0) for q in parts_of.get(rr.get("id"), [])])
                        if mh_ >= 0.6 * h_ and _cents[int(i_)].distance(pt_) < 60:
                            known = True
                            break
                    if not known:
                        wiki_pts.append((pt_, h_, t_.get("floors"), t_["title"]))
        except Exception as ex:
            log(f"  wikipedia heights skipped: {ex}")
    for r in raw_b:
        if r.get("is_underground"):
            continue
        g = proj.geom(r["geometry"])
        polys = _polys(g)
        if not polys:
            continue
        poly = max(polys, key=lambda p: p.area)
        poly = Polygon(poly.exterior).simplify(0.25, preserve_topology=True)
        if not poly.is_valid:
            poly = poly.buffer(0)
            if poly.geom_type != "Polygon":
                continue
        if poly.area < 6 or not frame.contains(poly.centroid):
            continue
        if poly.area > 15000 and sum(1 for i in _ctree.query(poly) if poly.contains(_cents[i])) >= 4:
            continue
        # a building should not sit on a road carriageway (bad data); trim it
        if roads_union.intersects(poly):
            cut = poly.difference(roads_union)
            cut = max(_polys(cut), key=lambda p: p.area, default=None)
            if cut is None or cut.area < 0.6 * poly.area:
                if cut is None or cut.area < 6:
                    continue
            poly = cut.simplify(0.25, preserve_topology=True)
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        bid = r["id"]
        rng = seeded(bid)
        area_m2 = poly.area

        # shops inside or right in front of the building
        shops = 0
        names = []
        if place_tree is not None:
            for i in place_tree.query(poly.buffer(3)):
                shops += 1
                if places[i][2]:
                    names.append(places[i][2])

        # floors and height
        hsrc = "data"
        rh, rsrc = heights.height(poly) if heights else (None, None)
        if r.get("height"):
            height = float(r["height"])
            floors = max(1, int(round(height / 3.2)))
        elif r.get("num_floors"):
            floors = int(r["num_floors"])
            height = None
        elif rsrc == "google_2.5d":
            hsrc = rsrc
            floors = max(1, min(40, 1 + int(round((rh - 3.6) / 3.0))))
            height = None
        elif rsrc == "ghsl":
            # one value per 90 m cell: keep it as the street average, vary per building
            hsrc = rsrc
            est = pack.estimate_floors(area_m2, shops, rng)
            floors = max(1, int(round(0.6 * rh / 3.2 + 0.4 * est)))
            height = None
        else:
            hsrc = "estimated"
            floors = pack.estimate_floors(area_m2, shops, rng)
            height = None
        # not where mappers drew the 3D parts: those carry their own heights and shape
        if not r.get("height") and wiki_pts and area_m2 >= 400 and bid not in parts_of:
            near = poly.buffer(10)
            bname = _norm_name((r.get("names") or {}).get("primary"))
            for pt, wh, wf, wt in wiki_pts:
                wn = _norm_name(wt)
                named = bool(bname and wn and (bname in wn or wn in bname))
                # the article's name on the building, or its point inside a big unnamed one
                ok = (named and poly.buffer(40).contains(pt)) or (not bname and area_m2 >= 800 and poly.contains(pt))
                if ok and wh > (height or floors * 3.2) + 6:
                    hsrc, height = "wiki", round(wh, 1)
                    floors = int(wf) if wf and 3.0 <= wh / wf <= 6.0 else max(1, int(round(wh / 3.9)))
                    log(f"  height from wikipedia: {wt} {height:.0f} m")
                    break
        if hsrc in ("ghsl", "estimated"):
            # a region's cap on guessed floors: Jumeirah villa plots stay at two storeys even where
            # the 90 m height cell averages in a tower down the road
            for max_area, max_floors in pack.cfg.get("floor_caps", []):
                if area_m2 < max_area:
                    floors = min(floors, int(max_floors))
                    break

        # which edges face a road (fronts)
        ext = np.asarray(poly.exterior.coords)[:-1]
        fronts = []
        for i in range(len(ext)):
            a, b = ext[i], ext[(i + 1) % len(ext)]
            L = float(np.hypot(*(b - a)))
            if L < 2.0 or road_tree is None:
                fronts.append(False)
                continue
            mid = Point((a + b) / 2)
            idx = road_tree.query_nearest(mid, max_distance=14)
            ok = False
            for j in np.atleast_1d(idx):
                rl = car_lines[int(j)]
                if rl["line"].distance(mid) < rl["width"] / 2 + 9:
                    ok = True
            fronts.append(ok)

        rect, _ = _rectangularity(poly)
        style = pack.default_style(area_m2=area_m2, floors=floors, shops=shops,
                                   has_front=any(fronts), rect=rect, rng=rng)
        mapped = _mapped_style(r)  # what mappers tagged (roof shape, roof and wall colour) wins over guesses
        use = _use_at(poly, lu_tree, lu_list)
        _apply_use(style, use, area_m2, any(fronts), pack.cfg, rng)
        style.update(mapped)
        b = {
            "id": bid, "footprint": np.round(ext, 3).tolist(), "area": round(area_m2, 1),
            "floors": floors, "height": height, "height_source": hsrc,
            "fronts": fronts, "shops": shops, "shop_names": names[:6],
            "name": (r.get("names") or {}).get("primary") if r.get("names") else None,
            "class": r.get("class"), "style": style, "recipe": None,
            "mapped": sorted(mapped),
        }
        if bid in recipes:
            b["recipe"] = recipes[bid]
            b["style"] = pack.apply_recipe(style, recipes[bid])
            if recipes[bid].get("floors"):
                b["floors"] = int(recipes[bid]["floors"])
                b["height"] = None
        cz = terrain.z(ext[:, 0], ext[:, 1])
        b["base_z"] = round(float(np.min(cz)), 3)
        if bid in parts_of:
            pl = _parts(parts_of[bid], proj, poly)
            if pl:
                b["parts"] = pl
        buildings.append(b)
        occupied.append(poly)
    bld_union = unary_union(occupied) if occupied else Polygon()
    log(f"  buildings kept: {len(buildings)}")
    # world families: each roof takes the colour the satellite photo shows for it (the detailed
    # city packs keep their own roofs). A colour a mapper tagged still wins.
    if pack.cfg.get("satellite_roofs") and buildings:
        from .imagery import roof_colours
        rc = roof_colours(folder / "raw", proj, occupied[-len(buildings):], log=log)
        for b, c in zip(buildings, rc):
            if c and "roof_color" not in b["mapped"] and not b.get("recipe"):
                b["style"]["sat_roof"] = c

    # ---- sidewalks
    side = []
    sw = float((pack.cfg.get("street_rules") or {}).get("sidewalk_width", SIDEWALK))
    for rl in car_lines:
        if rl["class"] in ("motorway", "service"):
            continue
        side.append(rl["line"].buffer(rl["width"] / 2 + sw, cap_style="flat", join_style="round", quad_segs=3))
    sidewalks = unary_union(side).difference(roads_union).difference(bld_union.buffer(0.05))
    sidewalks = sidewalks.difference(water).intersection(frame)

    # ---- ground: whatever is left is open ground (yards, lots, plaza)
    ground = frame.difference(water)

    canopy_used = False
    # ---- props by rules
    props = pack.place_props(car_lines=car_lines, sidewalks=sidewalks, roads=roads_union,
                             buildings=bld_union, landuse=landuse, water=water, frame=frame,
                             places=places, terrain=terrain, building_list=buildings)
    log(f"  props placed: {sum(len(v) for v in props.values())}")
    # what people have mapped on the street, where they mapped it (lamps, signals, benches, bins,
    # bollards, bus stops, trees, walls, fences, hedges); the pack's guesses make way for it
    from .mapped import mapped_street, merge as _merge_mapped
    _mapped, barriers = mapped_street(folder, proj, frame, car_lines, roads_union, bld_union, terrain, pack,
                                      pack.cfg.get("street_rules") or {}, log=log)
    _mapped_trees = _mapped.pop("tree", [])
    _merge_mapped(props, _mapped)
    # boats on the water and metro trains on the viaducts
    from .traffic import boats as _boats, trains as _trains
    _rules = pack.cfg.get("street_rules") or {}
    _trng = np.random.default_rng(4242)
    _b = _boats(_polys(water), sea, terrain, _rules, _trng)
    _t = _trains(elevated, terrain, frame, _rules, _trng, ground=rail_lines)
    def _have(f):
        try:
            return pack.prop_path(f).exists()
        except Exception:
            return False
    _b = [x for x in _b if _have(x["file"])]
    _t = [x for x in _t if _have(x["file"])]
    # cars and buses driving in their lanes, for films and a game's traffic to start from
    from .traffic import road_traffic as _road_traffic
    _P = pack.cfg.get("props") or {}
    _tf = dict(_rules.get("traffic") or {})
    _cars = _tf.get("cars") or ((_P.get("car") or {}).get("files") or [])
    _fleet = {"cars": [f for f in _cars if _have(f)],
              "buses": [f for f in _tf.get("buses", ["bus_city.glb"]) if _have(f)],
              "bus_share": float(_tf.get("bus_share", 0.06)),
              "others": [[f, s_] for f, s_ in _tf.get("others", []) if _have(f)]}
    _taken = [(q["x"], q["y"], 2.0 if k_ not in ("bus", "danfo") else 3.5)
              for k_, items in props.items() if k_ not in ("tree", "street_tree", "boat", "train")
              for q in items]
    from .traffic import activity_field
    _v = _road_traffic(car_lines, elevated, roads_union, terrain, frame, _rules, _fleet,
                       np.random.default_rng(777), taken=_taken, activity=activity_field(buildings))
    if _v:
        props["traffic"] = _v
    if _b:
        props["boat"] = _b
    if _t:
        props["train"] = _t
    log(f"  boats: {len(_b)}, train cars: {len(_t)}, vehicles in traffic: {len(_v)}")
    # the green ground goes in after the props, so the rules for parks do not fill it with palms
    for k, q in enumerate(sat_green):
        landuse.append({"class": "grass", "subtype": "satellite", "name": f"satellite green {k}", "poly": q})
    # real trees where the satellite photo shows crowns, sized by the canopy height map
    from .imagery import tree_points
    blocked = unary_union([bld_union.buffer(2.0), roads_union.buffer(1.5), water])
    tp = tree_points(folder / "raw", proj, frame, blocked, log=log) if sat_green else []
    if tp:
        from .canopy import fetch_canopy, heights_at
        fetch_canopy(folder / "raw", area.bbox, log=log)
        Pf = {k: v for k, v in pack.cfg["props"].items() if v is not None}
        tfiles, pfiles = Pf["tree"]["files"], (Pf.get("palm") or {}).get("files") or []
        if pack.cfg.get("satellite_palm_share") is not None:
            palm_share = pack.cfg["satellite_palm_share"]
        else:
            palm_share = 0.18
        arr = np.asarray(tp)
        zs = terrain.z(arr[:, 0], arr[:, 1])
        hs = heights_at(folder / "raw", proj, arr)
        trng = np.random.default_rng(5)
        trees, palms = [], []
        for (x, y), z, hh in zip(tp, zs, hs):
            sc = float(np.clip(hh / 9.0, 0.75, 1.5)) if hh and hh > 3 else float(trng.uniform(0.8, 1.25))
            palm = pfiles and trng.random() < palm_share
            lst, files = (palms, pfiles) if palm else (trees, tfiles)
            lst.append({"file": str(files[int(trng.integers(len(files)))]), "x": round(x, 2), "y": round(y, 2),
                        "z": round(float(z), 3), "heading": round(float(trng.uniform(0, 6.283)), 3),
                        "scale": round(sc, 2), "source": "satellite"})
        # the kerb trees the pack planted stay; satellite crowns right on top of them go
        kerb = [t for t in props.get("tree", []) if t.get("kerb")]
        if kerb:
            from shapely.strtree import STRtree
            kt = STRtree([Point(t["x"], t["y"]) for t in kerb])
            trees = [t for t in trees if not len(kt.query(Point(t["x"], t["y"]).buffer(3.5)))]
        trees = kerb + trees
        props["tree"] = [dict(t, id=f"tree_{i}") for i, t in enumerate(trees)]
        n0 = len(props.get("palm", []))
        props.setdefault("palm", []).extend(dict(t, id=f"palm_{n0 + i}") for i, t in enumerate(palms))
        canopy_used = True
    if _mapped_trees:
        _merge_mapped(props, {"tree": _mapped_trees})
    _clear_under_decks(props, elevated, terrain)
    if getattr(pack, "last_trade", None):
        log(f"  street trade: {pack.last_trade}")

    # ---- landmarks: known buildings get their own model or a fixed recipe
    from .landmarks import load_templates, apply as apply_landmarks

    def _force_recipe(b, rec):
        b["style"] = pack.apply_recipe(b["style"], rec)
        if rec.get("floors"):
            b["floors"] = int(rec["floors"])
            b["height"] = None
    apply_landmarks(load_templates(folder), buildings, props, terrain.z, log=log, recipe_fn=_force_recipe,
                    to_xy=proj.from_lonlat)

    # ---- landmark grounds: forecourt, lawn, trees, car park, fence
    from .surroundings import dress, clear_grounds
    # the roads that split one place from another, and the ones a gate may open onto
    MAJOR = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential")
    major = unary_union([r["line"].buffer(r["width"] / 2) for r in car_lines if r["class"] in MAJOR] or [Polygon()])
    gate_roads = unary_union([r["line"].buffer(r["width"] / 2) for r in car_lines
                              if r["class"] in MAJOR[1:]] or [Polygon()])
    clear_grounds(buildings, major, log=log)
    P = {k: v for k, v in pack.cfg["props"].items() if v is not None}
    g_paved, g_lawns, fences = dress(buildings, props, roads=roads_union, sidewalks=sidewalks, water=water,
                                     walks=walks_union, terrain_z=terrain.z, car_files=P["car"]["files"],
                                     tree_files=P["tree"]["files"], palm_files=(P.get("palm") or {}).get("files") or [], gate_roads=gate_roads, log=log)
    if g_paved:
        walks_union = unary_union([walks_union] + g_paved).difference(roads_union)
        sidewalks = sidewalks.difference(unary_union(g_paved))
    for k, q in enumerate(g_lawns):
        landuse.append({"class": "grass", "subtype": "landmark_grounds", "name": f"landmark lawn {k}", "poly": q})

    def pl(geoms):
        out = []
        for p in _polys(geoms):
            if p.area < 0.5:
                continue
            out.append({"exterior": np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist(),
                        "holes": [np.round(np.asarray(h.coords)[:-1], 3).tolist() for h in p.interiors]})
        return out

    # the railway is fenced off in real life: nothing stands on the track bed
    _track = [LineString(rl["coords"]).buffer(2.4) for rl in rail_lines
              if len(rl["coords"]) > 1 and min(rl["z"]) < 0.3]
    if _track:
        _tb = unary_union(_track)
        for k_ in list(props):
            if k_ in ("train", "boat", "traffic"):
                continue
            props[k_] = [q for q in props[k_] if not _tb.contains(Point(q["x"], q["y"]))]
    layout = {
        "slug": slug, "bbox": list(area.bbox), "epsg": proj.epsg,
        "origin_lonlat": [proj.lon0, proj.lat0],
        "frame": [frame.bounds[0], frame.bounds[1], frame.bounds[2], frame.bounds[3]],
        "chunk_size": CHUNK, "stylepack": pack_name, "street_rules": pack.cfg.get("street_rules", {}), "people_rules": pack.cfg.get("people_rules", {}),
        "terrain": {"flat": terrain.flat, "relief": round(getattr(terrain, "relief", 0.0), 2)},
        "buildings": buildings,
        "roads": pl(roads_union), "walkways": pl(walks_union), "sidewalks": pl(sidewalks),
        "water": pl(water), "sea": pl(sea), "sea_far": pl(sea_far), "pools": pl(pools), "ground": pl(ground),
        "landuse": [{"class": l["class"], "name": l["name"], **pl(l["poly"])[0]} for l in landuse if pl(l["poly"])],
        "road_lines": [{"class": r["class"], "width": r["width"], "name": r["name"],
                        **{k: r[k] for k in ("oneway", "speed") if k in r},
                        "coords": np.round(np.asarray(r["line"].coords), 3).tolist()} for r in car_lines],
        "elevated": elevated,
        "rail_lines": rail_lines,
        "barriers": barriers,
        "fences": fences,
        "props": props,
        "wires": pole_wires(props.get("pole", [])),
        "canopy_trees": canopy_used,
        "ground_cover": "satellite" if sat_green else "estimated",
    }
    if not terrain.flat:
        layout["terrain_grid"] = _terrain_grid(terrain, frame, step=4.0 if terrain.open_land else 10.0,
                                               taper=150.0 if terrain.open_land else 0.0)
    if open_land:
        layout["open_land"] = True
        tones = _land_tones(folder / "raw")
        if tones:   # the ground takes its colour from the satellite photo (orange erg, grey reg)
            layout["street_rules"] = {**layout["street_rules"], "ground_tones": tones}
    out = folder / "layout.json"
    out.write_text(json.dumps(layout))
    log(f"  layout written: {out}")
    return layout


def _land_tones(raw: Path):
    """Three ground tones from the satellite photo's own colour, scaled to multiply a sand scan."""
    try:
        import rasterio
        with rasterio.open(raw / "imagery.tif") as ds:
            a = ds.read(out_shape=(3, 256, 256)).reshape(3, -1).T.astype(float)
    except Exception:  # noqa: BLE001
        return None
    a = a[a.sum(1) > 30]
    if len(a) < 100:
        return None
    m = np.median(a, axis=0)
    base = np.clip(m / max(m.max(), 1.0) * 0.97, 0, 1)
    light = np.clip(base * 1.06 + 0.03, 0, 1)
    dark = np.clip(base * 0.86, 0, 1)
    return ["#%02x%02x%02x" % tuple(int(c * 255) for c in t) for t in (base, light, dark)]


def _terrain_grid(terrain, frame, step=10.0, taper=0.0):
    xs = np.arange(frame.bounds[0], frame.bounds[2] + step, step)
    ys = np.arange(frame.bounds[1], frame.bounds[3] + step, step)
    X, Y = np.meshgrid(xs, ys)
    Z = terrain.z(X.ravel(), Y.ravel()).reshape(X.shape)
    if taper > 0:   # open land eases down to the flat far backdrop over the last metres of the build
        d = np.minimum.reduce([X - frame.bounds[0], frame.bounds[2] - X, Y - frame.bounds[1], frame.bounds[3] - Y])
        k = np.clip(d / taper, 0, 1)
        Z = Z * (k * k * (3 - 2 * k))
    return {"x0": float(xs[0]), "y0": float(ys[0]), "step": step, "z": np.round(Z, 2).tolist()}


def find_buildings(slug: str, lat: float | None = None, lon: float | None = None,
                   radius: float = 60.0, street: str | None = None, limit: int = 12) -> list[dict]:
    """Candidates for matching a photo to a building."""
    folder = area_dir(slug)
    layout = json.loads((folder / "layout.json").read_text())
    proj = Projector(layout["bbox"])
    res = []
    centre = Point(proj.from_lonlat(lon, lat)) if lat is not None and lon is not None else None
    lines = [(r["name"], LineString(r["coords"])) for r in layout["road_lines"] if r.get("name")]
    for b in layout["buildings"]:
        poly = Polygon(b["footprint"])
        d = poly.distance(centre) if centre is not None else 0.0
        if centre is not None and d > radius:
            continue
        near = sorted(((ln.distance(poly), nm) for nm, ln in lines), key=lambda t: t[0])[:1]
        street_name = near[0][1] if near and near[0][0] < 20 else None
        if street and (not street_name or street.lower() not in street_name.lower()):
            continue
        c = poly.centroid
        lo, la = proj.to_lonlat(c.x, c.y)
        res.append({"id": b["id"], "distance_m": round(d, 1), "street": street_name,
                    "floors": b["floors"], "height_source": b["height_source"],
                    "footprint_m2": b["area"], "shops_inside": b["shops"],
                    "shop_names": b["shop_names"][:3], "has_recipe": bool(b["recipe"]),
                    "centre_lat": round(la, 6), "centre_lon": round(lo, 6),
                    "front_width_m": round(_front_width(b), 1)})
    res.sort(key=lambda r: r["distance_m"])
    return res[:limit]


def _front_width(b) -> float:
    ext = np.asarray(b["footprint"])
    best = 0.0
    for i, f in enumerate(b["fronts"]):
        if f:
            best = max(best, float(np.hypot(*(ext[(i + 1) % len(ext)] - ext[i]))))
    return best


def pole_wires(poles: list, reach: float = 48.0) -> list:
    """Overhead lines: each electricity pole is wired to the next pole along its street.
    A kerb pole faces the road (+X), so the street runs along its local Y axis."""
    out = []
    if len(poles) < 2:
        return out
    P = np.array([[p["x"], p["y"], p["z"], p["heading"], p.get("scale", 1.0)] for p in poles], np.float64)
    for i, (x, y, z, h, s) in enumerate(P):
        d = np.array([-np.sin(h), np.cos(h)])  # street direction at this pole
        v = P[:, :2] - [x, y]
        dist = np.hypot(v[:, 0], v[:, 1])
        ahead = v @ d
        ok = (dist > 8) & (dist < reach) & (ahead > 0.93 * dist)
        if not ok.any():
            continue
        j = int(np.argmin(np.where(ok, dist, np.inf)))
        out.append([round(float(x), 2), round(float(y), 2), round(float(z + 8.75 * s), 2),
                    round(float(P[j, 0]), 2), round(float(P[j, 1]), 2), round(float(P[j, 2] + 8.75 * P[j, 4]), 2),
                    round(float(h), 3)])
    return out



def add_traffic(slug: str, pack_name: str | None = None, log=print) -> int:
    """Put moving cars and buses into an area's existing layout.json without laying it out again,
    so an older build (with its edits and pinned facades) gets traffic for films and games."""
    from shapely.geometry import box as _box
    from .geometry import TerrainField, _poly_from
    from .traffic import road_traffic
    folder = area_dir(slug)
    lp = folder / "layout.json"
    layout = json.loads(lp.read_text())
    pack = load_stylepack(pack_name or layout.get("stylepack") or "global")
    rules = pack.cfg.get("street_rules") or {}

    class _T:   # the layout's own terrain grid, with the z() the traffic code asks for
        def __init__(self):
            self.f = TerrainField(layout)

        def z(self, x, y):
            return self.f(x, y)

    def have(f):
        try:
            return pack.prop_path(f).exists()
        except Exception:  # noqa: BLE001
            return False
    P = pack.cfg.get("props") or {}
    tf = dict(rules.get("traffic") or {})
    cars = tf.get("cars") or ((P.get("car") or {}).get("files") or [])
    fleet = {"cars": [f for f in cars if have(f)],
             "buses": [f for f in tf.get("buses", ["bus_city.glb"]) if have(f)],
             "bus_share": float(tf.get("bus_share", 0.06)),
             "others": [[f, s_] for f, s_ in tf.get("others", []) if have(f)]}
    car_lines = [{"class": r["class"], "width": r["width"], "name": r.get("name"),
                  "line": LineString(r["coords"])} for r in layout["road_lines"]
                 if r["class"] not in WALK_ONLY and len(r["coords"]) >= 2]
    roads = unary_union([_poly_from(d).buffer(0) for d in layout["roads"]])
    props = layout["props"]
    taken = [(q["x"], q["y"], 2.0 if k not in ("bus", "danfo") else 3.5)
             for k, items in props.items() if k not in ("tree", "street_tree", "boat", "train", "traffic")
             for q in items]
    from .traffic import activity_field
    v = road_traffic(car_lines, layout.get("elevated", []), roads, _T(), _box(*layout["frame"]), rules,
                     fleet, np.random.default_rng(777), taken=taken, activity=activity_field(layout["buildings"]))
    props["traffic"] = v
    lp.write_text(json.dumps(layout))
    log(f"  {slug}: {len(v)} vehicles in traffic")
    return len(v)
