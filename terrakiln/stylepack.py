"""City style packs: the defaults a building gets when nobody gave it a photo.

A pack is a folder with pack.json (colours, floor counts, rules) and props/
(refined, game-ready GLB props). Packs are data, so a new city is a new folder.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

PACKS_DIR = Path(__file__).parent / "stylepacks"


def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for x in getattr(g, "geoms", []) for p in _polys(x)]


class StylePack:
    def __init__(self, folder: Path):
        self.folder = folder
        self.cfg = json.loads((folder / "pack.json").read_text())
        self.name = self.cfg["name"]

    # ------------------------------------------------------------ buildings
    def estimate_floors(self, area_m2: float, shops: int, rng) -> int:
        for limit, choices in self.cfg["floors_by_area"]:
            if area_m2 <= limit:
                f = int(rng.choice(choices))
                break
        if shops >= 3 and area_m2 > 60:
            f += int(self.cfg.get("market_floor_bonus", 0))
        return max(1, f)

    def default_style(self, area_m2, floors, shops, has_front, rect, rng) -> dict:
        c = self.cfg
        rr = c["roof_rules"]
        if area_m2 < rr["kiosk_area"]:
            roof = "shed_zinc"
        elif floors >= rr["flat_from_floors"]:
            roof = "flat_parapet"
        elif rect >= rr["hipped_min_rectangularity"]:
            roof = str(rng.choice(["hipped_zinc", "hipped_zinc", "gable_zinc"]))
        else:
            roof = "flat_parapet"
        shop_ground = has_front and (shops > 0 or rng.random() < c["shop_ground_chance_on_front"]) and area_m2 >= 25
        style = {
            "floor_height": c["floor_height"] + float(rng.uniform(-0.15, 0.2)),
            "ground_height": c["ground_height"] if shop_ground else c["floor_height"],
            "ground_floor": "shops" if shop_ground else ("plain" if area_m2 < 30 else "residential"),
            "shop_bays": None,
            "shutter_color": str(rng.choice(c["shutter_colors"])),
            "awning": str(rng.choice(["zinc", "zinc", "fabric", "none"])) if shop_ground else "none",
            "awning_color": str(rng.choice(c["awning_colors"])),
            "window_style": str(rng.choice(["louvre_bars", "louvre_bars", "glass_bars", "glass"])),
            "windows_per_floor": None,
            "balconies": str(rng.choice(["none", "none", "every_floor", "top_floor"])) if floors >= 2 else "none",
            "roof": roof,
            "roof_color": str(rng.choice(["rusty", "rusty", "galvanised"])),
            "wall_color": str(rng.choice(c["wall_colors"])),
            "trim_color": str(rng.choice(c["trim_colors"])),
            "base_color": str(rng.choice(c["base_colors"])),
            "water_tanks": int(rng.integers(1, 3)) if roof == "flat_parapet" and area_m2 > 40 else 0,
            "sign_color": str(rng.choice(c["sign_colors"])) if shop_ground and rng.random() < 0.7 else None,
            "front": "auto",
            "grime": float(rng.uniform(0.15, 0.55)),
            "seed": int(rng.integers(0, 2**31)),
        }
        return style

    def apply_recipe(self, style: dict, recipe: dict) -> dict:
        s = dict(style)
        for k, v in recipe.items():
            if k in ("building_id", "saved_at", "notes", "photo"):
                continue
            s[k] = v
        if recipe.get("ground_floor") == "shops":
            s["ground_height"] = self.cfg["ground_height"]
        elif recipe.get("ground_floor"):
            s["ground_height"] = s.get("floor_height", self.cfg["floor_height"])
        if recipe.get("photo"):
            s["photo"] = recipe["photo"]
        s["grime"] = min(s.get("grime", 0.3), 0.3)
        return s

    # ------------------------------------------------------------ props
    def prop_path(self, file: str) -> Path:
        return self.folder / "props" / file

    def place_props(self, car_lines, sidewalks, roads, buildings, landuse, water, frame,
                    places, terrain, building_list) -> dict:
        P = self.cfg["props"]
        out: dict[str, list] = {}
        rng = np.random.default_rng(7)
        blocked = buildings.buffer(0.4).union(water)
        taken = []  # small circles already used, to avoid overlap

        def free(pt: Point, r: float) -> bool:
            c = pt.buffer(r)
            if blocked.intersects(c):
                return False
            for t in taken[-400:]:
                if t.intersects(c):
                    return False
            return True

        def add(kind, file, x, y, heading, scale=1.0, r=1.0):
            out.setdefault(kind, []).append({"file": file, "x": round(float(x), 2), "y": round(float(y), 2),
                                             "z": round(float(terrain.z(np.array([x]), np.array([y]))[0]), 2),
                                             "heading": round(float(heading), 3), "scale": scale})
            taken.append(Point(x, y).buffer(r))

        def along(line: LineString, spacing: float, offset: float, jitter: float = 0.0):
            L = line.length
            n = int(L // spacing)
            for i in range(n):
                d = (i + 0.5) * spacing + rng.uniform(-jitter, jitter)
                d = min(max(d, 0.5), L - 0.5)
                p = line.interpolate(d)
                q = line.interpolate(min(d + 0.5, L))
                p0 = line.interpolate(max(d - 0.5, 0))
                dx, dy = q.x - p0.x, q.y - p0.y
                if dx == 0 and dy == 0:
                    continue
                h = math.atan2(dy, dx)
                nx, ny = -math.sin(h), math.cos(h)
                yield p, h, nx, ny

        shop_pts = [p[0] for p in places if p[1] and ("store" in p[1] or "shopping" in p[1])]
        shop_tree = shapely.STRtree(shop_pts) if shop_pts else None

        def shop_density(pt):
            if shop_tree is None:
                return 0
            return len(shop_tree.query(pt.buffer(30)))

        # vehicles on the carriageway, parked near the kerb, facing the traffic direction
        veh = [(k, P[k]) for k in ("danfo", "keke", "taxi", "truck", "car") if k in P]
        for rl in car_lines:
            line, w, cls = rl["line"], rl["width"], rl["class"]
            for kind, spec in veh:
                rate = spec["per_100m"].get(cls, 0)
                if rate <= 0 or line.length < 12:
                    continue
                n = rng.poisson(rate * line.length / 100)
                for _ in range(n):
                    d = rng.uniform(4, max(4.1, line.length - 4))
                    p = line.interpolate(d)
                    q = line.interpolate(min(d + 1, line.length))
                    h = math.atan2(q.y - p.y, q.x - p.x)
                    side = rng.choice([-1, 1])
                    off = (w / 2 - 1.3) * side
                    x = p.x - math.sin(h) * off
                    y = p.y + math.cos(h) * off
                    pt = Point(x, y)
                    if not roads.contains(pt) or not free(pt, 2.6):
                        continue
                    heading = h if side < 0 else h + math.pi  # drive on the right
                    files = spec.get("files") or [spec["file"]]
                    add(kind, str(rng.choice(files)), x, y, heading, r=2.4)

        # market stalls and parasols on the sidewalk edge where shops are dense
        st, pa = P["stall"], P["parasol"]
        for rl in car_lines:
            if rl["class"] in ("motorway", "service"):
                continue
            line, w = rl["line"], rl["width"]
            for side in (-1, 1):
                for p, h, nx, ny in along(line, st["spacing"], 0, jitter=0.4):
                    if shop_density(p) < st["min_shops_nearby"] or rng.random() < 0.35:
                        continue
                    off = (w / 2 + 1.0) * side
                    x, y = p.x + nx * off, p.y + ny * off
                    pt = Point(x, y)
                    if not sidewalks.buffer(0.2).contains(pt.buffer(0.6)) or not free(pt, 1.1):
                        continue
                    face = h - math.pi / 2 if side > 0 else h + math.pi / 2
                    if rng.random() < pa["share_of_stalls"]:
                        add("parasol", str(rng.choice(pa["files"])), x, y, face, r=1.0)
                    else:
                        add("stall", str(rng.choice(st["files"])), x, y, face, r=1.2)
                    if rng.random() < P["clutter"]["per_stall"]:
                        cx, cy = x + math.cos(h) * 1.3, y + math.sin(h) * 1.3
                        if free(Point(cx, cy), 0.35):
                            add("clutter", str(rng.choice(P["clutter"]["files"])), cx, cy,
                                rng.uniform(0, 6.28), r=0.35)

        # electricity poles and street lights at the kerb
        for kind in ("pole", "streetlight"):
            spec = P[kind]
            for rl in car_lines:
                if rl["class"] not in spec["classes"]:
                    continue
                side = 1 if kind == "pole" else -1
                for p, h, nx, ny in along(rl["line"], spec["spacing"], 0, jitter=3):
                    off = (rl["width"] / 2 + 0.45) * side
                    x, y = p.x + nx * off, p.y + ny * off
                    if roads.contains(Point(x, y)) or not free(Point(x, y), 0.4):
                        continue
                    # +X of a kerb prop faces the road (the street light arm reaches over it)
                    add(kind, spec["file"], x, y, h - (math.pi / 2 if side > 0 else -math.pi / 2), r=0.4)

        # palms: in parks on a loose grid, and now and then in open ground
        pm = P["palm"]
        open_ground = frame.difference(roads.buffer(1)).difference(buildings.buffer(2)).difference(sidewalks).difference(water)
        for lu in landuse:
            if lu["class"] not in ("park", "grass", "garden", "recreation_ground", "village_green"):
                continue
            poly = lu["poly"]
            minx, miny, maxx, maxy = poly.bounds
            s = pm["park_spacing"]
            for gx in np.arange(minx + s / 2, maxx, s):
                for gy in np.arange(miny + s / 2, maxy, s):
                    x, y = gx + rng.uniform(-2, 2), gy + rng.uniform(-2, 2)
                    pt = Point(x, y)
                    if poly.contains(pt) and free(pt, 1.5) and not roads.contains(pt):
                        add("palm", str(rng.choice(pm["files"])), x, y, rng.uniform(0, 6.28),
                            scale=float(rng.uniform(0.9, 1.25)), r=1.5)
        for poly in _polys(open_ground):
            if poly.area < 40:
                continue
            n = rng.poisson(pm["open_ground_chance"] * poly.area / 25)
            for _ in range(min(n, 6)):
                pt = _random_point(poly, rng)
                if pt is not None and free(pt, 1.6):
                    add("palm", str(rng.choice(pm["files"])), pt.x, pt.y, rng.uniform(0, 6.28),
                        scale=float(rng.uniform(0.85, 1.2)), r=1.6)

        # container kiosks on open ground near a road
        ks = P["kiosk"]
        near_road = roads.buffer(9)
        for poly in _polys(open_ground.intersection(near_road)):
            if poly.area < 25:
                continue
            n = rng.poisson(ks["per_hectare_open"] * poly.area / 10000 * 6)
            for _ in range(min(n, 3)):
                pt = _random_point(poly.buffer(-1.6), rng)
                if pt is None or not free(pt, 3.2):
                    continue
                nearest = min(((rl["line"].distance(pt), rl) for rl in car_lines), key=lambda t: t[0])[1]
                d = nearest["line"].project(pt)
                a, b = nearest["line"].interpolate(max(d - 1, 0)), nearest["line"].interpolate(d + 1)
                h = math.atan2(b.y - a.y, b.x - a.x)
                add("kiosk", ks["file"], pt.x, pt.y, h, r=3.2)
        return out


def _random_point(poly, rng, tries=20):
    if poly.is_empty:
        return None
    minx, miny, maxx, maxy = poly.bounds
    for _ in range(tries):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if poly.contains(p):
            return p
    return None


def load_stylepack(name: str) -> StylePack:
    folder = Path(name) if Path(name).is_dir() else PACKS_DIR / name
    if not (folder / "pack.json").exists():
        raise FileNotFoundError(f"style pack '{name}' not found (looked in {folder})")
    return StylePack(folder)
