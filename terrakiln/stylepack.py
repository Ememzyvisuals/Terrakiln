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


def _merge(base, top):
    """Deep merge of two pack.json trees: dicts merge key by key, anything else is replaced.
    A null in the child pack switches a key off (no okadas in a New York pack)."""
    if not isinstance(base, dict) or not isinstance(top, dict):
        return top
    out = dict(base)
    for k, v in top.items():
        out[k] = _merge(base[k], v) if k in base and isinstance(v, dict) else v
    return out


def _pack_folder(name: str) -> Path:
    folder = Path(name) if Path(name).is_dir() else PACKS_DIR / name
    if not (folder / "pack.json").exists():
        raise FileNotFoundError(f"style pack '{name}' not found (looked in {folder})")
    return folder


def _link(src: Path, dst: Path):
    try:
        dst.symlink_to(src.resolve())
    except OSError:  # a filesystem without links: copy
        import shutil
        shutil.copy2(src, dst)


def pack_chain(folder: Path) -> list[Path]:
    """The pack and the packs it extends, base first: a region pack only says what differs."""
    chain, seen = [], set()
    while folder is not None:
        if folder.resolve() in seen:
            raise ValueError(f"style pack loop at {folder}")
        seen.add(folder.resolve())
        chain.insert(0, folder)
        parent = json.loads((folder / "pack.json").read_text()).get("extends")
        folder = _pack_folder(parent) if parent else None
    return chain


class StylePack:
    def __init__(self, folder: Path):
        self.folder = folder
        self.chain = pack_chain(folder)
        cfg: dict = {}
        for f in self.chain:
            c = json.loads((f / "pack.json").read_text())
            c.pop("extends", None)
            cfg = _merge(cfg, c)
        cfg["name"] = json.loads((folder / "pack.json").read_text())["name"]
        self.cfg = cfg
        self.name = self.cfg["name"]

    def find(self, rel: str) -> Path:
        """A file from the nearest pack in the chain that has it (the region pack's own first)."""
        for f in reversed(self.chain):
            if (f / rel).exists():
                return f / rel
        return self.folder / rel

    def blender_dir(self, out: Path) -> Path:
        """One folder that Blender can read: the merged pack.json, and textures, props and sky
        linked from the nearest pack that has each file. A pack with no parent is used as it is."""
        if len(self.chain) == 1:
            return self.folder
        import shutil
        if out.exists():
            shutil.rmtree(out)
        for sub in ("textures", "props"):
            (out / sub).mkdir(parents=True, exist_ok=True)
            for f in self.chain:  # base first, so the region's own files win
                for src in sorted((f / sub).glob("*")) if (f / sub).exists() else []:
                    dst = out / sub / src.name
                    if dst.is_symlink() or dst.exists():
                        dst.unlink()
                    _link(src, dst)
        # "texture_alias": {"ground": "sand"} reuses another texture set under this name
        for slot, src_name in (self.cfg.get("texture_alias") or {}).items():
            for src in sorted((out / "textures").glob(f"{src_name}_*")):
                dst = out / "textures" / (slot + src.name[len(src_name):])
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                _link(src.resolve(), dst)
        sky = self.find("sky.hdr")
        if sky.exists():
            _link(sky, out / "sky.hdr")
        (out / "pack.json").write_text(json.dumps(self.cfg, indent=1))
        return out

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
        so = c.get("style_options", {})  # what a region builds with; Lagos values are the defaults
        if area_m2 < rr["kiosk_area"]:
            roof = "shed_zinc"
        elif floors >= rr["flat_from_floors"]:
            roof = "flat_parapet"
        elif rect >= rr["hipped_min_rectangularity"]:
            roof = str(rng.choice(so.get("pitched_roofs", ["hipped_zinc", "hipped_zinc", "gable_zinc"])))
        elif rect >= rr.get("compound_min_rectangularity", 0.5) and area_m2 >= 40 and int(area_m2 * 997) % 10 < 6:
            # L and T shaped houses: a hipped roof over rectangles (geometry falls back to flat when
            # the shape does not break into rectangles). No rng draw, so the rest of the style holds.
            roof = so.get("compound_roof", "hipped_zinc")
        else:
            roof = "flat_parapet"
        shop_ground = has_front and (shops > 0 or rng.random() < c["shop_ground_chance_on_front"]) and area_m2 >= 25
        style = {
            "floor_height": c["floor_height"] + float(rng.uniform(-0.15, 0.2)),
            "ground_height": c["ground_height"] if shop_ground else c["floor_height"],
            "ground_floor": "shops" if shop_ground else ("plain" if area_m2 < 30 else "residential"),
            "shop_bays": None,
            "shutter_color": str(rng.choice(c["shutter_colors"])),
            "awning": str(rng.choice(so.get("awnings", ["zinc", "zinc", "fabric", "none"]))) if shop_ground else "none",
            "awning_color": str(rng.choice(c["awning_colors"])),
            "window_style": str(rng.choice(so.get("window_styles", ["louvre_bars", "louvre_bars", "glass_bars", "glass"]))),
            "windows_per_floor": None,
            "balconies": str(rng.choice(so.get("balconies", ["none", "none", "every_floor", "top_floor"]))) if floors >= 2 else "none",
            "roof": roof,
            "roof_color": str(rng.choice(so.get("roof_colors", ["rusty", "rusty", "galvanised"]))),
            "wall_color": str(rng.choice(c["wall_colors"])),
            "trim_color": str(rng.choice(c["trim_colors"])),
            "base_color": str(rng.choice(c["base_colors"])),
            "water_tanks": int(rng.integers(1, 3)) if roof == "flat_parapet" and area_m2 > 40 and (so.get("water_tank_chance", 1.0) >= 1.0 or rng.random() < so["water_tank_chance"]) else 0,
            "sign_color": str(rng.choice(c["sign_colors"])) if shop_ground and rng.random() < so.get("sign_chance", 0.7) else None,
            "front": "auto",
            "grime": float(rng.uniform(*so.get("grime", [0.15, 0.55]))),
            "seed": int(rng.integers(0, 2**31)),
        }
        # region switches that draw nothing from the rng, so Lagos layouts stay as they were
        if "flats" in so:  # the Lagos walk-up block (hipped roof, pilasters, carport)
            style["flats"] = so["flats"]
        if "wall_ads" in so:  # painted brand adverts on blank side walls
            style["wall_ads"] = so["wall_ads"]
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
        return self.find(f"props/{file}")

    def place_props(self, car_lines, sidewalks, roads, buildings, landuse, water, frame,
                    places, terrain, building_list) -> dict:
        # a pack can drop a prop kind by setting it to null (no okadas in Dubai, no stalls in New York)
        P = {k: v for k, v in self.cfg["props"].items() if v is not None}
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

        frame_in = frame.buffer(-0.5)

        def add(kind, file, x, y, heading, scale=1.0, r=1.0, dz=0.0, take=True):
            if file is None:  # this pack has no such prop
                return
            if not frame_in.contains(Point(x, y)):  # roads run past the edge; props stay inside the build
                return
            out.setdefault(kind, []).append({"file": file, "x": round(float(x), 2), "y": round(float(y), 2),
                                             "z": round(float(terrain.z(np.array([x]), np.array([y]))[0]) + dz, 2),
                                             "heading": round(float(heading), 3), "scale": scale})
            if take:
                taken.append(Point(x, y).buffer(r))

        def pick(spec):
            if not spec:
                return None
            return str(rng.choice(spec.get("files") or [spec["file"]]))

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
        # street trees first (New York planting pits, Gulf palm rows), so parked cars and pavement
        # life fit around them and not the other way round
        spec = P.get("street_tree")
        tree_pits = []
        if spec:
            for rl in car_lines:
                if rl["class"] not in spec["classes"]:
                    continue
                for side in (-1, 1):
                    for p, h, nx, ny in along(rl["line"], spec["spacing"], 0, jitter=spec.get("jitter", 3)):
                        off = (rl["width"] / 2 + spec.get("kerb_offset", 0.45)) * side
                        x, y = p.x + nx * off, p.y + ny * off
                        rr = spec.get("radius", 0.4)
                        if roads.contains(Point(x, y)) or not free(Point(x, y), rr):
                            continue
                        if rng.random() > spec.get("chance", 1.0) or not sidewalks.buffer(0.3).contains(Point(x, y)):
                            continue
                        add("tree" if spec.get("as", "tree") == "tree" else spec["as"], pick(spec), x, y,
                            rng.uniform(0, 6.28), scale=float(rng.uniform(*spec.get("scale", (0.85, 1.15)))), r=rr,
                            take=False)
                        out["tree" if spec.get("as", "tree") == "tree" else spec["as"]][-1]["kerb"] = True
                        tree_pits.append(Point(x, y).buffer(0.7))

        veh = [(k, v) for k, v in P.items() if isinstance(v, dict) and "per_100m" in v]
        keep_left = ((self.cfg.get("street_rules") or {}).get("traffic") or {}).get("side") == "left"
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
                    off = (w / 2 - spec.get("kerb_gap", 1.3)) * side
                    rr = spec.get("radius", 2.4)
                    group = int(rng.integers(1, spec.get("group", 1) + 1))
                    for gi in range(group):
                        # okadas wait in a line at the kerb; other traffic comes one at a time
                        dd = d + gi * spec.get("group_step", 1.1)
                        if dd > line.length - 1:
                            break
                        pg = line.interpolate(dd)
                        x = pg.x - math.sin(h) * off
                        y = pg.y + math.cos(h) * off
                        pt = Point(x, y)
                        if not roads.contains(pt) or not free(pt, rr + 0.2):
                            continue
                        # parked the way the traffic on that side drives (left-hand countries too)
                        heading = (h if side < 0 else h + math.pi) if not keep_left else (h if side > 0 else h + math.pi)
                        if spec.get("angled"):
                            heading += side * rng.uniform(0.5, 0.9)
                        add(kind, pick(spec), x, y, heading, r=rr)

        # ---- street trade, by street type (from Lagos street photos):
        #  * most trade sits in the shop fronts: goods racks, crates and tables set out against the
        #    wall under the shop's own awning, on some shops, not all
        #  * kerbside stalls come in small clusters at junctions, market entrances and bus stops,
        #    with gaps between clusters; a cluster mixes umbrella stalls, bare tables and traders
        #    with goods on the ground, so umbrellas are occasional
        #  * residential streets get no stalls; main roads get fewer, smaller clusters
        #  * a clear walking line is always left behind the kerbside stalls
        st = P.get("stall") or {}
        goods = P.get("goods")
        tr = P.get("trade", {})
        main_cls = set(tr.get("main_classes", ["primary", "secondary", "trunk"]))

        # junctions: road ends shared by three or more road pieces
        ends: dict = {}
        for rl in car_lines:
            if rl["class"] in ("motorway", "service"):
                continue
            for c in (rl["line"].coords[0], rl["line"].coords[-1]):
                k = (round(c[0] / 3), round(c[1] / 3))
                ends.setdefault(k, []).append(c)
        hot = [Point(np.mean([c[0] for c in v]), np.mean([c[1] for c in v])) for v in ends.values() if len(v) >= 3]
        n_junctions = len(hot)
        words = tuple(tr.get("hotspot_words", ["market", "bus", "motor park", "garage", "terminal"]))
        for pt, cat, name in places:
            txt = f"{cat or ''} {name or ''}".lower()
            if any(w in txt for w in words):
                hot.append(pt.centroid if pt.geom_type != "Point" else pt)
        hot_tree = shapely.STRtree(hot) if hot else None
        hot_r = tr.get("hotspot_radius", 28.0)

        def near_hot(pt):
            return hot_tree is not None and len(hot_tree.query(pt.buffer(hot_r))) > 0

        def street_kind(rl, pt):
            if shop_density(pt) >= st.get("min_shops_nearby", 10**6):
                return "market"
            if rl["class"] in main_cls:
                return "main"
            return "residential"

        def stall_unit(x, y, h, nx, ny, side, face, kind):
            """One trader's pitch: an umbrella stall, a bare table, or goods on the ground."""
            tx, ty = x + nx * 0.6 * side, y + ny * 0.6 * side
            r = rng.random()
            mix = tr.get("mix", {"umbrella": 0.4, "table": 0.35, "ground": 0.25})
            if r < mix["umbrella"]:
                add("parasol", pick(P.get("parasol")), x, y, face, r=1.3)
                add("stall", pick(st), tx, ty, h, r=1.0, take=False)
                n_goods, dz = int(rng.integers(2, 4)), st.get("table_height", 0.8)
            elif r < mix["umbrella"] + mix["table"]:
                add("stall", pick(st), tx, ty, h, r=1.0)
                n_goods, dz = int(rng.integers(2, 4)), st.get("table_height", 0.8)
            else:
                taken.append(Point(tx, ty).buffer(0.9))
                n_goods, dz = int(rng.integers(3, 6)), 0.0
            for k in range(n_goods):
                u = -0.7 + k * (1.4 / max(1, n_goods - 1)) + rng.uniform(-0.12, 0.12)
                gx, gy = tx + math.cos(h) * u, ty + math.sin(h) * u
                if dz == 0.0:
                    gx, gy = gx + nx * side * rng.uniform(-0.25, 0.25), gy + ny * side * rng.uniform(-0.25, 0.25)
                add("goods", pick(goods), gx, gy, rng.uniform(0, 6.28), dz=dz, take=False)
            cx, cy = tx + nx * 0.85 * side, ty + ny * 0.85 * side
            if rng.random() < st.get("chair_chance", 0.0) and not blocked.intersects(Point(cx, cy).buffer(0.3)):
                add("chair", (P.get("chair") or {}).get("file"), cx, cy, face + math.pi + rng.uniform(-0.4, 0.4), r=0.3, take=False)
            if rng.random() < P.get("clutter", {}).get("per_stall", 0.0):
                cx2, cy2 = x + math.cos(h) * 1.4, y + math.sin(h) * 1.4
                if free(Point(cx2, cy2), 0.35) and sidewalks.contains(Point(cx2, cy2)):
                    add("clutter", pick(P.get("clutter")), cx2, cy2, rng.uniform(0, 6.28), r=0.35)

        clusters = {"market": 0, "main": 0}
        cl_cfg = tr.get("clusters", {"market": {"chance": 0.6, "size": [2, 5], "gap": 35},
                                     "main": {"chance": 0.35, "size": [1, 3], "gap": 70}})
        walk_clear = tr.get("walk_clear", 1.2)
        step = tr.get("cluster_step", 8.0)
        for rl in car_lines:
            if rl["class"] in ("motorway", "service"):
                continue
            line, w = rl["line"], rl["width"]
            for side in (-1, 1):
                last = -1e9
                for p, h, nx, ny in along(line, step, 0, jitter=1.5):
                    kind = street_kind(rl, p)
                    cfg = cl_cfg.get(kind)
                    if not cfg or not near_hot(p):
                        continue
                    d0 = line.project(p)
                    if d0 - last < cfg["gap"] or rng.random() > cfg["chance"]:
                        continue
                    n = int(rng.integers(cfg["size"][0], cfg["size"][1] + 1))
                    placed = 0
                    for i in range(n):
                        d = d0 + i * rng.uniform(2.6, 3.4)
                        if d > line.length - 1:
                            break
                        q = line.interpolate(d)
                        off = (w / 2 + 1.0) * side
                        x, y = q.x + nx * off, q.y + ny * off
                        pt = Point(x, y)
                        # the stall and a walking line behind it must both fit on the pavement
                        bx = x + nx * side * (1.3 + walk_clear)
                        by = y + ny * side * (1.3 + walk_clear)
                        if not sidewalks.buffer(0.2).contains(pt.buffer(0.4)) or not free(pt, 1.1):
                            continue
                        # (the walking line may run on the pavement or the open ground in front of the houses)
                        if not frame.contains(Point(bx, by)) or roads.contains(Point(bx, by)) or blocked.intersects(
                                LineString([(x, y), (bx, by)]).buffer(0.5)):
                            continue
                        face = h - math.pi / 2 if side > 0 else h + math.pi / 2
                        stall_unit(x, y, h, nx, ny, side, face, kind)
                        placed += 1
                    if placed:
                        last = d0
                        clusters[kind] += 1

        # shop-front displays: goods set out against the wall of some shops, under their awning
        n_shopfront = 0
        sf = tr.get("shopfront", {"chance": 0.35, "bay": 4.0, "out": 0.9})
        for b in building_list:
            if (b.get("style") or {}).get("ground_floor") != "shops" or b.get("landmark"):
                continue
            ext = np.asarray(b["footprint"], dtype=float)
            poly = Polygon(ext)
            for i, f in enumerate(b.get("fronts") or []):
                if not f:
                    continue
                p0, p1 = ext[i], ext[(i + 1) % len(ext)]
                e = p1 - p0
                L = float(np.hypot(*e))
                if L < 3.0:
                    continue
                d = e / L
                nrm = np.array([d[1], -d[0]])
                mid = (p0 + p1) / 2
                if poly.contains(Point(*(mid + nrm * 0.5))):
                    nrm = -nrm
                for k in range(int(L // sf["bay"])):
                    if rng.random() > sf["chance"]:
                        continue
                    c = p0 + d * (sf["bay"] * (k + 0.5) + rng.uniform(-0.5, 0.5)) + nrm * sf["out"]
                    pt = Point(*c)
                    # the display stands just clear of the wall (blocked reaches 0.4 m out)
                    # on the pavement or the shop's own apron, never on the road
                    if not frame.contains(pt) or roads.buffer(0.6).intersects(pt.buffer(0.6)) or not free(pt, 0.6):
                        continue
                    h = math.atan2(d[1], d[0])
                    n_shopfront += 1
                    if rng.random() < 0.45:
                        add("stall", pick(st), c[0], c[1], h, r=0.6)
                        for g in range(int(rng.integers(2, 4))):
                            u = -0.6 + g * 0.6
                            add("goods", pick(goods), c[0] + d[0] * u, c[1] + d[1] * u, rng.uniform(0, 6.28),
                                dz=st["table_height"], take=False)
                    else:
                        taken.append(pt.buffer(0.6))
                        for g in range(int(rng.integers(3, 6))):
                            u = rng.uniform(-0.9, 0.9)
                            v = rng.uniform(-0.2, 0.3)
                            add("goods", pick(goods), c[0] + d[0] * u + nrm[0] * v,
                                c[1] + d[1] * u + nrm[1] * v, rng.uniform(0, 6.28), take=False)
        # everyday life between the busy spots: a car on a house's apron, a chair and crate where
        # someone sits, potted plants by a gate, a water drum; kept to the back of the pavement
        lf = tr.get("life", {"spacing": 12.0, "chance": {"residential": 0.5, "main": 0.35, "market": 0.3}})
        n_life = 0
        for rl in car_lines:
            if rl["class"] in ("motorway", "service"):
                continue
            line, w = rl["line"], rl["width"]
            for side in (-1, 1):
                for p, h, nx, ny in along(line, lf["spacing"], 0, jitter=lf["spacing"] / 3):
                    kind = street_kind(rl, p)
                    if rng.random() > lf["chance"].get(kind, 0.0):
                        continue
                    r = rng.random()
                    face = h - math.pi / 2 if side > 0 else h + math.pi / 2
                    if r < 0.3:
                        off = (w / 2 + 2.2 + 1.5) * side
                        x, y = p.x + nx * off, p.y + ny * off
                        pt = Point(x, y)
                        if frame.contains(pt) and not roads.buffer(0.5).intersects(pt.buffer(2.3)) and free(pt, 2.5):
                            add("car", pick(P.get("car")), x, y, h + (math.pi if rng.random() < 0.5 else 0.0), r=2.5)
                            n_life += 1
                        continue
                    off = (w / 2 + 1.85) * side
                    x, y = p.x + nx * off, p.y + ny * off
                    pt = Point(x, y)
                    if not sidewalks.buffer(0.2).contains(pt) or not free(pt, 0.6):
                        continue
                    if r < 0.6:
                        add("chair", (P.get("chair") or {}).get("file"), x, y, face + rng.uniform(-0.5, 0.5), r=0.6)
                        cx, cy = x + math.cos(h) * 0.7, y + math.sin(h) * 0.7
                        if rng.random() < 0.6 and free(Point(cx, cy), 0.3):
                            add("clutter", pick(P.get("clutter")), cx, cy, rng.uniform(0, 6.28), r=0.3)
                    elif r < 0.82 and P.get("plant_pot"):
                        for k in (-0.6, 0.6):
                            add("plant_pot", pick(P["plant_pot"]), x + math.cos(h) * k, y + math.sin(h) * k,
                                rng.uniform(0, 6.28), r=0.4, take=False)
                        taken.append(pt.buffer(1.0))
                    else:
                        add("clutter", pick(P.get("clutter")), x, y, rng.uniform(0, 6.28), r=0.5)
                    n_life += 1
        self.last_trade = {"life": n_life, "shopfront_displays": n_shopfront, "junctions": n_junctions, "hotspots": len(hot), "clusters": clusters}

        # big two-sided billboards beside the main roads, angled to face the traffic both ways,
        # where the board clears the buildings
        bb = P.get("billboard")
        if bb:
            for rl in car_lines:
                if rl["class"] not in bb["classes"]:
                    continue
                for p, h, nx, ny in along(rl["line"], bb["spacing"], 0, jitter=bb["spacing"] / 3):
                    s0 = 1 if rng.random() < 0.5 else -1
                    for side, off in ((s0, bb["offset"]), (s0, bb["offset"] + 3.0), (-s0, bb["offset"]),
                                      (-s0, bb["offset"] + 3.0)):
                        o = (rl["width"] / 2 + off) * side
                        x, y = p.x + nx * o, p.y + ny * o
                        hd = h + side * bb.get("angle", 0.55)   # board faces mostly along the road
                        bx, by = -math.sin(hd) * bb["half_width"], math.cos(hd) * bb["half_width"]
                        board = LineString([(x - bx, y - by), (x + bx, y + by)])
                        # the pole stands behind the pavement, never on it
                        if roads.buffer(1.0).contains(Point(x, y)) or sidewalks.buffer(1.0).contains(Point(x, y)) \
                                or board.buffer(1.2).intersects(blocked):
                            continue
                        if not free(Point(x, y), bb["radius"]):
                            continue
                        add("billboard", pick(bb), x, y, hd, r=bb["radius"])
                        break

        # litter in the gutters along the kerb
        lt = P.get("litter")
        if lt:
            for rl in car_lines:
                for side in (-1, 1):
                    for p, h, nx, ny in along(rl["line"], lt["spacing"], 0, jitter=lt["spacing"] / 2):
                        if rng.random() > lt["chance"]:
                            continue
                        off = (rl["width"] / 2 - 0.2) * side
                        x, y = p.x + nx * off, p.y + ny * off
                        add("litter", pick(lt), x, y, rng.uniform(0, 6.28), r=0.1, take=False)

        # electricity poles and street lights at the kerb
        if tree_pits:  # lamps and hydrants keep clear of the tree pits
            from shapely.ops import unary_union as _uu
            blocked = blocked.union(_uu(tree_pits))
        for kind in ("pole", "streetlight", "hydrant"):
            spec = P.get(kind)
            if not spec:
                continue
            for rl in car_lines:
                if rl["class"] not in spec["classes"]:
                    continue
                for side in ([1 if kind == "pole" else -1] if kind != "street_tree" else [-1, 1]):
                    for p, h, nx, ny in along(rl["line"], spec["spacing"], 0, jitter=spec.get("jitter", 3)):
                        off = (rl["width"] / 2 + spec.get("kerb_offset", 0.45)) * side
                        x, y = p.x + nx * off, p.y + ny * off
                        rr = spec.get("radius", 0.4)
                        if roads.contains(Point(x, y)) or not free(Point(x, y), rr):
                            continue
                        if kind == "street_tree":
                            if rng.random() > spec.get("chance", 1.0) or not sidewalks.buffer(0.3).contains(Point(x, y)):
                                continue
                            add("tree" if spec.get("as", "tree") == "tree" else spec["as"], pick(spec), x, y,
                                rng.uniform(0, 6.28), scale=float(rng.uniform(0.85, 1.15)), r=rr)
                            continue
                        # +X of a kerb prop faces the road (the street light arm reaches over it)
                        add(kind, spec.get("file") or pick(spec), x, y, h - (math.pi / 2 if side > 0 else -math.pi / 2), r=0.4)

        # palms: in parks on a loose grid, and now and then in open ground
        pm = P.get("palm") or {}
        palm_files = pm.get("files") or ([pm["file"]] if pm.get("file") else [None])
        open_ground = frame.difference(roads.buffer(1)).difference(buildings.buffer(2)).difference(sidewalks).difference(water)
        for lu in landuse:
            if lu["class"] not in ("park", "grass", "garden", "recreation_ground", "village_green"):
                continue
            poly = lu["poly"]
            minx, miny, maxx, maxy = poly.bounds
            s = pm.get("park_spacing", P.get("tree", {}).get("park_spacing", 9))
            for gx in np.arange(minx + s / 2, maxx, s):
                for gy in np.arange(miny + s / 2, maxy, s):
                    x, y = gx + rng.uniform(-2, 2), gy + rng.uniform(-2, 2)
                    pt = Point(x, y)
                    if poly.contains(pt) and free(pt, 1.5) and not roads.contains(pt):
                        tr = P.get("tree")
                        if tr and (not pm or rng.random() < tr["share"]):
                            add("tree", pick(tr), x, y, rng.uniform(0, 6.28),
                                scale=float(rng.uniform(0.85, 1.15)), r=2.5)
                        else:
                            add("palm", str(rng.choice(palm_files)), x, y, rng.uniform(0, 6.28),
                                scale=float(rng.uniform(0.9, 1.25)), r=1.5)
        for poly in _polys(open_ground):
            if poly.area < 40:
                continue
            n = rng.poisson(pm.get("open_ground_chance", P.get("tree", {}).get("open_ground_chance", 0.0)) * poly.area / 25)
            for _ in range(min(n, 6)):
                pt = _random_point(poly, rng)
                if pt is not None and free(pt, 1.6):
                    tr = P.get("tree")
                    u = rng.random()
                    if tr and (not pm or u < tr["share"]):
                        add("tree", pick(tr), pt.x, pt.y, rng.uniform(0, 6.28),
                            scale=float(rng.uniform(0.8, 1.1)), r=2.2)
                    elif "plantain" in P and u < (tr["share"] if tr else 0.0) + P["plantain"]["share"]:
                        add("plantain", pick(P["plantain"]), pt.x, pt.y, rng.uniform(0, 6.28),
                            scale=float(rng.uniform(0.85, 1.15)), r=1.4)
                    else:
                        add("palm", str(rng.choice(palm_files)), pt.x, pt.y, rng.uniform(0, 6.28),
                            scale=float(rng.uniform(0.85, 1.2)), r=1.6)

        # bushes along the foot of buildings that face open ground
        bu = P.get("bush")
        if bu:
            edge = buildings.buffer(2.6).boundary.intersection(open_ground)
            for ln in getattr(edge, "geoms", [edge]):
                if not isinstance(ln, LineString) or ln.length < 3:
                    continue
                for p, h, nx, ny in along(ln, bu["spacing"], 0, jitter=1.0):
                    if rng.random() < bu["chance"] and free(p, 0.5):
                        add("bush", pick(bu), p.x, p.y, rng.uniform(0, 6.28),
                            scale=float(rng.uniform(0.8, 1.3)), r=0.5)

        # container kiosks on open ground near a road
        ks = P.get("kiosk")
        near_road = roads.buffer(9)
        for poly in (_polys(open_ground.intersection(near_road)) if ks else []):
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
    return StylePack(_pack_folder(name))
