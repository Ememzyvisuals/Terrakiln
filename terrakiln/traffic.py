"""Moving life on the map: boats on rivers, harbours and the sea, metro trains on elevated rail.

Placed as props ("boat", "train") so a game or a film can drive them along later: each boat
points along its river, each train car sits on its viaduct with the line's heading. Models come
from the style pack's props (tools/prepare_transport.py cleans them in Blender).
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.affinity import rotate, translate

# file -> (length, beam) in metres, as tools/prepare_transport.py saves them
BOATS = {"boat_river_cruise.glb": (62.0, 8.9), "ferry.glb": (38.0, 6.1), "boat_sightseeing.glb": (24.0, 9.8),
         "yacht.glb": (21.0, 10.5), "container_ship.glb": (150.0, 24.6)}
CAR_LEN = 19.5
CAR_GAP = 0.6


def _hull(x, y, h, L, B):
    r = Polygon([(-L / 2, -B / 2), (L / 2, -B / 2), (L / 2, B / 2), (-L / 2, B / 2)])
    return translate(rotate(r, h, origin=(0, 0), use_radians=True), x, y)


def boats(water_polys, sea, terrain, rules, rng) -> list:
    """Boats spread over each wide stretch of water, pointing along it (the way the banks run)."""
    spec = rules.get("boats") or {}
    if spec.get("off"):
        return []
    per_km2 = float(spec.get("per_km2", 22))
    out, hulls = [], []
    for wp in water_polys:
        if wp.area < 15000:
            continue
        rim = np.asarray(shapely.segmentize(wp.exterior, 3.0).coords)
        rz = terrain.z(rim[:, 0], rim[:, 1])
        is_sea = not sea.is_empty and sea.intersection(wp).area > 0.5 * wp.area
        zl = float(np.percentile(rz, 10)) - 0.45 if is_sea else float(np.min(rz)) - 0.6
        inner = wp.buffer(-12)
        if inner.is_empty:
            continue
        safe = wp.buffer(-3)
        x0, y0, x1, y1 = inner.bounds
        want = max(1, min(14, int(round(wp.area / 1e6 * per_km2))))
        tries = 0
        while want > 0 and tries < want * 40:
            tries += 1
            p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
            if not inner.contains(p):
                continue
            # the way the water runs here: along the nearest bank
            ring = wp.exterior if wp.interiors == [] else min([wp.exterior, *wp.interiors],
                                                                 key=lambda r: r.distance(p))
            d = ring.project(p)
            a, b = ring.interpolate(max(d - 15, 0)), ring.interpolate(min(d + 15, ring.length))
            h = math.atan2(b.y - a.y, b.x - a.x) + (math.pi if rng.random() < 0.5 else 0.0)
            room = ring.distance(p)
            names = [n for n in BOATS if n != "container_ship.glb"]
            if room > 45 and (is_sea or wp.area > 3e5) and rng.random() < 0.3:
                names = ["container_ship.glb"]
            f = str(rng.choice(names))
            L, B = BOATS[f]
            hull = _hull(p.x, p.y, h, L, B)
            # the water it will sail over in the next half minute stays clear of every other
            # boat's, so boats moving on a film or in a game never sail into each other
            run = BOAT_RUN
            swept = _hull(p.x + math.cos(h) * run / 2, p.y + math.sin(h) * run / 2, h, L + run, B)
            if not safe.contains(hull) or any(swept.buffer(8).intersects(o) for o in hulls):
                continue
            hulls.append(swept)
            out.append({"file": f, "x": round(p.x, 2), "y": round(p.y, 2), "z": round(zl, 2),
                        "heading": round(h, 3), "scale": 1.0})
            want -= 1
    return out


RAIL_TOP_DECK = 0.33    # slab track on a viaduct deck: rail top above the deck top
RAIL_TOP_GROUND = 0.66  # ballast, sleeper and rail on the ground


def trains(elevated, terrain, frame, rules, rng, ground=()) -> list:
    """A train on each rail line long enough for one: 4 to 6 cars on a viaduct deck, or on the
    ground track of a line that runs at grade."""
    spec = rules.get("trains") or {}
    if spec.get("off"):
        return []
    f = spec.get("file", "metro_car.glb")
    out = []
    inner = frame.buffer(-5)
    # every track (layout's rail_lines), each train either all on the ground or all up on one deck
    # level; without rail_lines (older layouts), the viaducts
    lines = list(ground) or [e for e in elevated if e.get("kind") == "rail"]
    for e in lines:
        c = np.asarray(e["coords"], dtype=np.float64)
        if len(c) < 2:
            continue
        line = LineString(c)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        z = np.asarray(e["z"], dtype=np.float64)
        n = int(rng.integers(4, 7))
        span = n * (CAR_LEN + CAR_GAP)
        if line.length < span + 30:
            continue
        # pick starts only where the line is inside the place (map lines can run on for kilometres)
        ins = [float(si) for si, q in zip(s, c) if inner.contains(Point(q))]
        if not ins or max(ins) - min(ins) < span + 10:
            continue
        for _ in range(24):
            d0 = rng.uniform(max(10, min(ins)), min(line.length - span - 10, max(ins) - span))
            ds = [d0 + (k + 0.5) * (CAR_LEN + CAR_GAP) for k in range(n)]
            zs = np.interp(ds, s, z)
            up = zs.max() > 0.3
            if up and (zs.min() < 4.0 or np.ptp(zs) > 1.5):
                continue   # keep the whole train up on one deck level, off ramps and flyover climbs
            pts = [line.interpolate(d) for d in ds]
            if not all(inner.contains(p) for p in pts):
                continue
            for d, p, zz in zip(ds, pts, zs):
                a, b = line.interpolate(d - 2), line.interpolate(d + 2)
                h = math.atan2(b.y - a.y, b.x - a.x)
                zg = float(terrain.z(np.array([p.x]), np.array([p.y]))[0])
                out.append({"file": f, "x": round(p.x, 2), "y": round(p.y, 2), "z": round(zg + (zz + RAIL_TOP_DECK if up else RAIL_TOP_GROUND), 2),
                            "heading": round(h, 3), "scale": 1.0})
            break
    return out


# ------------------------------------------------------------------ road traffic
# vehicles per 100 m of one lane, and lanes each way, by road class (a busy weekday afternoon)
LANE_DENSITY = {"motorway": 2.6, "trunk": 2.6, "primary": 2.4, "secondary": 1.9, "tertiary": 1.1,
                "residential": 0.35, "unclassified": 0.4, "living_street": 0.1, "service": 0.1}
LANES_EACH_WAY = {"motorway": 3, "trunk": 2, "primary": 2, "secondary": 1, "tertiary": 1}
# length in metres of each vehicle model, for the gaps between them
VEHICLE_LEN = {"bus_city.glb": 12.0, "bus_japan.glb": 10.5, "bus_crafter.glb": 6.8, "danfo.glb": 5.4,
               "danfo_crafter.glb": 6.8, "keke.glb": 2.7, "cargo_keke.glb": 3.0, "taxi_nyc.glb": 5.1,
               "trotro_crafter.glb": 6.8, "matatu_crafter.glb": 6.8, "trotro_cream.glb": 4.7, "trotro_blue.glb": 4.7,
               "trotro_green.glb": 4.7, "matatu_hiace.glb": 4.7, "minibus_taxi.glb": 4.7, "minibus_taxi_cream.glb": 4.7,
               "taxi_cairo.glb": 4.1, "service_taxi.glb": 4.8, "tuktuk.glb": 2.7, "okada.glb": 2.0, "motorbike.glb": 2.1}
BUS_ROADS = ("trunk", "primary", "secondary")


def deck_top(e, terrain):
    """Points along an elevated line and the height of its deck top, smoothed exactly as
    geometry.elevated_for_chunk builds the deck."""
    c = np.asarray(e["coords"], dtype=np.float64)
    z = np.asarray(e["z"], dtype=np.float64)
    k = 8
    if len(z) > 3:
        zp = np.pad(z, (k, k), mode="edge")
        z = np.convolve(zp, np.ones(k) / k, mode="same")[k:-k]
    zg = ground_z(terrain)(c[:, 0], c[:, 1])
    return c, zg + np.maximum(z, 0)


def ground_z(terrain):
    """Ground height function from either terrain object: the layout's (.z(x, y)) or the geometry
    step's TerrainField (called directly)."""
    f = getattr(terrain, "z", None)
    return f if callable(f) else terrain


PATH_STEP, PATH_STEPS = 4.0, 18    # 68 m of lane ahead of each vehicle
BOAT_RUN = 90.0                     # metres of water ahead kept clear for each boat
JUNCTION_CLEAR = 7.0                # metres kept clear before a road line's end (its junction)
MIN_LANE_OFF = 1.6                  # a lane's centre at least this far from the road's middle


def activity_field(buildings, cell: float = 50.0, radius: float = 150.0):
    """How busy each part of the place is, from how much floor space stands around it: streets in a
    dense block of offices and flats carry more cars than a road past a park. Returns f(x, y), about 1
    on average over the built-up area (so the pack's density stays the overall level), between 0.5
    and 1.6."""
    pts = []
    for b in buildings:
        fp = b.get("footprint")
        if not fp or len(fp) < 3:
            continue
        a = np.asarray(fp, float)
        area = 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
        floors = max(1.0, float(b.get("height") or 6.0) / 3.2)
        pts.append((a[:, 0].mean(), a[:, 1].mean(), area * floors))
    if len(pts) < 5:
        return lambda x, y: 1.0
    P = np.asarray(pts)
    x0, y0 = P[:, 0].min() - radius, P[:, 1].min() - radius
    nx = int((P[:, 0].max() + radius - x0) // cell) + 1
    ny = int((P[:, 1].max() + radius - y0) // cell) + 1
    G = np.zeros((nx, ny))
    np.add.at(G, (((P[:, 0] - x0) // cell).astype(int), ((P[:, 1] - y0) // cell).astype(int)), P[:, 2])
    k = int(radius // cell)
    S = np.zeros_like(G)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            if i * i + j * j <= k * k:
                S += np.roll(np.roll(G, i, 0), j, 1)
    built = S[S > 0]
    mean = float(built.mean()) if built.size else 1.0

    def f(x, y):
        i, j = int((x - x0) // cell), int((y - y0) // cell)
        v = S[i, j] if 0 <= i < nx and 0 <= j < ny else 0.0
        return float(np.clip((v / mean) ** 0.5, 0.5, 1.6))
    return f


def road_traffic(car_lines, elevated, roads, terrain, frame, rules, fleet, rng, taken=(), activity=None) -> list:
    """Cars and buses driving in their lanes, on the ground streets and up on the elevated roads.

    fleet: {"cars": [files], "buses": [files], "bus_share": float, "others": [[file, share], ...]}.
    taken: (x, y, radius) of things already standing on the road, kept clear.
    Each vehicle faces the way its lane runs (right-hand traffic unless rules say "side": "left"),
    gaps drawn so a lane holds about LANE_DENSITY vehicles per 100 m, none touching another."""
    spec = rules.get("traffic") or {}
    if spec.get("off") or not fleet.get("cars"):
        return []
    keep_left = spec.get("side", "right") == "left"
    dens = {**LANE_DENSITY, **(spec.get("density") or {})}
    scale = float(spec.get("busy", 1.0))
    others = fleet.get("others") or []
    inner = frame.buffer(-4)
    road_ok = roads.buffer(0.3)
    grid = {}
    for (px, py, pr) in taken:        # parked cars, stalls and the like already on the street
        grid.setdefault((int(px // 8), int(py // 8)), []).append((px, py, pr))

    def free(x, y, r):
        gx, gy = int(x // 8), int(y // 8)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for (px, py, pr) in grid.get((gx + i, gy + j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < (pr + r) ** 2:
                        return False
        return True

    def pick(cls):
        if cls in BUS_ROADS and fleet.get("buses") and rng.random() < fleet.get("bus_share", 0.06):
            return fleet["buses"][int(rng.integers(len(fleet["buses"])))]
        r = rng.random()
        for f, share in others:
            if r < share:
                return f
            r -= share
        return fleet["cars"][int(rng.integers(len(fleet["cars"])))]

    out = []

    def lane(line, zs_at, cls, width, sign, oneway=False):
        per = dens.get(cls, 0.2) * scale
        if activity is not None and cls not in ("motorway", "trunk"):   # through roads stay busy anywhere
            mid = line.interpolate(0.5, normalized=True)
            per *= activity(mid.x, mid.y)
        if per <= 0:
            return
        mean_gap = 100.0 / per
        if oneway:
            # one carriageway of a divided road: all its lanes run one way, spread across it
            n_lanes = max(1, int(round(width / 3.3)))
            lw = width / n_lanes
            offs = [-(width / 2) + (k + 0.5) * lw for k in range(n_lanes)]
        else:
            n_lanes = LANES_EACH_WAY.get(cls, 1)
            lw = width / 2 / n_lanes
            offs = [max((k + 0.5) * lw, MIN_LANE_OFF) for k in range(n_lanes)]   # room to pass oncoming
        for off in offs:
            d = float(rng.uniform(1, mean_gap))
            while d < line.length - 3:
                f = pick(cls)
                L = VEHICLE_LEN.get(f, 4.8)
                dm = d + L / 2 if sign > 0 else line.length - d - L / 2
                if not 2 < dm < line.length - 2:
                    break
                if not JUNCTION_CLEAR < dm < line.length - JUNCTION_CLEAR:   # keep the junction itself clear
                    d += L + 2.0
                    continue
                a, b = line.interpolate(dm - 1.5), line.interpolate(dm + 1.5)
                h = math.atan2(b.y - a.y, b.x - a.x)
                nx, ny = -math.sin(h), math.cos(h)       # left of the line's direction
                side = -1 if not keep_left else 1        # forward traffic keeps to this side
                s = side * sign
                p = line.interpolate(dm)
                x, y = p.x + nx * off * s, p.y + ny * off * s
                head = h if sign > 0 else h + math.pi
                r = L / 2 + 0.3
                pt = Point(x, y)
                ok = inner.contains(pt) and free(x, y, r)
                if ok and zs_at is None:
                    ok = road_ok.contains(Point(x + math.cos(head) * L / 2.2, y + math.sin(head) * L / 2.2)) and \
                        road_ok.contains(Point(x - math.cos(head) * L / 2.2, y - math.sin(head) * L / 2.2))
                if ok:
                    z = float(terrain.z(np.array([x]), np.array([y]))[0]) if zs_at is None else zs_at(dm)
                    # the road ahead in its lane, so a film or a game can drive it along curves
                    # and over hills without leaving the road or sinking into it
                    path = []
                    for k in range(PATH_STEPS):
                        dk = dm + sign * PATH_STEP * k
                        if not JUNCTION_CLEAR - 1.0 < dk < line.length - JUNCTION_CLEAR + 1.0:
                            break   # the lane ends at the stop line before the junction
                        a2, b2 = line.interpolate(max(0.0, dk - 1.5)), line.interpolate(min(line.length, dk + 1.5))
                        h2 = math.atan2(b2.y - a2.y, b2.x - a2.x)
                        q = line.interpolate(dk)
                        px_, py_ = q.x - math.sin(h2) * off * s, q.y + math.cos(h2) * off * s
                        pz = float(terrain.z(np.array([px_]), np.array([py_]))[0]) if zs_at is None else zs_at(dk)
                        path.append([round(px_, 2), round(py_, 2), round(pz + 0.06, 2)])
                    out.append({"file": f, "x": round(x, 2), "y": round(y, 2), "z": round(z + 0.06, 2),
                                "heading": round(head, 3), "scale": 1.0, "path": path})
                    grid.setdefault((int(x // 8), int(y // 8)), []).append((x, y, r))
                d += L + max(2.0, float(rng.exponential(max(mean_gap - L, 2.0))))

    # divided roads come as two one-way lines side by side. Each carriageway's traffic keeps to
    # the side away from its twin's (right-hand traffic: the twin lies to the drivers' left)
    big = [rl for rl in car_lines if rl["class"] in ("motorway", "trunk", "primary", "secondary", "tertiary")]
    tree = shapely.STRtree([rl["line"] for rl in big]) if big else None

    def direction(line, cls):
        """+1 or -1 if this line is one carriageway of a divided road, else 0."""
        if tree is None or line.length < 20:
            return 0
        votes = 0
        for t in (0.25, 0.5, 0.75):
            d = line.length * t
            p = line.interpolate(d)
            a, b = line.interpolate(max(0, d - 3)), line.interpolate(min(line.length, d + 3))
            tx, ty = b.x - a.x, b.y - a.y
            tl = math.hypot(tx, ty) or 1.0
            tx, ty = tx / tl, ty / tl
            for j in tree.query(p.buffer(40)):
                o = big[int(j)]["line"]
                if o.equals(line) or big[int(j)]["class"] != cls:
                    continue
                q = o.interpolate(o.project(p))
                dist = p.distance(q)
                if not 5 < dist < 40:
                    continue
                k = o.project(q)
                a2, b2 = o.interpolate(max(0, k - 3)), o.interpolate(min(o.length, k + 3))
                ox, oy = b2.x - a2.x, b2.y - a2.y
                ol = math.hypot(ox, oy) or 1.0
                if abs((tx * ox + ty * oy) / ol) < 0.92:
                    continue
                left = tx * (q.y - p.y) - ty * (q.x - p.x) > 0
                votes += 1 if left else -1
                break
        if abs(votes) < 2:
            return 0
        way = 1 if votes > 0 else -1          # twin on the left: drive along the line
        return -way if keep_left else way

    for e in elevated:
        if e.get("kind") != "road" or e.get("class") not in dens:
            continue
        c, top = deck_top(e, terrain)
        if len(c) < 2:
            continue
        line = LineString(c)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        zf = (lambda dm, s=s, top=top: float(np.interp(dm, s, top)))
        if e.get("oneway"):
            lane(line, zf, e["class"], e["width"], e["oneway"], oneway=True)
            continue
        for sign in (1, -1):
            lane(line, zf, e["class"], e["width"], sign)
    for rl in car_lines:
        if rl["class"] not in dens:
            continue
        # a one-way street as mapped; otherwise a divided road's carriageway found by its twin
        way = rl.get("oneway") or direction(rl["line"], rl["class"])
        if way:
            lane(rl["line"], None, rl["class"], rl["width"], way, oneway=True)
            continue
        for sign in (1, -1):
            lane(rl["line"], None, rl["class"], rl["width"], sign)
    return out
