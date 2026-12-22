"""What people have mapped on the street, put where they mapped it.

Overture's infrastructure and land layers carry OpenStreetMap's street detail: street lamps,
traffic signals, benches, litter bins, bollards, bus stops, bicycle parking, fire hydrants, single
trees and tree rows, and walls, fences, hedges and other barriers as lines. Where a place has them
mapped, Terrakiln uses them at their real positions and turned the right way, and the pack's own
rules only fill in where nothing is mapped (a mapped lamp clears the pack's lamps near it, a mapped
tree clears the trees guessed from the satellite photo on the same spot).
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .fetch import load_layer

# (subtype, class) -> (prop kind, file, how it stands: "kerb" faces the road from its edge,
# "face" faces the nearest road where it is, "free" any way)
POINTS = {
    ("transportation", "street_lamp"): ("streetlight", None, "kerb"),
    ("pedestrian", "bench"): ("bench", "bench.glb", "face"),
    ("waste_management", "waste_basket"): ("litter_bin", "litter_bin.glb", "face"),
    ("barrier", "bollard"): ("bollard", "bollard.glb", "free"),
    ("transit", "bus_stop"): ("bus_shelter", "bus_shelter.glb", "kerb"),
    ("transit", "bicycle_parking"): ("bike_rack", "bike_rack.glb", "face"),
    ("emergency", "fire_hydrant"): ("hydrant", "fire_hydrant.glb", "kerb"),
}
# kinds the pack places by its own rules that a mapped one replaces nearby (metres)
CLEARS = {"streetlight": 18.0, "hydrant": 30.0, "bus_shelter": 25.0}
BARRIERS = {"wall": 2.0, "city_wall": 4.0, "retaining_wall": 1.2, "fence": 1.6, "hedge": 1.3,
            "guard_rail": 0.8, "handrail": 1.0, "jersey_barrier": 0.9}


def _road_near(car_lines, tree, p, reach=25.0):
    """(road line dict, distance along it) of the nearest car road within reach, else None."""
    best = None
    for j in tree.query(p.buffer(reach)):
        rl = car_lines[int(j)]
        d = rl["line"].distance(p)
        if d < reach and (best is None or d < best[0]):
            best = (d, rl)
    if best is None:
        return None
    rl = best[1]
    return rl, rl["line"].project(p)


def _frame_of(rl, t):
    line = rl["line"]
    a, b = line.interpolate(max(0.0, t - 1.5)), line.interpolate(min(line.length, t + 1.5))
    h = math.atan2(b.y - a.y, b.x - a.x)
    q = line.interpolate(t)
    return q, h, -math.sin(h), math.cos(h)   # point on the line, heading, left normal


def mapped_street(folder, proj, frame, car_lines, roads, buildings, terrain, pack, rules, log=print):
    """(props by kind, barrier lines) from the mapped street detail inside the frame."""
    P = {k: v for k, v in (pack.cfg.get("props") or {}).items() if v is not None}
    keep_left = (rules.get("traffic") or {}).get("side") == "left"
    inner = frame.buffer(-1.0)
    tree = shapely.STRtree([rl["line"] for rl in car_lines]) if car_lines else None
    out: dict[str, list] = {}

    def have(f):
        return f and pack.prop_path(f).exists()

    road_pad = roads.buffer(0.35)

    def off_road(x, y, nx, ny):
        """Step a kerb item out along the road's normal until it stands clear of the carriageway
        (the road can be wider than its line says at a junction or a bus bay)."""
        for k in range(17):
            q = Point(x + nx * 0.5 * k, y + ny * 0.5 * k)
            if not road_pad.contains(q):
                return q.x, q.y
        return None

    def add(kind, f, x, y, h, scale=1.0):
        p = Point(x, y)
        if not inner.contains(p) or buildings.contains(p):
            return
        z = float(terrain.z(np.array([x]), np.array([y]))[0])
        out.setdefault(kind, []).append({"file": f, "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
                                         "heading": round(h, 3), "scale": scale, "mapped": True})

    rows = load_layer(folder, "infrastructure")
    for r in rows:
        key = (r.get("subtype"), r.get("class"))
        g = proj.geom(r["geometry"])
        if g.geom_type != "Point":
            continue
        if key == ("transportation", "traffic_signals"):
            if tree is None or not have("traffic_signal.glb"):
                continue
            got = _road_near(car_lines, tree, g, 12.0)
            if got is None:
                continue
            rl, t = got
            signs = [rl["oneway"]] if rl.get("oneway") else [1, -1]
            for sign in signs:   # a pole at the kerb before the junction for each way in
                tt = min(max(t - sign * 7.0, 0.0), rl["line"].length)
                q, h, nx, ny = _frame_of(rl, tt)
                side = (1 if keep_left else -1) * sign      # the kerb drivers this way keep to
                off = rl["width"] / 2 + 0.6
                travel = h if sign > 0 else h + math.pi
                pos = off_road(q.x + nx * off * side, q.y + ny * off * side, nx * side, ny * side)
                if pos is not None:
                    add("traffic_signal", "traffic_signal.glb", *pos, travel + math.pi)   # lamps face the drivers coming in
            continue
        if key not in POINTS:
            continue
        kind, f, how = POINTS[key]
        if kind == "streetlight":
            f = (P.get("streetlight") or {}).get("file") or "streetlight.glb"
        if not have(f):
            continue
        x, y, h = g.x, g.y, 0.0
        got = _road_near(car_lines, tree, g) if tree is not None else None
        if got is not None and how != "free":
            rl, t = got
            q, hh, nx, ny = _frame_of(rl, t)
            side = 1 if (g.x - q.x) * nx + (g.y - q.y) * ny > 0 else -1
            if how == "kerb" or roads.contains(g):    # on the kerb, or pushed out of the carriageway
                off = rl["width"] / 2 + (0.45 if kind != "bus_shelter" else 2.2)
                pos = off_road(q.x + nx * off * side, q.y + ny * off * side, nx * side, ny * side)
                if pos is None:
                    continue
                x, y = pos
            h = math.atan2(-ny * side, -nx * side)      # +X faces the road
        add(kind, f, x, y, h)

    # trees: single mapped trees and tree rows (a tree every 7 m)
    tfiles = (P.get("tree") or {}).get("files") or []
    rng = np.random.default_rng(23)
    for r in load_layer(folder, "land"):
        if r.get("subtype") != "tree" or not tfiles:
            continue
        g = proj.geom(r["geometry"])
        pts = []
        if r.get("class") == "tree" and g.geom_type == "Point":
            pts = [g]
        elif r.get("class") == "tree_row" and g.geom_type == "LineString":
            pts = [g.interpolate(d) for d in np.arange(3.0, g.length, 7.0)]
        for p in pts:
            if roads.contains(p):
                continue
            add("tree", str(tfiles[int(rng.integers(len(tfiles)))]), p.x, p.y, float(rng.uniform(0, 6.283)),
                scale=round(float(rng.uniform(0.85, 1.2)), 2))

    # barriers as lines: walls, fences, hedges, retaining walls, guard rails
    barriers = []
    for r in rows:
        if r.get("subtype") != "barrier" or r.get("class") not in BARRIERS:
            continue
        g = proj.geom(r["geometry"])
        if g.geom_type == "Polygon":
            g = g.exterior
        if g.geom_type not in ("LineString", "LinearRing"):
            continue
        g = LineString(g.coords).intersection(frame)
        for part in (g.geoms if hasattr(g, "geoms") else [g]):
            if part.geom_type != "LineString" or part.length < 1.0:
                continue
            hgt = r.get("height")
            barriers.append({"class": r["class"], "coords": np.round(np.asarray(part.coords), 3).tolist(),
                             "height": float(hgt) if hgt and 0.3 < float(hgt) < 12 else BARRIERS[r["class"]]})
    n = sum(len(v) for v in out.values())
    if n or barriers:
        log(f"  mapped street detail: {n} items ({', '.join(f'{len(v)} {k}' for k, v in out.items())}), "
            f"{len(barriers)} walls, fences and hedges")
    return out, barriers


def merge(props: dict, mapped: dict) -> None:
    """Add the mapped items to props; drop the pack's guesses of the same kind near each one, and
    trees standing on a mapped tree's spot."""
    for kind, items in mapped.items():
        if not items:
            continue
        reach = CLEARS.get(kind, 3.5 if kind == "tree" else 0.0)
        if reach and props.get(kind):
            t = shapely.STRtree([Point(m["x"], m["y"]) for m in items])
            props[kind] = [p for p in props[kind]
                           if p.get("mapped") or not len(t.query(Point(p["x"], p["y"]).buffer(reach)))]
        base = len(props.get(kind, []))
        props.setdefault(kind, []).extend(dict(m, id=f"{kind}_m{base + i}") for i, m in enumerate(items))
