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
            if not safe.contains(hull) or any(hull.buffer(8).intersects(o) for o in hulls):
                continue
            hulls.append(hull)
            out.append({"file": f, "x": round(p.x, 2), "y": round(p.y, 2), "z": round(zl, 2),
                        "heading": round(h, 3), "scale": 1.0})
            want -= 1
    return out


def trains(elevated, terrain, frame, rules, rng) -> list:
    """A metro train on each elevated rail line long enough for one: 4 to 6 cars on the deck."""
    spec = rules.get("trains") or {}
    if spec.get("off"):
        return []
    f = spec.get("file", "metro_car.glb")
    out = []
    inner = frame.buffer(-5)
    for e in elevated:
        if e.get("kind") != "rail":
            continue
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
        for _ in range(12):
            d0 = rng.uniform(10, line.length - span - 10)
            ds = [d0 + (k + 0.5) * (CAR_LEN + CAR_GAP) for k in range(n)]
            zs = np.interp(ds, s, z)
            if zs.min() < 4.0:
                continue   # keep the whole train up on the viaduct, off the ramps
            pts = [line.interpolate(d) for d in ds]
            if not all(inner.contains(p) for p in pts):
                continue
            for d, p, zz in zip(ds, pts, zs):
                a, b = line.interpolate(d - 2), line.interpolate(d + 2)
                h = math.atan2(b.y - a.y, b.x - a.x)
                zg = float(terrain.z(np.array([p.x]), np.array([p.y]))[0])
                out.append({"file": f, "x": round(p.x, 2), "y": round(p.y, 2), "z": round(zg + zz + 0.25, 2),
                            "heading": round(h, 3), "scale": 1.0})
            break
    return out
