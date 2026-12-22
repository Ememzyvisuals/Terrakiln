"""Spawn points and paths for games: where people walk and stand, where traffic drives, where okadas
and kekes wait, bus stops, and where the lights are at night.

Terrakiln builds the place, not the game, so it puts no characters in. Instead every build carries
named markers that a game drops its own characters, cars and lights onto. They live in
layout.json under "markers" (edit them there or with the MCP tools), go into scene.json, and are
exported as empties and line meshes in markers.glb.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union

LANE_W = 3.3
MAIN = {"primary", "secondary", "trunk", "tertiary"}


def _poly(d):
    from shapely.geometry import Polygon
    return Polygon(d["exterior"], d.get("holes") or []).buffer(0)


def _z(terr, x, y):
    return float(terr(x, y))


def _offset(line: LineString, d: float) -> LineString | None:
    try:
        o = line.offset_curve(d, join_style="round", quad_segs=2)
    except Exception:
        return None
    if o.is_empty or o.geom_type != "LineString" or o.length < 4:
        return None
    return o


def build_markers(layout: dict, terr, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    out = {"lanes": [], "pedestrian": [], "crowd": [], "okada_park": [], "keke_park": [], "bus_stop": [],
           "street_light": []}
    props = layout.get("props", {})
    taken = [Point(p["x"], p["y"]) for items in props.values() for p in items]
    ptree = shapely.STRtree(taken) if taken else None

    def free(pt, r):
        return ptree is None or not any(taken[i].distance(pt) < r for i in ptree.query(pt.buffer(r)))

    # traffic lanes: one or more lanes each way by road width, on the right or (where the pack drives
    # on the left) the left. Points run in the direction of travel, so a car follows them in order.
    keep_left = ((layout.get("street_rules") or {}).get("traffic") or {}).get("side") == "left"
    ks = 1 if keep_left else -1
    for k, rl in enumerate(layout.get("road_lines", [])):
        if rl["class"] in ("footway", "path", "pedestrian"):
            continue
        line = LineString(rl["coords"])
        if line.length < 8:
            continue
        per_side = max(1, int(round(rl["width"] / 2 / LANE_W)))
        for side in (1, -1):
            for j in range(per_side):
                d = (j + 0.5) * min(LANE_W, rl["width"] / 2 / per_side)
                o = _offset(line, ks * d * side)  # shapely: positive = left
                if o is None:
                    continue
                pts = list(o.coords) if side == 1 else list(o.coords)[::-1]
                pts = [(round(x, 2), round(y, 2), round(_z(terr, x, y) + 0.05, 2)) for x, y in pts]
                out["lanes"].append({"id": f"lane_{k}_{'f' if side == 1 else 'b'}{j}", "road": rl.get("name"),
                                     "class": rl["class"], "points": pts,
                                     "speed_kmh": 60 if rl["class"] in ("motorway", "trunk") else
                                     40 if rl["class"] in MAIN else 20})

    # people: spots along the pavements (every ~7 m, both sides, kept clear of props) and small
    # groups where trade happens (in front of stalls, at junctions)
    walk = [_poly(s) for s in layout.get("sidewalks", [])] + [_poly(s) for s in layout.get("walkways", [])]
    n = 0
    for poly in walk:
        if poly.area < 4:
            continue
        ring = poly.exterior
        for t in np.arange(3.5, ring.length, 7.0):
            p = ring.interpolate(t)
            # step a little inside the pavement from its edge
            q = None
            for dd in (0.9, 0.6):
                c = Point(*np.asarray(p.coords[0]))
                # find a point dd metres inward: try both normals of the ring at t
                a = np.asarray(ring.interpolate(max(0, t - 0.5)).coords[0])
                b = np.asarray(ring.interpolate(min(ring.length, t + 0.5)).coords[0])
                d = b - a
                L = float(np.hypot(*d)) or 1.0
                nrm = np.array([-d[1], d[0]]) / L
                for sgn in (1, -1):
                    cand = Point(*(np.asarray(c.coords[0]) + nrm * dd * sgn))
                    if poly.contains(cand) and free(cand, 0.7):
                        q = cand
                        break
                if q is not None:
                    break
            if q is None:
                continue
            n += 1
            out["pedestrian"].append({"id": f"ped_{n}", "x": round(q.x, 2), "y": round(q.y, 2),
                                      "z": round(_z(terr, q.x, q.y) + 0.15, 2),
                                      "heading": round(float(rng.uniform(0, 2 * math.pi)), 3)})
    n = 0
    for st in props.get("stall", []):
        if rng.random() > 0.5:
            continue
        h = st.get("heading", 0.0)
        # buyers stand on the customer side of the stall
        x, y = st["x"] + math.cos(h) * 1.4, st["y"] + math.sin(h) * 1.4
        n += 1
        out["crowd"].append({"id": f"crowd_{n}", "x": round(x, 2), "y": round(y, 2), "z": st.get("z", 0.0),
                             "heading": round(h + math.pi, 3), "size": int(rng.integers(1, 4)), "near": "stall"})

    # okada and keke parks: at junctions of main roads, on the pavement corner; bus stops along main
    # roads about every 250 m
    ends: dict = {}
    mains = []
    for rl in layout.get("road_lines", []):
        if rl["class"] in ("motorway", "service"):
            continue
        ln = LineString(rl["coords"])
        if rl["class"] in MAIN:
            mains.append((ln, rl))
        for c in (rl["coords"][0], rl["coords"][-1]):
            ends.setdefault((round(c[0] / 3), round(c[1] / 3)), []).append((c, rl["class"]))
    side_union = unary_union(walk) if walk else None
    np_ = nk = 0
    for v in ends.values():
        if len(v) < 3:
            continue
        cx, cy = float(np.mean([c[0][0] for c in v])), float(np.mean([c[0][1] for c in v]))
        busy = any(cl in MAIN for _, cl in v)
        if side_union is None:
            continue
        near = side_union.intersection(Point(cx, cy).buffer(18))
        if near.is_empty:
            continue
        spot = near.representative_point()
        if busy or rng.random() < 0.4:
            np_ += 1
            out["okada_park"].append({"id": f"okada_park_{np_}", "x": round(spot.x, 2), "y": round(spot.y, 2),
                                      "z": round(_z(terr, spot.x, spot.y) + 0.15, 2),
                                      "heading": round(math.atan2(cy - spot.y, cx - spot.x), 3),
                                      "slots": int(rng.integers(3, 8))})
        if busy and rng.random() < 0.5:
            far = near.difference(spot.buffer(5))
            if not far.is_empty:
                s2 = far.representative_point()
                nk += 1
                out["keke_park"].append({"id": f"keke_park_{nk}", "x": round(s2.x, 2), "y": round(s2.y, 2),
                                         "z": round(_z(terr, s2.x, s2.y) + 0.15, 2),
                                         "heading": round(math.atan2(cy - s2.y, cx - s2.x), 3),
                                         "slots": int(rng.integers(2, 5))})
    nb = 0
    for ln, rl in mains:
        for t in np.arange(120.0, ln.length - 40, 250.0):
            p = ln.interpolate(t)
            a = np.asarray(ln.interpolate(t - 1).coords[0]); b = np.asarray(ln.interpolate(t + 1).coords[0])
            d = (b - a) / (np.hypot(*(b - a)) or 1)
            nrm = np.array([d[1], -d[0]]) * (-ks)  # the kerb side, where buses stop
            q = np.asarray(p.coords[0]) + nrm * (rl["width"] / 2 + 1.1)
            nb += 1
            out["bus_stop"].append({"id": f"bus_stop_{nb}", "road": rl.get("name"), "x": round(float(q[0]), 2),
                                    "y": round(float(q[1]), 2), "z": round(_z(terr, q[0], q[1]) + 0.15, 2),
                                    "heading": round(math.atan2(d[1], d[0]), 3)})

    # night: fluorescent tubes and bulbs over shop fronts and gates, on a share of the shop bays
    out["shop_light"] = []
    from shapely.geometry import Polygon
    ns = 0
    for b in layout.get("buildings", []):
        if not b.get("shops"):
            continue
        fp = np.asarray(b["footprint"], dtype=float)
        poly = Polygon(fp)
        fr = b.get("fronts") or []
        gz = float(b.get("base_z", 0.0))
        for i in range(len(fp)):
            if i >= len(fr) or not fr[i]:
                continue
            a, c = fp[i], fp[(i + 1) % len(fp)]
            L = float(np.hypot(*(c - a)))
            if L < 3:
                continue
            u = (c - a) / L
            nrm = np.array([u[1], -u[0]])
            if poly.contains(Point(*((a + c) / 2 + nrm * 0.5))):
                nrm = -nrm
            for t in np.arange(2.0, L - 1.0, 5.5):
                if rng.random() > 0.55:
                    continue
                q = a + u * t + nrm * 0.45
                ns += 1
                out["shop_light"].append({"id": f"shop_light_{ns}", "x": round(float(q[0]), 2),
                                          "y": round(float(q[1]), 2), "z": round(gz + 2.9, 2),
                                          "tone": "cool" if rng.random() < 0.7 else "warm"})

    # night: old towns light their lanes from lanterns on the house walls, not poles at the kerb.
    # Packs that say so (street_rules.night.wall_lights = spacing in m) get one on the street side
    # of buildings every so often, where no street light already stands close by.
    out["wall_light"] = []
    wl = float(((layout.get("street_rules") or {}).get("night") or {}).get("wall_lights") or 0)
    if wl > 0:
        poles = [Point(p["x"], p["y"]) for p in props.get("streetlight", [])]
        lit = list(poles)
        nw = 0
        for b in layout.get("buildings", []):
            fr = b.get("fronts") or []
            fpd = b["footprint"]
            fp = np.asarray(fpd["exterior"] if isinstance(fpd, dict) else fpd, dtype=float)
            if len(fp) < 3:
                continue
            poly = Polygon(fp)
            gz = float(b.get("base_z", 0.0))
            for i in range(len(fp)):
                if i >= len(fr) or not fr[i]:
                    continue
                a, c = fp[i], fp[(i + 1) % len(fp)]
                L = float(np.hypot(*(c - a)))
                if L < 4:
                    continue
                u = (c - a) / L
                nrm = np.array([u[1], -u[0]])
                if poly.contains(Point(*((a + c) / 2 + nrm * 0.5))):
                    nrm = -nrm
                for t in np.arange(L / 2 % wl or wl / 2, L, wl):
                    q = a + u * t + nrm * 0.35
                    pt = Point(*q)
                    if any(o.distance(pt) < wl * 0.7 for o in lit):
                        continue
                    lit.append(pt)
                    nw += 1
                    out["wall_light"].append({"id": f"wall_light_{nw}", "x": round(float(q[0]), 2),
                                              "y": round(float(q[1]), 2), "z": round(gz + 4.6, 2)})

    # night: every street light's lamp heads (the model has two arms, 1.33 m each side, at 7.7 m)
    for i, s in enumerate(props.get("streetlight", [])):
        h = s.get("heading", 0.0)
        for sgn in (1, -1):
            out["street_light"].append({"id": f"light_{i}_{'a' if sgn > 0 else 'b'}",
                                        "x": round(s["x"] + math.cos(h) * 1.33 * sgn, 2),
                                        "y": round(s["y"] + math.sin(h) * 1.33 * sgn, 2),
                                        "z": round(s.get("z", 0.0) + 7.7, 2)})
    return out


def counts(markers: dict) -> dict:
    return {k: len(v) for k, v in markers.items()}
