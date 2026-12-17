"""Grounds around a landmark: a paved forecourt, lawn, trees, a car park and a perimeter fence,
fitted to the free space the map leaves around the building.

A template's "surroundings" block sets them (all optional; a kit has sensible defaults):

    reach      metres out from the building the grounds may spread (default 40)
    plaza      width of the paved forecourt all round, metres (0 for none)
    lawn       true | false: grass on the rest of the grounds
    trees      palm | tree | mixed | none, planted in a ring on the lawn
    tree_spacing  metres between trees (default 9)
    parking    number of parked cars on a paved lot beside the nearest road (0 for none)
    fence      true | false: a wall round the grounds with a gate facing the road

Photos fill these the same way they fill the shape: the agent looks at them (grass or bare
ground? palms or broad trees? a wall? cars?) and writes the numbers into the template.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

FIELDS = {
    "reach": "metres out from the building the grounds may spread",
    "plaza": "metres of paved forecourt all round, 0 for none",
    "lawn": "true | false", "trees": "palm | tree | mixed | none", "tree_spacing": "metres",
    "parking": "number of parked cars beside the nearest road, 0 for none",
    "fence": "true | false: a wall round the grounds with a gate facing the road",
    "from_photos": "false stops photos from setting lawn and paving",
}

DEFAULTS = {
    "stadium": {"reach": 45, "plaza": 12, "lawn": True, "trees": "palm", "parking": 60, "fence": True},
    "rotunda": {"reach": 60, "plaza": 16, "lawn": True, "trees": "palm", "parking": 40, "fence": False},
    "civic": {"reach": 35, "plaza": 7, "lawn": True, "trees": "mixed", "parking": 24, "fence": True},
    "tower": {"reach": 25, "plaza": 8, "lawn": True, "trees": "mixed", "parking": 16, "fence": False},
    "terminal": {"reach": 50, "plaza": 14, "lawn": True, "trees": "palm", "parking": 60, "fence": False},
    "mosque": {"reach": 20, "plaza": 6, "lawn": False, "trees": "palm", "parking": 0, "fence": True},
    "church": {"reach": 20, "plaza": 5, "lawn": True, "trees": "tree", "parking": 0, "fence": True},
}
# kits that stand in their own grounds: plain houses the map squeezes onto those grounds go
KEEP_CLEAR = ("stadium", "rotunda", "terminal", "civic")
# street clutter that does not belong on a landmark's grounds
CLEAR = ("stall", "parasol", "clutter", "goods", "chair", "litter", "trade", "kiosk", "bush", "plant_pot",
         "water_tank", "keke", "okada", "danfo", "bus", "taxi", "car", "tree", "palm", "plantain")


def _polys(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def settings(b) -> dict | None:
    lm = b.get("landmark") or {}
    sur = lm.get("surroundings")
    kit = (lm.get("shape") or {}).get("kit")
    if sur is None and kit not in DEFAULTS:
        return None
    if sur is False:
        return None
    out = dict(DEFAULTS.get(kit, {"reach": 30, "plaza": 6, "lawn": True, "trees": "mixed", "parking": 12,
                                  "fence": False}))
    out.update(sur or {})
    return out


def clear_grounds(buildings, roads, log=print) -> int:
    """A stadium, a theatre or a government house stands in its own walled grounds that you turn
    into from the road. Drop the plain buildings that stand on those grounds: within reach of the
    landmark and on its side of every road. Other landmarks and buildings with a recipe stay."""
    zones = []
    for b in buildings:
        lm = b.get("landmark") or {}
        st = settings(b)
        kit = (lm.get("shape") or {}).get("kit")
        if not st or lm.get("structure") or not st.get("clear", kit in KEEP_CLEAR):
            continue
        fp = Polygon(b["footprint"]).buffer(0)
        zones.append((fp, fp.buffer(float(st.get("reach", 40)) * 0.9)))
    if not zones:
        return 0
    rd = roads.buffer(-0.5) if roads is not None and not roads.is_empty else Polygon()
    keep, n = [], 0
    for o in buildings:
        if o.get("landmark") or o.get("recipe"):
            keep.append(o)
            continue
        c = Polygon(o["footprint"]).centroid
        drop = False
        for fp, zone in zones:
            if zone.contains(c):
                line = LineString([fp.centroid, c]).difference(fp)
                if line.is_empty or not line.intersects(rd):
                    drop = True
                    break
        if drop:
            n += 1
        else:
            keep.append(o)
    if n:
        buildings[:] = keep
        log(f"  grounds: cleared {n} plain building(s) off landmark grounds")
    return n


def dress(buildings, props, *, roads, sidewalks, water, walks, terrain_z, car_files, tree_files, palm_files,
          seed=5, gate_roads=None, log=print):
    """Returns (paved, lawns, fences): extra paved ground, lawn polygons and fence rings. Changes
    `props` in place: clears street clutter off the grounds and adds trees and parked cars."""
    rng = np.random.default_rng(seed)
    fps = [Polygon(b["footprint"]).buffer(0) for b in buildings]
    tree = shapely.STRtree(fps)
    paved, lawns, fences = [], [], []
    hard = unary_union([g for g in (roads, sidewalks, water) if g is not None and not g.is_empty])
    clear_zones = []

    def z(x, y):
        return float(terrain_z(np.array([x]), np.array([y]))[0])

    def add(kind, file, x, y, heading, scale=1.0):
        props.setdefault(kind, []).append({"file": file, "x": round(float(x), 2), "y": round(float(y), 2),
                                           "z": round(z(x, y), 2), "heading": round(float(heading), 3),
                                           "scale": round(float(scale), 3), "grounds": True})

    for i, b in enumerate(buildings):
        st = settings(b)
        if not st:
            continue
        fp = fps[i]
        R = float(st.get("reach", 40))
        near = [fps[j] for j in tree.query(fp.buffer(R + 5)) if j != i]
        others = unary_union([q.buffer(2.0) for q in near]) if near else Polygon()
        zone = fp.buffer(R, quad_segs=6).difference(fp).difference(hard.buffer(0.6)).difference(others)
        # keep the parts that touch the building (not a scrap across the road)
        touch = fp.buffer(max(1.5, float(st.get("plaza", 0)) + 1.0))
        zone = unary_union([p for p in _polys(zone) if p.intersects(touch)])
        if zone.is_empty or zone.area < 30:
            continue
        clear_zones.append(zone)
        # the gate opens onto a proper street near the grounds, not a lane inside them
        way_in = None
        if gate_roads is not None and not gate_roads.is_empty:
            near_rd = gate_roads.intersection(fp.buffer(R + 25))
            if not near_rd.is_empty:
                way_in = near_rd
        P = float(st.get("plaza", 0))
        plaza = fp.buffer(P, quad_segs=6).intersection(zone) if P > 0 else Polygon()
        rest = zone.difference(fp.buffer(P + 0.01)) if P > 0 else zone
        # car park: the part of the grounds nearest a road
        lot = Polygon()
        ncar = int(st.get("parking", 0))
        if ncar > 0 and not roads.is_empty:
            cand = rest.intersection(roads.buffer(30)).buffer(-1.0).buffer(1.0)
            pieces = sorted(_polys(cand), key=lambda p: -p.area)
            if pieces and pieces[0].area > 60:
                lot = pieces[0]
                placed = _park(lot, ncar, rng, car_files, add)
                log(f"  grounds: {placed} parked cars at {b['landmark']['name']}")
        paved_here = unary_union([g for g in (plaza, lot) if not g.is_empty]) if (not plaza.is_empty or not lot.is_empty) \
            else Polygon()
        if not paved_here.is_empty:
            paved.append(paved_here)
        lawn = rest.difference(lot.buffer(0.5)) if not lot.is_empty else rest
        if st.get("lawn", True):
            lawns += [p for p in _polys(lawn) if p.area > 8]
        # trees in a ring on the lawn
        kind = st.get("trees", "mixed")
        if kind != "none" and not lawn.is_empty:
            sp = float(st.get("tree_spacing", 9))
            ring = fp.buffer(P + 4.5, quad_segs=6).exterior
            ok = lawn.buffer(-1.8)
            n = max(1, int(ring.length / sp))
            for k in range(n):
                q = ring.interpolate(k * ring.length / n)
                if not ok.contains(q):
                    continue
                use_palm = kind == "palm" or (kind == "mixed" and rng.random() < 0.5)
                use_palm = use_palm and bool(palm_files)
                files = palm_files if use_palm else tree_files
                add("palm" if use_palm else "tree", files[int(rng.integers(len(files)))], q.x, q.y,
                    rng.uniform(0, 2 * math.pi), rng.uniform(0.9, 1.15))
        if st.get("fence"):
            outer = zone.buffer(-0.4)
            for pi_, p in enumerate(sorted(_polys(outer), key=lambda p: -p.area)):
                # straighten the steps the lot edges leave, so the wall runs in long clean lines
                p = p.simplify(1.8, preserve_topology=True)
                ring = shapely.segmentize(LineString(p.exterior.coords), 2.0)
                # the fence runs where the grounds meet a road or sidewalk, plus the open sides
                gate = None
                if not hard.is_empty:
                    to_rd = way_in if way_in is not None else hard
                    # near the street, but with room for a drive up to the building
                    d = [to_rd.distance(Point(c)) + 2.0 * max(0.0, 15.0 - fp.distance(Point(c))) for c in ring.coords]
                    # the gate faces the road, on the side of the building's main front where it can
                    gate = int(np.argmin(d))
                if pi_ > 0:
                    gate = None        # scraps of the grounds cut off by a lane get a plain wall
                fences.append({"coords": np.round(np.asarray(ring.coords), 3).tolist(), "gate": gate,
                               "entrance": gate is not None})
                if gate is not None and "entrance" not in b["landmark"]:
                    _entrance(b, fp, zone, np.asarray(ring.coords[gate]), paved, lawns, add, palm_files, rng)
        if not st.get("fence") and "entrance" not in b["landmark"] and not hard.is_empty:
            # open grounds: the way in still runs from the nearest road to the building
            big = max(_polys(zone), key=lambda p: p.area)
            pts = [Point(c) for c in shapely.segmentize(LineString(big.exterior.coords), 2.0).coords]
            to_rd = way_in if way_in is not None else hard
            d = [to_rd.distance(q) + 2.0 * max(0.0, 15.0 - fp.distance(q)) + 0.05 * fp.distance(q) for q in pts]
            _entrance(b, fp, zone, np.asarray(pts[int(np.argmin(d))].coords[0]), paved, lawns, add, palm_files, rng)
    # clear street clutter that ended up on the grounds
    if clear_zones:
        cz = unary_union(clear_zones)
        n0 = sum(len(v) for v in props.values())
        for k in CLEAR:
            if k in props:
                props[k] = [p for p in props[k] if p.get("grounds") or not cz.contains(Point(p["x"], p["y"]))]
        log(f"  grounds: cleared {n0 - sum(len(v) for v in props.values())} street props off landmark grounds")
    return paved, lawns, fences



def _entrance(b, fp, zone, g, paved, lawns, add, palm_files, rng):
    """A drive from the gate (or the roadside) to the building, palms along both sides: the way in."""
    to = np.asarray(fp.exterior.interpolate(fp.exterior.project(Point(g))).coords[0])
    dvec = to - g
    dl = float(np.hypot(*dvec))
    if dl > 4:
        dv = dvec / dl
        out_pt = g - dv * 4.0
        drive = LineString([out_pt, to + dv * 0.5]).buffer(3.6, cap_style="flat").intersection(
            zone.union(Point(*g).buffer(5.0)))
        if not drive.is_empty:
            paved.append(drive)
            lawns[:] = [q for q in (x.difference(drive.buffer(0.3)) for x in lawns) if not q.is_empty]
            lawns[:] = [q for x in lawns for q in _polys(x) if q.area > 8]
            nr = np.array([-dv[1], dv[0]])
            k, step = 0, 9.0
            while 4 + k * step < dl - 4:
                for sgn in (1, -1):
                    pt = g + dv * (4 + k * step) + nr * sgn * 5.2
                    if palm_files and zone.buffer(-0.8).contains(Point(*pt)) and not fp.buffer(2).contains(Point(*pt)):
                        add("palm", palm_files[int(rng.integers(len(palm_files)))], pt[0], pt[1],
                            rng.uniform(0, 2 * math.pi), rng.uniform(0.95, 1.1))
                k += 1
        b["landmark"]["entrance"] = {"at": [round(float(g[0]), 2), round(float(g[1]), 2)],
                                     "to": [round(float(to[0]), 2), round(float(to[1]), 2)]}


def _park(lot, n, rng, files, add):
    """Rows of parked cars (2.6 m bays, 5.5 m deep, a 6 m aisle every second row) in the lot."""
    mrr = lot.minimum_rotated_rectangle
    c = np.asarray(mrr.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e1) < np.hypot(*e2):
        e1, e2 = e2, e1
    u, v = e1 / np.hypot(*e1), e2 / np.hypot(*e2)
    ctr = np.asarray(lot.centroid.coords[0])
    Lu, Lv = np.hypot(*e1), np.hypot(*e2)
    inner = lot.buffer(-1.2)
    heading = math.atan2(v[1], v[0])
    placed = 0
    sv = -Lv / 2 + 3.0
    row = 0
    while sv < Lv / 2 - 2.5 and placed < n:
        su = -Lu / 2 + 1.5
        while su < Lu / 2 - 1.3 and placed < n:
            p = ctr + u * su + v * sv
            if inner.contains(Point(*p)) and rng.random() < 0.82:
                add("car", files[int(rng.integers(len(files)))], p[0], p[1], heading + (math.pi if row % 2 else 0.0)
                    + rng.normal(0, 0.03))
                placed += 1
            su += 2.6
        sv += 5.5 if row % 2 == 0 else 12.0
        row += 1
    return placed
