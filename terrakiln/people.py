"""People on the street: traders standing by their stalls and people walking along the pavements.

The models are your own posed, low-poly people (GLB, feet at the origin, facing -y) kept in
~/.terrakiln/people/. With none there, nothing is added. People are stored as ordinary props of
kind "person", so they can be moved or deleted like any other prop.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

PEOPLE_VERSION = 2
# work clothes are rare on a market street: a builder in a hard hat shows up now and then
RARE = {"construction": 0.25, "cm0": 0.25}
SIDEWALK_TOP = 0.15   # pavements stand this far above the road
SKIP_NEAR = ("litter", "bush", "wire", "tree", "palm", "plantain")


def people_dir() -> Path:
    return Path.home() / ".terrakiln" / "people"


def people_files() -> list[str]:
    d = people_dir()
    return sorted(str(p) for p in d.glob("person_*.glb")) if d.exists() else []


def _poly(spec):
    if isinstance(spec, dict):
        return Polygon(spec["exterior"], spec.get("holes") or [])
    return Polygon(spec)


def _heading_facing(phi: float) -> float:
    """Model faces -y; turn it so it faces direction phi (radians, from +x)."""
    return phi + math.pi / 2


def add_people(layout: dict, terrain, log=print, force: bool = False) -> int:
    files = people_files()
    wts = np.array([min([v for k, v in RARE.items() if k in Path(f).name.lower()] or [1.0]) for f in files], float)
    wts = wts / wts.sum() if len(files) else wts
    props = layout.setdefault("props", {})
    if not files:
        return 0
    cast = sorted(Path(f).name for f in files)
    if not force and layout.get("people_version") == PEOPLE_VERSION and "person" in props \
            and layout.get("people_cast") == cast:
        return 0  # placed already, with the same models
    rng = np.random.default_rng(11)
    out = []

    def polys(key):
        ps = []
        for s in layout.get(key, []):
            try:
                p = _poly(s)
                if p.is_valid and not p.is_empty:
                    ps.append(p)
            except Exception:
                pass
        return ps

    walk = unary_union(polys("sidewalks") + polys("walkways")) if (layout.get("sidewalks") or layout.get("walkways")) else Polygon()
    blds = []
    keep_clear = []
    for b in layout.get("buildings", []):
        try:
            p = _poly(b["footprint"])
        except Exception:
            continue
        blds.append(p)
        if (b.get("landmark") or {}):
            keep_clear.append(p.buffer(25))   # landmark fronts stay as designed
    blocked = unary_union([p.buffer(0.3) for p in blds] + keep_clear) if blds else Polygon()
    pts = [Point(p["x"], p["y"]) for k, items in props.items() if k not in SKIP_NEAR and k != "person" for p in items]
    tree = shapely.STRtree(pts) if pts else None
    mine: list[Point] = []

    def free(x, y, r=0.55):
        pt = Point(x, y)
        if blocked.contains(pt):
            return False
        if tree is not None and len(tree.query(pt.buffer(r))) > 0:
            return False
        return all(m.distance(pt) > 0.7 for m in mine[-60:])

    def put(x, y, phi, on_walk):
        z = float(terrain(np.array([x]), np.array([y]))[0]) + (SIDEWALK_TOP if on_walk else 0.0)
        out.append({"file": str(rng.choice(files, p=wts)), "x": round(float(x), 2), "y": round(float(y), 2),
                    "z": round(z, 2), "heading": round(_heading_facing(phi + rng.uniform(-0.35, 0.35)), 3),
                    "scale": round(float(rng.uniform(0.93, 1.06)), 3)})
        mine.append(Point(x, y))

    # traders: one by most stalls, standing beside the chair where there is one
    stalls = props.get("stall", [])
    chairs = props.get("chair", [])
    ctree = shapely.STRtree([Point(c["x"], c["y"]) for c in chairs]) if chairs else None
    n_trade = 0
    for s in stalls:
        if rng.random() > 0.6:
            continue
        sp = Point(s["x"], s["y"])
        cand = []
        if ctree is not None:
            for i in ctree.query(sp.buffer(1.6)):
                c = chairs[int(i)]
                a = rng.uniform(0, 2 * math.pi)
                cand.append((c["x"] + 0.5 * math.cos(a), c["y"] + 0.5 * math.sin(a)))
        h = s.get("heading", 0.0)
        for side in (1, -1):
            cand.append((s["x"] - math.sin(h) * 0.95 * side, s["y"] + math.cos(h) * 0.95 * side))
        for x, y in cand:
            if free(x, y, 0.35):
                phi = math.atan2(s["y"] - y, s["x"] - x)
                put(x, y, phi, walk.contains(Point(x, y)))
                n_trade += 1
                break
    # walkers along the pavements, many more where the stalls are
    stree = shapely.STRtree([Point(s["x"], s["y"]) for s in stalls]) if stalls else None
    n_walk = 0
    # the region pack says how busy the pavements are and whether people walk in the road
    # (Lagos: yes, at the edge; New York and Dubai: no)
    pr = layout.get("people_rules") or {}
    dens, edge = pr.get("density", 1.0), pr.get("road_edge", 1.0)
    for rl in layout.get("road_lines", []):
        if rl["class"] in ("motorway", "service"):
            continue
        line = LineString(rl["coords"])
        L, w = line.length, rl["width"]
        d = rng.uniform(0, 6)
        while d < L:
            p = line.interpolate(d)
            busy = stree is not None and len(stree.query(p.buffer(18))) >= 3
            q = line.interpolate(min(L, d + 0.5))
            h = math.atan2(q.y - p.y, q.x - p.x)
            nx, ny = -math.sin(h), math.cos(h)
            for side in (-1, 1):
                if rng.random() > (0.75 if busy else 0.35) * dens:
                    continue
                on_walk = True
                off = w / 2 + rng.uniform(0.6, 2.4)
                if rng.random() < (0.25 if busy else 0.15) * edge:   # people walk the road edge too
                    off, on_walk = w / 2 - rng.uniform(0.3, 0.9), False
                x, y = p.x + nx * off * side, p.y + ny * off * side
                if on_walk and not walk.contains(Point(x, y)):
                    continue
                if free(x, y):
                    put(x, y, h if rng.random() < 0.5 else h + math.pi, on_walk)
                    n_walk += 1
            d += rng.uniform(3.5, 7.0) if busy else rng.uniform(11, 20)
    for i, p in enumerate(out):
        p["id"] = f"person_{i}"
    props["person"] = out
    layout["people_version"] = PEOPLE_VERSION
    layout["people_cast"] = cast
    log(f"  people: {n_trade} traders, {n_walk} walking")
    return len(out)
