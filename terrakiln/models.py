"""Real modelled buildings in place of coded boxes.

A library of finished building models (GLB, metres, z up, centred, base at z=0, front facing -y)
lives in ~/.terrakiln/buildings/ with a library.json:
    {name: {"file", "w", "d", "h", "kinds": [...]}}
Each map building whose footprint is close to a rectangle gets the model of its sort whose shape
fits best, turned so its front faces the street and stretched only a little to fill the footprint.
The model goes in as a prop of kind "building_model"; the building keeps its record (with
"model" set) so the coded walls are skipped for it. Landmarks, photo recipes and buildings with a
facade pinned by hand keep what they have.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

MODELS_VERSION = 5


def library_dir() -> Path:
    return Path.home() / ".terrakiln" / "buildings"


def load_library() -> dict:
    f = library_dir() / "library.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _fp(b) -> Polygon:
    f = b["footprint"]
    return Polygon(f["exterior"], f.get("holes") or []) if isinstance(f, dict) else Polygon(f)


def _front_dir(b, poly: Polygon):
    """Unit vector pointing out of the building's longest street-facing edge (or None)."""
    pts = list(poly.exterior.coords)[:-1]
    fronts = b.get("fronts") or []
    best, bl = None, 0.0
    cx, cy = poly.centroid.x, poly.centroid.y
    for i in range(len(pts)):
        if i < len(fronts) and not fronts[i]:
            continue
        if not fronts:
            continue
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        L = math.hypot(x1 - x0, y1 - y0)
        if L > bl:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            nx, ny = (y1 - y0) / L, -(x1 - x0) / L
            if (mx - cx) * nx + (my - cy) * ny < 0:
                nx, ny = -nx, -ny
            best, bl = (nx, ny), L
    return best


def assign_models(layout: dict, log=print, force: bool = False) -> int:
    from .geometry import facade_kind_for
    lib = load_library()
    props = layout.setdefault("props", {})
    if not lib:
        return 0
    # a region pack can limit the model library ("building_models": names, [] for none); Lagos uses all
    from .stylepack import load_stylepack
    pack = layout.get("stylepack") or "lagos"
    try:
        allowed = load_stylepack(pack).cfg.get("building_models")
    except FileNotFoundError:
        allowed = None
    if allowed is not None:
        lib = {k: v for k, v in lib.items() if k in allowed}
    if not force and layout.get("models_version") == MODELS_VERSION and "building_model" in props \
            and layout.get("models_pack", "lagos") == pack:
        return 0
    layout["models_pack"] = pack
    if not lib:  # this region has no stock models: every building is built from the pack's rules
        for b in layout["buildings"]:
            b.pop("model", None)
        props["building_model"] = []
        layout["models_version"] = MODELS_VERSION
        return 1
    for b in layout["buildings"]:
        b.pop("model", None)
    rng = np.random.default_rng(5)
    out, skipped = [], {"landmark": 0, "pinned": 0, "shape": 0, "no_model": 0}
    names = list(lib)
    for b in layout["buildings"]:
        s = b.get("style", {})
        if b.get("landmark"):
            skipped["landmark"] += 1
            continue
        if s.get("facade") or s.get("keep_coded") or b.get("recipe"):
            skipped["pinned"] += 1
            continue
        try:
            poly = _fp(b)
        except Exception:
            skipped["shape"] += 1
            continue
        if not poly.is_valid or poly.area < 16:
            skipped["shape"] += 1
            continue
        rect = poly.minimum_rotated_rectangle
        if poly.area / max(rect.area, 1e-6) < 0.72:
            skipped["shape"] += 1
            continue
        rc = list(rect.exterior.coords)[:4]
        e0 = (rc[1][0] - rc[0][0], rc[1][1] - rc[0][1])
        e1 = (rc[2][0] - rc[1][0], rc[2][1] - rc[1][1])
        l0, l1 = math.hypot(*e0), math.hypot(*e1)
        if l0 >= l1:
            L, S, ang = l0, l1, math.atan2(e0[1], e0[0])
        else:
            L, S, ang = l1, l0, math.atan2(e1[1], e1[0])
        floors = max(1, int(b.get("floors", 1)))
        H = s.get("ground_height", 3.6) + (floors - 1) * s.get("floor_height", 3.0)
        kind = facade_kind_for(b) or ("shops" if s.get("ground_floor") == "shops" else "bungalow")
        cands = [n for n in names if kind in lib[n]["kinds"]]
        if not cands:
            skipped["no_model"] += 1
            continue
        best = None
        for n in cands:
            m = lib[n]
            ml, ms = max(m["w"], m["d"]), min(m["w"], m["d"])
            sl, ss = L / ml, S / ms
            if max(sl, ss) / min(sl, ss) > 1.7:
                continue
            k = math.sqrt(sl * ss)
            sz = min(max(H / m["h"], 0.75 * k), 1.35 * k)
            score = abs(math.log(sl / ss)) + 0.6 * abs(math.log(m["h"] * sz / H)) + 0.4 * abs(math.log(k)) \
                + rng.uniform(0, 0.25)
            if best is None or score < best[0]:
                best = (score, n, sl, ss, sz)
        if best is None:
            skipped["no_model"] += 1
            continue
        _, n, sl, ss, sz = best
        m = lib[n]
        if m["w"] >= m["d"]:     # model's x along the long side
            heading, sx, sy = ang, sl, ss
        else:                    # model's y along the long side
            heading, sx, sy = ang - math.pi / 2, ss, sl
        fd = _front_dir(b, poly)
        if fd is not None:       # model front is -y: turn it to the street
            fx, fy = math.sin(heading), -math.cos(heading)
            if fx * fd[0] + fy * fd[1] < 0:
                heading += math.pi
        c = rect.centroid
        wc = s.get("wall_color") or "#d8cfbf"
        rgb = [int(wc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        out.append({"paint": [round(v, 3) for v in rgb] + [m.get("paint", 0.0)],"file": str(library_dir() / m["file"]), "x": round(c.x, 2), "y": round(c.y, 2),
                    "z": round(float(b.get("base_z", 0.0)), 2), "heading": round(heading, 4),
                    "scale": [round(sx, 3), round(sy, 3), round(sz, 3)], "building": b["id"], "model": n})
        b["model"] = n
    for i, p in enumerate(out):
        p["id"] = f"building_model_{i}"
    props["building_model"] = out
    layout["models_version"] = MODELS_VERSION
    log(f"  real building models: {len(out)} placed; kept as before: {skipped}")
    return len(out)
