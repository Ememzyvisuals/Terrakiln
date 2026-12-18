"""Edit a built place without rebuilding it from the map: change, remove or add buildings' settings,
props and markers in layout.json. The next build keeps these edits (it does not redo the layout
while layout.json has edits, unless asked to start again).

Every change is logged in layout["edits"] so a person or an agent can see what was changed by hand.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .fetch import area_dir

STYLE_KEYS = {"facade", "facade_kind", "floor_height", "ground_height", "ground_floor", "shop_bays", "shutter_color", "awning",
              "awning_color", "window_style", "windows_per_floor", "balconies", "roof", "roof_color",
              "wall_color", "trim_color", "base_color", "water_tanks", "sign_color", "front", "grime", "seed",
              "pilasters", "roof_room", "dishes", "curtains", "flats_share", "carport", "keep_wall"}
BUILDING_KEYS = {"floors", "name", "class"}


def _load(slug: str) -> tuple[Path, dict]:
    p = area_dir(slug) / "layout.json"
    if not p.exists():
        raise FileNotFoundError(f"no layout for {slug}: run build_area first")
    return p, json.loads(p.read_text())


def _save(p: Path, layout: dict, what: str) -> None:
    layout.setdefault("edits", []).append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "what": what})
    p.write_text(json.dumps(layout))


def _building(layout: dict, ref: str | int) -> dict:
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        return layout["buildings"][int(ref) - 1]  # scene.json number
    for b in layout["buildings"]:
        if b["id"] == ref or b["id"].startswith(ref):
            return b
    raise KeyError(f"no building {ref}")


def scene_summary(slug: str) -> dict:
    """Counts of everything in the layout, and which edits were made."""
    _, lay = _load(slug)
    return {"buildings": len(lay["buildings"]),
            "landmarks": [b.get("landmark", {}).get("name") for b in lay["buildings"] if b.get("landmark")],
            "props": {k: len(v) for k, v in lay["props"].items()},
            "markers": {k: len(v) for k, v in lay.get("markers", {}).items()},
            "edits": lay.get("edits", [])[-20:]}


def edit_building(slug: str, building: str | int, changes: dict) -> dict:
    """Change a building: floors, name, class, or any style field (wall_color, roof, window_style,
    ground_floor, balconies, awning...). building is its id (or the start of it) or its scene.json number."""
    p, lay = _load(slug)
    b = _building(lay, building)
    bad = [k for k in changes if k not in STYLE_KEYS | BUILDING_KEYS]
    if bad:
        raise ValueError(f"unknown fields {bad}; allowed: {sorted(STYLE_KEYS | BUILDING_KEYS)}")
    for k, v in changes.items():
        if k in BUILDING_KEYS:
            b[k] = int(v) if k == "floors" else v
        elif v is None:
            b["style"].pop(k, None)    # None takes a setting off (a pinned facade photo, say)
        else:
            b["style"][k] = v
    _save(p, lay, f"building {b['id'][:8]}: {changes}")
    return {"id": b["id"], "floors": b["floors"], "style": b["style"]}


def remove_buildings(slug: str, buildings: list) -> dict:
    """Take buildings out (by id or scene.json number). The ground stays."""
    p, lay = _load(slug)
    ids = {_building(lay, r)["id"] for r in buildings}
    lay["buildings"] = [b for b in lay["buildings"] if b["id"] not in ids]
    _save(p, lay, f"removed {len(ids)} buildings")
    return {"removed": sorted(ids), "buildings_left": len(lay["buildings"])}


def remove_props(slug: str, ids: list[str] | None = None, kind: str | None = None,
                 near: list[float] | None = None) -> dict:
    """Remove props by id, by kind, inside a circle near=[x, y, radius], or a mix (all given must match)."""
    if not (ids or kind or near):
        raise ValueError("give ids, kind or near")
    p, lay = _load(slug)
    n = 0
    for k in list(lay["props"]):
        keep = []
        for pr in lay["props"][k]:
            hit = (not ids or pr.get("id") in ids) and (not kind or k == kind) and \
                  (not near or math.hypot(pr["x"] - near[0], pr["y"] - near[1]) <= near[2])
            if hit:
                n += 1
            else:
                keep.append(pr)
        lay["props"][k] = keep
    _save(p, lay, f"removed {n} props (ids={ids}, kind={kind}, near={near})")
    return {"removed": n}


def add_prop(slug: str, kind: str, file: str, x: float, y: float, heading: float = 0.0,
             scale: float = 1.0, z: float | None = None) -> dict:
    """Add one prop. file is a model in the style pack's props folder, or a full path to any .glb."""
    p, lay = _load(slug)
    if z is None:
        from .geometry import TerrainField
        z = float(TerrainField(lay)(x, y))
    items = lay["props"].setdefault(kind, [])
    n = len(items)
    used = {q.get("id") for q in items}
    while f"{kind}_{n}" in used:
        n += 1
    pr = {"id": f"{kind}_{n}", "file": file, "x": x, "y": y, "z": z, "heading": heading, "scale": scale}
    items.append(pr)
    _save(p, lay, f"added {pr['id']} ({file})")
    return pr


def swap_prop_model(slug: str, kind: str, file: str, ids: list[str] | None = None) -> dict:
    """Use another model for every prop of a kind (or only those ids): e.g. your own car .glb."""
    p, lay = _load(slug)
    n = 0
    for pr in lay["props"].get(kind, []):
        if not ids or pr.get("id") in ids:
            pr["file"] = file
            n += 1
    _save(p, lay, f"{kind}: {n} props now use {file}")
    return {"changed": n}


def edit_markers(slug: str, kind: str, add: list[dict] | None = None, remove: list[str] | None = None) -> dict:
    """Add or remove spawn markers of one kind (pedestrian, crowd, okada_park, keke_park, bus_stop,
    street_light, lanes). Added points need x, y (z and heading optional); lanes need points."""
    p, lay = _load(slug)
    mk = lay.setdefault("markers", {}).setdefault(kind, [])
    if remove:
        rm = set(remove)
        mk[:] = [m for m in mk if m["id"] not in rm]
    for i, m in enumerate(add or []):
        m = dict(m)
        m.setdefault("id", f"{kind}_custom_{len(mk) + i + 1}")
        mk.append(m)
    _save(p, lay, f"markers {kind}: +{len(add or [])} -{len(remove or [])}")
    return {"kind": kind, "count": len(mk)}
