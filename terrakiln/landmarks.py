"""Landmark templates: special buildings that the procedural rules can't describe.

Some places are known by one building's shape: the National Theatre in Iganmu, the Senate
building at the University of Lagos, a bank tower on the Marina, an airport terminal. A
landmark template says how to find that building in the map data and what to put there
instead of the generated block.

A template is one JSON file. Templates ship in `terrakiln/landmarks/<city>/` and can also sit in
an area's own `landmarks/` folder (those win). Fields:

    name         what the landmark is called
    city         city or region, for people browsing templates
    match        how to find it:
                   names        list of regular expressions tried on the building name in Overture
                   building_ids exact Overture building ids (the surest match)
                   min_area     optional, ignore matches with a smaller footprint (m2)
    mode         "model"  put a refined 3D model on the footprint (the generated building is skipped)
                 "recipe" keep the generated building but force a facade recipe (floors, colours...)
                 "shape"  force the recipe and add a shape kit (domes and minarets, tower and spire,
                          crown and mast, folded cap, canopy, colonnade) sized from the real footprint;
                          see landmark_shapes.py for the fields
    shape        for mode "shape": the kit and its numbers
    photos       optional photo files next to the template (people's own pictures of the place);
                 colours the template leaves out are taken from them
    model        for mode "model": GLB file next to the template, front facing +X, origin at the
                 bottom centre, real size in metres
    fit          for mode "model": "none" keeps the model's own size, "footprint" scales it so its
                 long side matches the footprint's long side
    recipe       for mode "recipe": the same fields as a facade recipe
    status       "ready" or "needs model" (skipped until the model file exists)
    notes        what makes the building recognisable, for whoever builds the model

Every new landmark is added the same way: write the template, make or download the model,
refine it in Blender (one mesh, real size, +X forward, origin at the bottom centre) and drop
the GLB next to the template.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

BUILTIN = Path(__file__).parent / "landmarks"


def load_templates(area_folder: Path | None = None) -> list[dict]:
    found: dict[str, dict] = {}
    roots = [BUILTIN] + ([Path(area_folder) / "landmarks"] if area_folder else [])
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.json")):
            try:
                t = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            t["_dir"] = str(f.parent)
            found[t.get("name", f.stem)] = t
    return list(found.values())


def _ready(t: dict) -> bool:
    if t.get("mode") == "recipe":
        return bool(t.get("recipe"))
    if t.get("mode") == "shape":
        return bool((t.get("shape") or {}).get("kit"))
    if t.get("mode") == "model":
        return bool(t.get("model")) and (Path(t["_dir"]) / t["model"]).exists()
    return False


def match(templates: list[dict], buildings: list[dict], log=print) -> dict[int, dict]:
    """Which building (by index) each ready template lands on. One building per template:
    the largest footprint among the matches."""
    out = {}
    for t in templates:
        if not _ready(t):
            continue
        m = t.get("match", {})
        ids = set(m.get("building_ids", []))
        pats = [re.compile(p, re.I) for p in m.get("names", [])]
        best = None
        for i, b in enumerate(buildings):
            hit = b["id"] in ids or (b.get("name") and any(p.search(b["name"]) for p in pats))
            if not hit or b.get("area", 0) < m.get("min_area", 0):
                continue
            if best is None or b["area"] > buildings[best]["area"]:
                best = i
        if best is not None:
            out[best] = t
            log(f"  landmark: {t['name']} on building {buildings[best]['id'][:8]}")
    return out


def apply(templates: list[dict], buildings: list[dict], props: dict, terrain_z, log=print, recipe_fn=None):
    """Mark matched buildings and add their model as a prop of kind 'landmark'."""
    for i, t in match(templates, buildings, log).items():
        b = buildings[i]
        b["landmark"] = {"name": t["name"], "mode": t["mode"]}
        if t["mode"] in ("recipe", "shape") and recipe_fn:
            rec = dict(t.get("recipe") or {})
            shape = dict(t.get("shape") or {})
            photos = [Path(t["_dir"]) / p for p in t.get("photos", []) if (Path(t["_dir"]) / p).exists()]
            if photos:
                fill_from_photos(rec, shape, photos, log)
            if rec:
                recipe_fn(b, rec)
            if t["mode"] == "shape":
                b["landmark"]["shape"] = shape
            continue
        poly = Polygon(b["footprint"])
        mrr = poly.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        edges = [(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) for k in range(4)]
        long_e = max(edges, key=lambda e: math.hypot(*e))
        heading = math.atan2(long_e[1], long_e[0])
        scale = 1.0
        if t.get("fit") == "footprint" and t.get("model_long_side"):
            scale = math.hypot(*long_e) / float(t["model_long_side"])
        c = poly.centroid
        z = float(terrain_z(np.array([c.x]), np.array([c.y]))[0])
        props.setdefault("landmark", []).append({
            "file": str(Path(t["_dir"]) / t["model"]), "x": round(c.x, 2), "y": round(c.y, 2), "z": round(z, 2),
            "heading": round(heading, 3), "scale": round(scale, 4)})


def fill_from_photos(recipe: dict, shape: dict, photos: list, log=print):
    """People's photos of a place set the colours a template leaves open: the most common colour
    becomes the wall, the most saturated one the accent (domes, spires, caps)."""
    from .landmark_shapes import palette_from_photos
    pal = palette_from_photos(photos)
    if not pal:
        return
    def sat(h):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        mx, mn = max(r, g, b), min(r, g, b)
        return (mx - mn) / (mx + 1e-6) * min(1.0, mx * 1.6)
    recipe.setdefault("wall_color", pal[0])
    if shape.get("kit"):
        shape.setdefault("accent", max(pal[1:] or pal, key=sat))
    log(f"    colours from {len(photos)} photo(s): {', '.join(pal[:3])}")


def list_templates(area_folder: Path | None = None) -> list[dict]:
    """Short list of the templates an area would use: name, city, mode, kit, ready or not."""
    out = []
    for t in load_templates(area_folder):
        out.append({"name": t.get("name"), "city": t.get("city"), "mode": t.get("mode"),
                    "kit": (t.get("shape") or {}).get("kit"), "ready": _ready(t),
                    "match": t.get("match"), "notes": t.get("notes", "")})
    return out


def save_landmark(area_folder: Path, template: dict, photos: list | None = None) -> dict:
    """Write a landmark template into an area's own landmarks/ folder (it wins over a built-in
    one with the same name). Photos are copied next to it; colours the template leaves out are
    then read from them at build time."""
    import shutil
    from .landmark_shapes import KITS, SHAPE_FIELDS
    from .recipes import validate
    t = dict(template)
    if not t.get("name"):
        raise ValueError("a landmark needs a name")
    m = t.get("match") or {}
    if not (m.get("names") or m.get("building_ids")):
        raise ValueError("match needs names (regular expressions) or building_ids")
    mode = t.setdefault("mode", "shape")
    if mode not in ("shape", "recipe", "model"):
        raise ValueError("mode is shape, recipe or model")
    if t.get("recipe"):
        validate(dict(t["recipe"]))
    if mode == "shape":
        sh = t.get("shape") or {}
        if sh.get("kit") not in KITS:
            raise ValueError(f"shape.kit is one of {sorted(KITS)}")
        unknown = set(sh) - set(SHAPE_FIELDS)
        if unknown:
            raise ValueError(f"unknown shape fields {sorted(unknown)}; known {sorted(SHAPE_FIELDS)}")
    for rx in m.get("names", []):
        re.compile(rx)
    slug = re.sub(r"[^a-z0-9]+", "_", t["name"].lower()).strip("_")[:60]
    folder = Path(area_folder) / "landmarks" / slug
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i, p in enumerate(photos or []):
        p = Path(p)
        dst = folder / f"photo_{i + 1}{p.suffix.lower() or '.jpg'}"
        shutil.copyfile(p, dst)
        names.append(dst.name)
    if names:
        t["photos"] = sorted(set((t.get("photos") or []) + names))
    t.pop("_dir", None)
    path = folder / f"{slug}.json"
    path.write_text(json.dumps(t, indent=2) + "\n")
    return {"saved": str(path), "photos": names, "ready": _ready({**t, "_dir": str(folder)})}
