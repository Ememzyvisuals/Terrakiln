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
    photos       optional photo files next to the template (people's own pictures of the place,
                 as many as they have, from different sides); colours the template leaves out
                 are taken from them, and so are the grounds (lawn, paving) when not set.
                 photo_views can say which side each was taken from: {"photo_1.jpg": "north"}
    surroundings the grounds round the building: plaza, lawn, trees, parking, fence (see
                 surroundings.py); a kit has defaults
    model        for mode "model": GLB file next to the template, front facing +X, origin at the
                 bottom centre, real size in metres
    fit          for mode "model": "none" keeps the model's own size, "footprint" scales it so its
                 long side matches the footprint's long side
    turn         for mode "model": degrees to turn the model past the footprint's long side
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


def match(templates: list[dict], buildings: list[dict], log=print, to_xy=None) -> dict[int, dict]:
    """Which building (by index) each ready template lands on. One building per template:
    the largest footprint among the matches, or every match when "many" is true. A template matches by building id, by name, or by
    place: "near": [lon, lat, radius_m] takes the largest building whose middle is that close
    (for landmarks the map has no name on)."""
    out = {}
    for t in templates:
        if not _ready(t):
            continue
        m = t.get("match", {})
        ids = set(m.get("building_ids", []))
        pats = [re.compile(p, re.I) for p in m.get("names", [])]
        near = None
        if m.get("near") and to_xy is not None:
            lon, lat, rad = m["near"]
            near = (np.asarray(to_xy(lon, lat), dtype=float), float(rad))
        best = None
        for i, b in enumerate(buildings):
            hit = b["id"] in ids or (b.get("name") and any(p.search(b["name"]) for p in pats))
            if not hit and near is not None:
                c = np.asarray(b["footprint"], dtype=float).mean(0)
                hit = float(np.hypot(*(c - near[0]))) <= near[1]
            if not hit or b.get("area", 0) < m.get("min_area", 0):
                continue
            if m.get("many"):
                if i not in out:
                    out[i] = t
                continue
            if best is None or b["area"] > buildings[best]["area"]:
                best = i
        if m.get("many"):
            n = sum(1 for x in out.values() if x is t)
            if n:
                log(f"  landmark: {t['name']} on {n} buildings")
            continue
        if best is not None:
            out[best] = t
            log(f"  landmark: {t['name']} on building {buildings[best]['id'][:8]}")
    return out


def apply(templates: list[dict], buildings: list[dict], props: dict, terrain_z, log=print, recipe_fn=None,
          to_xy=None):
    """Mark matched buildings and add their model as a prop of kind 'landmark'."""
    for i, t in match(templates, buildings, log, to_xy).items():
        b = buildings[i]
        b["landmark"] = {"name": t["name"], "mode": t["mode"]}
        if (t.get("match") or {}).get("many"):
            b["landmark"]["group"] = True     # one look shared by many buildings, not a single landmark
        if not b.get("name"):
            b["name"] = t["name"]
        if t["mode"] in ("recipe", "shape") and recipe_fn:
            rec = dict(t.get("recipe") or {})
            shape = dict(t.get("shape") or {})
            photos = [Path(t["_dir"]) / p for p in t.get("photos", []) if (Path(t["_dir"]) / p).exists()]
            if photos:
                fill_from_photos(rec, shape, photos, log)
                sur = t.get("surroundings")
                if sur is not False and (sur or {}).get("from_photos", True):
                    t = dict(t)
                    t["surroundings"] = {**grounds_from_photos(photos, log), **(t.get("surroundings") or {})}
            if rec:
                recipe_fn(b, rec)
            if t["mode"] == "shape":
                b["landmark"]["shape"] = shape
            if "surroundings" in t:
                b["landmark"]["surroundings"] = t["surroundings"]
            continue
        poly = Polygon(b["footprint"])
        mrr = poly.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        edges = [(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) for k in range(4)]
        long_e = max(edges, key=lambda e: math.hypot(*e))
        heading = math.atan2(long_e[1], long_e[0]) + math.radians(float(t.get("turn", 0)))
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


def grounds_from_photos(photos: list, log=print) -> dict:
    """What the ground looks like round the building in people's photos: grass in the lower part of
    the pictures means a lawn, plain grey means a paved forecourt. The agent sets the rest (trees,
    parking, fence) from looking at the photos."""
    from PIL import Image
    green = grey = tot = 0
    for p in photos:
        im = Image.open(p).convert("RGB")
        im.thumbnail((200, 200))
        a = np.asarray(im, dtype=np.float32)
        low = a[int(a.shape[0] * 0.65):].reshape(-1, 3)
        r, g, b = low[:, 0], low[:, 1], low[:, 2]
        green += int(((g > r * 1.08) & (g > b * 1.1) & (g > 50)).sum())
        mx, mn = low.max(1), low.min(1)
        grey += int((((mx - mn) < 22) & (mx > 90) & (mx < 215)).sum())
        tot += len(low)
    if not tot:
        return {}
    out = {"lawn": green / tot > 0.08}
    if grey / tot > 0.25:
        out["plaza"] = 14.0 if grey / tot > 0.45 else 8.0
    log(f"    grounds from photos: lawn {out['lawn']} ({green / tot:.0%} grass), paving {grey / tot:.0%}")
    return out


def photo_sheet(photos: list, views: dict | None = None, size: int = 512):
    """All of a landmark's photos on one sheet, each labelled with the side it shows, so the agent
    can read the shape (domes, towers, roof, columns) from every direction at once."""
    from PIL import Image, ImageDraw
    ims = []
    for p in photos:
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        ims.append((Path(p).name, im))
    if not ims:
        return None
    cols = min(3, len(ims))
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 22)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for k, (name, im) in enumerate(ims):
        x, y = (k % cols) * size, (k // cols) * (size + 22)
        sheet.paste(im, (x + (size - im.width) // 2, y + 22))
        d.text((x + 6, y + 5), f"{name}  from the {(views or {}).get(name, '?')}", fill=(235, 235, 235))
    return sheet


def list_templates(area_folder: Path | None = None) -> list[dict]:
    """Short list of the templates an area would use: name, city, mode, kit, ready or not."""
    out = []
    for t in load_templates(area_folder):
        out.append({"name": t.get("name"), "city": t.get("city"), "mode": t.get("mode"),
                    "kit": (t.get("shape") or {}).get("kit"), "ready": _ready(t),
                    "match": t.get("match"), "notes": t.get("notes", "")})
    return out


def save_landmark(area_folder: Path, template: dict, photos: list | None = None,
                  photo_views: list | None = None) -> dict:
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
    if not (m.get("names") or m.get("building_ids") or m.get("near")):
        raise ValueError("match needs names (regular expressions), building_ids or near [lon, lat, metres]")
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
        if photo_views and i < len(photo_views) and photo_views[i]:
            t.setdefault("photo_views", {})[dst.name] = photo_views[i]
    if names:
        t["photos"] = sorted(set((t.get("photos") or []) + names))
    t.pop("_dir", None)
    path = folder / f"{slug}.json"
    path.write_text(json.dumps(t, indent=2) + "\n")
    return {"saved": str(path), "photos": names, "ready": _ready({**t, "_dir": str(folder)})}


# ---------------------------------------------------------------- structures across roads
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def place_structures(layout: dict, area_folder: Path | None = None, log=print) -> int:
    """Landmarks that are not buildings: a gate across a road has no footprint in the map, so its
    template gives a place instead, match.at = [lon, lat] (and match.road, a pattern for the road's
    name). The structure is snapped onto that road, turned square to it and added to the layout as
    a building of its own. Safe to run on every build: an old copy is replaced, so edits to the
    template show at once. Returns how many were placed."""
    from shapely.geometry import LineString, Point
    from .layout import Projector, WALK_ONLY
    tpls = [t for t in load_templates(area_folder) if (t.get("match") or {}).get("at") and _ready(t)]
    blds = layout["buildings"]
    blds[:] = [b for b in blds if not (b.get("landmark") or {}).get("structure")]
    if not tpls:
        return 0
    proj = Projector(layout["bbox"])
    fx0, fy0, fx1, fy1 = layout["frame"]
    from .geometry import TerrainField
    tz = TerrainField(layout)
    style0 = dict(blds[0]["style"]) if blds else {"ground_height": 3.6, "floor_height": 3.0, "roof": "flat", "seed": 1}
    n = 0
    for t in tpls:
        m = t["match"]
        lon, lat = m["at"][:2]
        p = np.asarray(proj.from_lonlat(lon, lat), dtype=float)
        if not (fx0 - 50 < p[0] < fx1 + 50 and fy0 - 50 < p[1] < fy1 + 50):
            continue
        pat = re.compile(m["road"], re.I) if m.get("road") else None
        best = None
        for r in layout["road_lines"]:
            if r["class"] in WALK_ONLY or (pat and not pat.search(r.get("name") or "")):
                continue
            ln = LineString(r["coords"])
            d = ln.distance(Point(*p))
            if d < float(m.get("snap", 60)) and (best is None or d < best[0]):
                best = (d, ln, r)
        if best is None:
            log(f"  structure: {t['name']}: no road within reach of the given place")
            continue
        _, ln, r = best
        s0 = ln.project(Point(*p))
        q = np.asarray(ln.interpolate(s0).coords[0])
        q2 = np.asarray(ln.interpolate(min(ln.length, s0 + 2.0)).coords[0])
        q1 = np.asarray(ln.interpolate(max(0.0, s0 - 2.0)).coords[0])
        along = (q2 - q1) / (np.hypot(*(q2 - q1)) or 1.0)
        across = np.array([-along[1], along[0]])
        sh = dict(t.get("shape") or {})
        span = float(sh.get("span") or r.get("width") or 10.0)
        sh["span"] = span
        # which way is outside: toward the given "outside" point, else toward the nearer frame edge
        if m.get("outside"):
            o = np.asarray(proj.from_lonlat(*m["outside"][:2]), dtype=float) - q
        else:
            o = np.array([(fx0 + fx1) / 2, (fy0 + fy1) / 2]) - q
            o = -o
        out = along if float(np.dot(along, o)) >= 0 else -along
        sh["out"] = [round(float(out[0]), 4), round(float(out[1]), 4)]
        half_u = (span + 3.0) / 2 + 2.6 + float(sh.get("lean", 1.4)) * 1.1 + 0.6
        half_v = 1.6
        # footprint ring: edge 0 is the outside face, so it is the front
        fp = [q + out * half_v + across * half_u, q + out * half_v - across * half_u,
              q - out * half_v - across * half_u, q - out * half_v + across * half_u]
        if Polygon(fp).exterior.is_ccw is False:
            fp = [fp[1], fp[0], fp[3], fp[2]]
        fp = np.round(np.asarray(fp), 3)
        cz = tz(fp[:, 0], fp[:, 1])
        slug = _slug(t["name"])
        rec = t.get("recipe") or {}
        style = dict(style0)
        style.update({"wall_color": rec.get("wall_color", "#e6e1d6"), "trim_color": rec.get("trim_color", "#8a857b"),
                      "roof": "flat", "ground_height": 3.6, "floor_height": 3.0})
        b = {"id": f"structure-{slug}", "footprint": fp.tolist(), "area": round(Polygon(fp).area, 1),
             "floors": 1, "height": None, "height_source": "estimated", "fronts": [True, False, False, False],
             "shops": 0, "shop_names": [], "name": t["name"], "class": "gate", "style": style, "recipe": None,
             "mapped": [], "base_z": round(float(np.min(cz)), 3),
             "landmark": {"name": t["name"], "mode": "shape", "shape": sh, "structure": True,
                          "surroundings": False, "sign_mat": f"sign_{slug}", "clock_mat": f"clock_{slug}"}}
        if sh.get("crest"):
            b["landmark"]["crest_mat"] = f"crest_{slug}"
        blds.append(b)
        if sh.get("precinct") is not None:
            from .precinct import lay_out
            b["landmark"]["precinct"] = lay_out(layout, b, q, out, across, tz, log=log)
        # clear street things off the spot (trees, lamps, stalls under the pylons)
        zone = Polygon(fp).buffer(5.0)
        for kind, items in (layout.get("props") or {}).items():
            if isinstance(items, list):
                items[:] = [it for it in items if not (isinstance(it, dict) and "x" in it
                                                         and zone.contains(Point(it["x"], it["y"])))]
        n += 1
        log(f"  structure: {t['name']} across {r.get('name') or r['class']} ({span:.0f} m)")
    return n


def clear_inside_landmarks(layout: dict, log=print) -> int:
    """Drop plain buildings that stand inside a single landmark's outline (its courtyard included):
    map data often has the hall of a ring building as a second, unnamed block, which would show
    through the landmark's own shape."""
    blds = layout["buildings"]
    zones = []
    for b in blds:
        lm = b.get("landmark") or {}
        if lm.get("mode") != "shape" or lm.get("structure") or lm.get("group"):
            continue
        zones.append(Polygon(b["footprint"]).buffer(-1.0))
    if not zones:
        return 0
    keep, n = [], 0
    for b in blds:
        if not b.get("landmark"):
            c = Polygon(b["footprint"]).centroid
            if any(z.contains(c) for z in zones):
                n += 1
                continue
        keep.append(b)
    if n:
        blds[:] = keep
        log(f"  landmarks: cleared {n} building(s) inside a landmark outline")
    return n


def refresh_landmarks(layout: dict, area_folder: Path | None = None) -> int:
    """Carry template edits onto a layout that is being kept: a landmark's shape block and the
    colours and storeys of its recipe are read again from its template, so changing a template
    shows at the next build without laying the whole area out again."""
    by_name = {t.get("name"): t for t in load_templates(area_folder)}
    n = 0
    for b in layout["buildings"]:
        lm = b.get("landmark") or {}
        t = by_name.get(lm.get("name"))
        if not t or lm.get("structure") or t.get("mode") != lm.get("mode") or t.get("photos"):
            continue
        rec = t.get("recipe") or {}
        for k, v in rec.items():
            if k not in ("building_id", "saved_at", "notes", "photo", "floors"):
                b["style"][k] = v
        if rec.get("ground_floor") and rec.get("ground_floor") != "shops":
            b["style"]["ground_height"] = b["style"].get("floor_height", 3.0)
        if rec.get("floors"):
            b["floors"] = int(rec["floors"])
            b["height"] = None
        if t["mode"] == "shape":
            lm["shape"] = dict(t.get("shape") or {})
        n += 1
    return n
