"""Facade recipes: a short, readable description of one real building.

An agent looks at a street photo and fills a recipe. The builder turns the
recipe into geometry on that building's real footprint. Every field is
optional; anything left out comes from the style pack.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

RECIPE_FIELDS = {
    "floors": "int, storeys above ground, 1 to 40",
    "floor_height": "float metres, usually 2.8 to 3.4",
    "ground_floor": "shops | residential | garage | plain",
    "shop_bays": "int, how many shop openings across the front",
    "shutter_color": "hex colour of the roll-up shutters, e.g. #6b7b8c",
    "awning": "none | zinc | fabric",
    "awning_color": "hex colour for a fabric awning",
    "window_style": "louvre_bars | glass_bars | glass | none",
    "windows_per_floor": "int, windows across the front on each upper floor",
    "balconies": "none | every_floor | top_floor",
    "roof": "flat_parapet | hipped_zinc | gable_zinc | shed_zinc",
    "roof_color": "rusty | galvanised | hex colour",
    "wall_color": "hex colour of the main wall paint",
    "trim_color": "hex colour of window frames, cornices and floor bands",
    "base_color": "hex colour of the bottom band (about 1 m) of the wall",
    "water_tanks": "int, black plastic tanks on the roof, 0 to 6",
    "pilasters": "true | false, raised strips up the walls at the corners and every few metres",
    "roof_room": "true | false, a stair room on a flat roof",
    "dishes": "int, satellite dishes on a flat roof, 0 to 3",
    "sign_color": "hex colour of the shop sign board above the ground floor, or none",
    "front": "auto, or the bearing in degrees the photographed side faces (0 = north, 90 = east)",
    "photo": "path of the source photo (kept for reference)",
    "photo_facade": "optional {corners: [[x,y] x4 in pixels, top-left, top-right, bottom-right, bottom-left], floors_visible: int} to paste the rectified photo on the front wall",
    "notes": "free text, what the agent saw",
}

ENUMS = {
    "ground_floor": {"shops", "residential", "garage", "plain"},
    "awning": {"none", "zinc", "fabric"},
    "window_style": {"louvre_bars", "glass_bars", "glass", "none"},
    "balconies": {"none", "every_floor", "top_floor"},
    "roof": {"flat_parapet", "hipped_zinc", "gable_zinc", "shed_zinc"},
}
HEX = re.compile(r"^#?[0-9a-fA-F]{6}$")


class RecipeError(ValueError):
    pass


def _hex(v, field):
    if v is None or v == "none":
        return None
    if not isinstance(v, str) or not HEX.match(v):
        raise RecipeError(f"{field} must be a hex colour like #c9b18a")
    return "#" + v.lstrip("#").lower()


def validate(recipe: dict) -> dict:
    """Clean and clamp a recipe. Raises RecipeError with a clear message."""
    out = {}
    unknown = set(recipe) - set(RECIPE_FIELDS) - {"building_id", "lat", "lon"}
    if unknown:
        raise RecipeError(f"unknown fields: {sorted(unknown)}. Known: {sorted(RECIPE_FIELDS)}")
    for k, v in recipe.items():
        if v is None or k in ("building_id", "lat", "lon"):
            continue
        if k in ENUMS:
            if v not in ENUMS[k]:
                raise RecipeError(f"{k} must be one of {sorted(ENUMS[k])}")
            out[k] = v
        elif k == "floors":
            out[k] = max(1, min(40, int(v)))
        elif k == "floor_height":
            out[k] = max(2.4, min(5.0, float(v)))
        elif k in ("shop_bays", "windows_per_floor"):
            out[k] = max(0, min(30, int(v)))
        elif k == "water_tanks":
            out[k] = max(0, min(6, int(v)))
        elif k == "dishes":
            out[k] = max(0, min(3, int(v)))
        elif k in ("pilasters", "roof_room"):
            out[k] = bool(v)
        elif k in ("shutter_color", "awning_color", "wall_color", "trim_color", "base_color", "sign_color"):
            out[k] = _hex(v, k)
        elif k == "roof_color":
            out[k] = v if v in ("rusty", "galvanised") else _hex(v, k)
        elif k == "front":
            out[k] = v if v == "auto" else float(v) % 360
        elif k == "photo_facade":
            c = v.get("corners")
            if not (isinstance(c, list) and len(c) == 4 and all(len(p) == 2 for p in c)):
                raise RecipeError("photo_facade.corners needs 4 [x, y] pixel points")
            out[k] = {"corners": [[float(a), float(b)] for a, b in c],
                      "floors_visible": int(v.get("floors_visible", 0)) or None}
        else:
            out[k] = v
    return out


def recipes_dir(area_folder: Path) -> Path:
    d = area_folder / "recipes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_recipes(area_folder: Path) -> dict:
    d = area_folder / "recipes"
    if not d.exists():
        return {}
    out = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text())
        out[r["building_id"]] = r
    return out


def save_recipe(area_folder: Path, building_id: str, recipe: dict, photo: str | None = None) -> dict:
    clean = validate(recipe)
    clean["building_id"] = building_id
    clean["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    d = recipes_dir(area_folder)
    if photo:
        src = Path(photo).expanduser()
        if src.exists():
            dst = d / f"{building_id}{src.suffix.lower()}"
            shutil.copyfile(src, dst)
            clean["photo"] = str(dst)
    (d / f"{building_id}.json").write_text(json.dumps(clean, indent=2))
    return clean
