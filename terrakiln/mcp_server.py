"""Terrakiln MCP server: map data plus photos in, a game-ready 3D place out.

Run with `terrakiln serve` (stdio). Tools:
  fetch_area      download and cache map data and terrain for a place
  find_buildings  list real buildings near a point or on a street, to match a photo
  recipe_fields   what a facade recipe can say
  apply_photo     save a facade recipe (and optional photo) for one building
  build_area      build the place in Blender: GLB chunks with LODs, a .blend and previews
  preview         look at the preview renders
  landmark_fields     what a landmark template can say, and the shape kits
  landmark_templates  the landmark templates an area would use
  save_landmark       save a landmark template (with people's photos of the place) for an area
  landmark_photo_sheet  a landmark's photos side by side, labelled with the direction they face
  scene_summary   what is in a built place: buildings, landmarks, props, markers, hand edits
  edit_building   change a building's floors, colours, roof, windows, shops...
  remove_buildings, remove_props, add_prop, swap_prop_model, edit_markers
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server, Image
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image

from . import fetch as _fetch
from .build import build_area as _build_area
from .layout import find_buildings as _find_buildings
from .recipes import RECIPE_FIELDS, save_recipe

INSTRUCTIONS = """Terrakiln builds a real place as a 3D game level.
Typical flow: fetch_area (a place name, a preset like lagos-balogun, or a bbox) -> build_area -> preview.
To make a building look like a street photo: find_buildings near where the photo was taken, look at the
photo, fill a recipe (see recipe_fields) and call apply_photo, then build_area again.
For a famous building (a mosque, cathedral, bank tower, theatre, terminal): look at the photos people give,
pick a shape kit and its numbers (see landmark_fields), and call save_landmark with the photo paths; colours
you leave out are read from the photos. Then build_area and check the landmark views in preview.
To change a built place, use the edit tools (edit_building, remove_props, add_prop, swap_prop_model,
edit_markers) and build_area again: hand edits are kept. scene.json in the build folder lists every
building (by number and id), prop and marker; markers.glb holds the spawn points and traffic lanes for
a game's own characters and cars. build_area(night=True) renders night previews.
After a build, open district.blend in Blender to clean up anything the previews show."""

server = _Server("terrakiln", instructions=INSTRUCTIONS)


def _log(*a):
    print(*a, file=sys.stderr, flush=True)


@server.tool()
def fetch_area(place: str | None = None, bbox: str | None = None, slug: str | None = None,
               force: bool = False) -> dict:
    """Download and cache buildings, roads, land use, water, places and terrain for an area.
    place: a place name (geocoded) or a preset (lagos-balogun, lagos-yaba, lagos-marina).
    bbox: "west,south,east,north" in degrees, at most about 9 km2. Returns counts and the area slug."""
    return _fetch.fetch_area(place=place, bbox=bbox, slug=slug, force=force, log=_log)


@server.tool()
def find_buildings(slug: str, lat: float | None = None, lon: float | None = None, radius: float = 60.0,
                   street: str | None = None, limit: int = 12) -> list[dict]:
    """Real buildings near a point (where a photo was taken) or along a named street, closest first.
    Run build_area once first so the layout exists."""
    return _find_buildings(slug, lat=lat, lon=lon, radius=radius, street=street, limit=limit)


@server.tool()
def recipe_fields() -> dict:
    """The fields a facade recipe can set. All are optional."""
    return RECIPE_FIELDS


@server.tool()
def apply_photo(slug: str, building_id: str, recipe: dict, photo_path: str | None = None) -> dict:
    """Save a facade recipe for one building, written by looking at a street photo.
    With photo_path and recipe.photo_facade.corners the straightened photo is also pasted on the front wall.
    Call build_area afterwards to see it."""
    return save_recipe(_fetch.area_dir(slug), building_id, recipe, photo=photo_path)


@server.tool()
def landmark_fields() -> dict:
    """What a landmark template can say: match, mode, recipe, and for mode "shape" the kit and its numbers."""
    from .landmark_shapes import KITS, SHAPE_FIELDS
    from .surroundings import FIELDS as SURROUNDING_FIELDS
    return {"template": {"name": "what the landmark is called", "city": "city or region",
                         "match": {"names": "list of regular expressions tried on the Overture building name",
                                   "building_ids": "exact Overture ids from find_buildings",
                                   "near": "[lon, lat, metres]: the largest building that close (for unnamed ones)",
                                   "many": "true: every matching building gets the template (campus halls, ministry blocks)",
                                   "min_area": "m2"},
                         "surroundings": SURROUNDING_FIELDS,
                         "mode": "shape (default) | recipe | model",
                         "recipe": "facade recipe fields, see recipe_fields",
                         "notes": "what makes the building recognisable"},
            "kits": sorted(KITS), "shape": SHAPE_FIELDS}


@server.tool()
def landmark_templates(slug: str | None = None) -> list:
    """The landmark templates an area would use (built-in ones plus the area's own)."""
    from .landmarks import list_templates
    return list_templates(_fetch.area_dir(slug) if slug else None)


@server.tool()
def save_landmark(slug: str, template: dict, photo_paths: list[str] | None = None,
                  photo_views: list[str] | None = None) -> dict:
    """Save a landmark template for one area, with any number of photos of the place (more sides,
    better shape). photo_views says which side each photo was taken from (north, south-east...).
    Look at the photos first (landmark_photo_sheet shows them side by side) and set the kit and its
    numbers (dome count and size, minaret height, tower crown, stand height...) and the grounds
    (surroundings: plaza, lawn, trees, parking, fence) from them; colours, lawn and paving left out
    are read from the photos. Call build_area afterwards."""
    from .landmarks import save_landmark as _save
    return _save(_fetch.area_dir(slug), template, photos=photo_paths, photo_views=photo_views)


@server.tool()
def landmark_photo_sheet(slug: str, landmark: str):
    """All the photos saved with a landmark template on one labelled sheet, to read its shape from
    every side at once. landmark is the template's name (or part of it)."""
    import io
    from .landmarks import load_templates, photo_sheet
    for t in load_templates(_fetch.area_dir(slug)):
        if landmark.lower() in t["name"].lower():
            ph = [str(Path(t["_dir"]) / p) for p in t.get("photos", [])]
            sheet = photo_sheet(ph, t.get("photo_views"))
            if sheet is None:
                return {"error": f"{t['name']} has no photos"}
            b = io.BytesIO()
            sheet.save(b, "JPEG", quality=85)
            return Image(data=b.getvalue(), format="jpeg")
    return {"error": f"no landmark template called {landmark}"}


@server.tool()
def build_area(slug: str, stylepack: str | None = None, render: bool = True, export: bool = True,
               samples: int = 24, resolution: str = "1280x720", night: bool = False,
               start_again: bool = False) -> dict:
    """Build the area: layout, geometry, then Blender in its own process. Writes GLB chunks
    (two levels of detail, meshopt compressed when Node.js is present), markers.glb, scene.json,
    district.blend and preview renders. night=True renders night previews (night_*.png) instead.
    Hand edits in layout.json are kept unless start_again=True."""
    return _build_area(slug, pack=stylepack, render=render, export=export, samples=samples, res=resolution,
                       night=night, relayout=True if start_again else None, log=_log)


@server.tool()
def scene_summary(slug: str) -> dict:
    """Counts of buildings, landmarks, props and markers in a place, and the last hand edits."""
    from .edit import scene_summary as f
    return f(slug)


@server.tool()
def edit_building(slug: str, building: str, changes: dict) -> dict:
    """Change one building (its id, the start of it, or its number in scene.json): floors, name, class,
    or style fields like wall_color, trim_color, roof, roof_color, window_style, ground_floor,
    balconies, awning, water_tanks. Then build_area."""
    from .edit import edit_building as f
    return f(slug, building, changes)


@server.tool()
def remove_buildings(slug: str, buildings: list[str]) -> dict:
    """Remove buildings by id or scene.json number. Then build_area."""
    from .edit import remove_buildings as f
    return f(slug, buildings)


@server.tool()
def remove_props(slug: str, ids: list[str] | None = None, kind: str | None = None,
                 near: list[float] | None = None) -> dict:
    """Remove props by id, by kind (car, stall, parasol, tree, billboard...), or inside near=[x, y, radius]."""
    from .edit import remove_props as f
    return f(slug, ids, kind, near)


@server.tool()
def add_prop(slug: str, kind: str, file: str, x: float, y: float, heading: float = 0.0,
             scale: float = 1.0) -> dict:
    """Add a prop: a model from the style pack (e.g. car_lexus_ls.glb) or a full path to any .glb."""
    from .edit import add_prop as f
    return f(slug, kind, file, x, y, heading, scale)


@server.tool()
def swap_prop_model(slug: str, kind: str, file: str, ids: list[str] | None = None) -> dict:
    """Use another model for all props of a kind, or for some ids."""
    from .edit import swap_prop_model as f
    return f(slug, kind, file, ids)


@server.tool()
def edit_markers(slug: str, kind: str, add: list[dict] | None = None, remove: list[str] | None = None) -> dict:
    """Add or remove spawn markers: pedestrian, crowd, okada_park, keke_park, bus_stop, street_light,
    lanes. Points need x and y (z, heading optional); lanes need points [[x, y, z], ...]."""
    from .edit import edit_markers as f
    return f(slug, kind, add, remove)


@server.tool()
def preview(slug: str, names: list[str] | None = None) -> list:
    """Return the preview renders of the last build (overview, market_aerial, street_1..3) as images."""
    folder = _fetch.area_dir(slug) / "build" / "previews"
    files = sorted(folder.glob("*.png"))
    if names:
        files = [f for f in files if f.stem in names]
    return [Image(path=str(f)) for f in files[:6]]


def main():
    server.run()


if __name__ == "__main__":
    main()
