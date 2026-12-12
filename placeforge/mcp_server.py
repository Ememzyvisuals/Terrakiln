"""PlaceForge MCP server: map data plus photos in, a game-ready 3D place out.

Run with `placeforge serve` (stdio). Tools:
  fetch_area      download and cache map data and terrain for a place
  find_buildings  list real buildings near a point or on a street, to match a photo
  recipe_fields   what a facade recipe can say
  apply_photo     save a facade recipe (and optional photo) for one building
  build_area      build the place in Blender: GLB chunks with LODs, a .blend and previews
  preview         look at the preview renders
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

INSTRUCTIONS = """PlaceForge builds a real place as a 3D game level.
Typical flow: fetch_area (a place name, a preset like lagos-balogun, or a bbox) -> build_area -> preview.
To make a building look like a street photo: find_buildings near where the photo was taken, look at the
photo, fill a recipe (see recipe_fields) and call apply_photo, then build_area again.
After a build, open district.blend in Blender to clean up anything the previews show."""

server = _Server("placeforge", instructions=INSTRUCTIONS)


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
def build_area(slug: str, stylepack: str = "lagos", render: bool = True, export: bool = True,
               samples: int = 24, resolution: str = "1280x720") -> dict:
    """Build the area: layout, geometry, then Blender in its own process. Writes GLB chunks
    (two levels of detail, meshopt compressed when Node.js is present), district.blend and preview renders."""
    return _build_area(slug, pack=stylepack, render=render, export=export, samples=samples, res=resolution,
                       log=_log)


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
