"""Command line: placeforge fetch | build | find | recipe | serve."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="placeforge", description="Build real places as 3D game levels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and cache map data and terrain")
    f.add_argument("place", nargs="?", help="place name or preset, e.g. lagos-balogun")
    f.add_argument("--bbox", help="west,south,east,north")
    f.add_argument("--slug")
    f.add_argument("--force", action="store_true")
    b = sub.add_parser("build", help="build GLB chunks, a .blend and previews")
    b.add_argument("slug")
    b.add_argument("--pack", default="lagos")
    b.add_argument("--out")
    b.add_argument("--no-render", action="store_true")
    b.add_argument("--no-export", action="store_true")
    b.add_argument("--no-blend", action="store_true")
    b.add_argument("--no-compress", action="store_true")
    b.add_argument("--samples", type=int, default=24)
    b.add_argument("--res", default="1280x720")
    b.add_argument("--views", nargs="*", help="only these preview names")
    b.add_argument("--keep-layout", action="store_true", help="reuse layout.json from the last build")
    q = sub.add_parser("find", help="buildings near a point or on a street")
    q.add_argument("slug")
    q.add_argument("--lat", type=float)
    q.add_argument("--lon", type=float)
    q.add_argument("--street")
    q.add_argument("--radius", type=float, default=60)
    r = sub.add_parser("recipe", help="save a facade recipe for a building")
    r.add_argument("slug")
    r.add_argument("building_id")
    r.add_argument("recipe_json", help="recipe as JSON text or a path to a .json file")
    r.add_argument("--photo")
    sub.add_parser("serve", help="run the MCP server on stdio")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        from .mcp_server import main as serve
        return serve()
    if a.cmd == "fetch":
        from .fetch import fetch_area
        print(json.dumps(fetch_area(place=a.place, bbox=a.bbox, slug=a.slug, force=a.force), indent=1))
    elif a.cmd == "build":
        from .build import build_area
        s = build_area(a.slug, pack=a.pack, out=a.out, render=not a.no_render, export=not a.no_export,
                       blend=not a.no_blend, compress=not a.no_compress, samples=a.samples, res=a.res,
                       only_views=a.views, relayout=not a.keep_layout)
        print(json.dumps(s, indent=1))
    elif a.cmd == "find":
        from .layout import find_buildings
        print(json.dumps(find_buildings(a.slug, lat=a.lat, lon=a.lon, radius=a.radius, street=a.street), indent=1))
    elif a.cmd == "recipe":
        from pathlib import Path
        from .fetch import area_dir
        from .recipes import save_recipe
        txt = Path(a.recipe_json).read_text() if a.recipe_json.endswith(".json") else a.recipe_json
        print(json.dumps(save_recipe(area_dir(a.slug), a.building_id, json.loads(txt), photo=a.photo), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
