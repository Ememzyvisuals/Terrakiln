"""Command line: terrakiln fetch | build | find | recipe | serve."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="terrakiln", description="Build real places as 3D game levels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and cache map data and terrain")
    f.add_argument("place", nargs="?", help="place name or preset, e.g. lagos-balogun")
    f.add_argument("--bbox", help="west,south,east,north")
    f.add_argument("--slug")
    f.add_argument("--force", action="store_true")
    b = sub.add_parser("build", help="build GLB chunks, a .blend and previews")
    b.add_argument("slug")
    b.add_argument("--pack", default=None, help="style pack (default: picked from where the area is, see stylepacks/regions.json)")
    b.add_argument("--out")
    b.add_argument("--no-render", action="store_true")
    b.add_argument("--no-export", action="store_true")
    b.add_argument("--no-blend", action="store_true")
    b.add_argument("--no-compress", action="store_true")
    b.add_argument("--samples", type=int, default=24)
    b.add_argument("--res", default="1280x720")
    b.add_argument("--views", nargs="*", help="only these preview names")
    b.add_argument("--keep-layout", action="store_true", help="reuse layout.json from the last build")
    b.add_argument("--night", action="store_true", help="night previews (night_<view>.png): lit windows, street lights")
    b.add_argument("--flythrough", type=float, default=0.0, metavar="SECONDS",
                   help="also render a drone fly-through video onto a landmark (MP4, needs ffmpeg)")
    b.add_argument("--fly-target", help="the view the fly-through ends on (default: the first landmark front view)")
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
    lm = sub.add_parser("landmark", help="list landmark templates or add one with photos")
    lm.add_argument("action", choices=["list", "add"])
    lm.add_argument("slug", nargs="?")
    lm.add_argument("template_json", nargs="?", help="template as JSON text or a path to a .json file")
    lm.add_argument("--photos", nargs="*", default=[])
    k = sub.add_parser("kit", help="a ready Godot, Unity or Unreal project with a built place in it")
    k.add_argument("slug")
    k.add_argument("engine", choices=["godot", "unity", "unreal", "all"])
    k.add_argument("--out", help="project folder (default: <area>/build/kits/<engine>); an existing project is updated")
    k.add_argument("--reuse", action="store_true", help="reuse the last engine export instead of running Blender again")
    sh = sub.add_parser("shot", help="a camera shot over a built place: video, animated camera (GLB) and .blend")
    sh.add_argument("slug")
    sh.add_argument("shot", help="a preset (rise_and_dive, orbit, reveal, flyover) or a shot JSON file")
    sh.add_argument("--target", help="what the shot is about: a view, a building or landmark name, or x,y")
    sh.add_argument("--seconds", type=float, default=14.0, help="length of a preset shot")
    sh.add_argument("--no-render", action="store_true", help="only the camera files, no video")
    sh.add_argument("--blend", action="store_true", help="also save district.blend with the animated camera")
    sh.add_argument("--samples", type=int, default=12)
    sh.add_argument("--res", default="1280x720")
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
                       only_views=a.views, relayout=False if a.keep_layout else None, night=a.night,
                       flythrough=a.flythrough, fly_target=a.fly_target)
        print(json.dumps(s, indent=1))
    elif a.cmd == "kit":
        from .kits import make_kit
        print(make_kit(a.slug, a.engine, out=a.out, reuse=a.reuse))
    elif a.cmd == "shot":
        import json as _json
        from pathlib import Path as _P
        from .build import make_shot_files
        spec = _json.loads(_P(a.shot).read_text()) if a.shot.endswith(".json") else a.shot
        tgt = a.target
        if tgt and "," in tgt:
            tgt = [float(v) for v in tgt.split(",")]
        print(_json.dumps(make_shot_files(a.slug, spec, target=tgt, seconds=a.seconds, render=not a.no_render,
                                          blend=a.blend, samples=a.samples, res=a.res), indent=1))
    elif a.cmd == "find":
        from .layout import find_buildings
        print(json.dumps(find_buildings(a.slug, lat=a.lat, lon=a.lon, radius=a.radius, street=a.street), indent=1))
    elif a.cmd == "recipe":
        from pathlib import Path
        from .fetch import area_dir
        from .recipes import save_recipe
        txt = Path(a.recipe_json).read_text() if a.recipe_json.endswith(".json") else a.recipe_json
        print(json.dumps(save_recipe(area_dir(a.slug), a.building_id, json.loads(txt), photo=a.photo), indent=1))
    elif a.cmd == "landmark":
        from pathlib import Path
        from .fetch import area_dir
        from .landmarks import list_templates, save_landmark
        if a.action == "list":
            print(json.dumps(list_templates(area_dir(a.slug) if a.slug else None), indent=1))
        else:
            if not (a.slug and a.template_json):
                ap.error("landmark add needs an area slug and a template")
            txt = Path(a.template_json).read_text() if a.template_json.endswith(".json") else a.template_json
            print(json.dumps(save_landmark(area_dir(a.slug), json.loads(txt), photos=a.photos), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
