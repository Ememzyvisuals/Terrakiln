"""Engine starter kits: a ready Godot, Unity or Unreal project with a built place already in it.

`terrakiln kit <slug> godot` runs Blender once more on the last build's chunk buffers and writes
engine-friendly files (plain GLB per chunk and level of detail, each prop model once, a placement
list), then copies the engine's project template from terrakiln/kits/<engine>/ and drops the place
into it. Open the folder in the engine and press Play.

area.json, the one file every kit reads:
    format       "terrakiln-kit/1"
    slug, origin_lonlat, epsg, chunk_size
    axes         "axes.glb": corners 1, 2 and 3 m along glTF X, Y and Z. Each engine reads back where
                 its own importer put them and places every prop the same way, so a kit never
                 guesses an importer's axis rules.
    models       [{file, kind}]: prop models, one GLB each
    chunks       [{id, bounds (x0, y0, x1, y1 in map metres, east and north), centre (glTF metres),
                   lod0, lod1 (GLB files), tris_lod0, tris_lod1,
                   props: [{m (model index), p (position), q (rotation x, y, z, w), s (scale),
                            far (still drawn from far away)}]}]
    traffic      the road network and vehicles, when traffic.json exists (see traffic.py)
All positions are glTF metres: X east, Y up, Z south, origin at the area centre.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .fetch import area_dir

ENGINES = ("godot", "unity", "unreal")
TEMPLATES = Path(__file__).parent / "kits"
# where each project keeps its places (relative to the project folder)
DATA_DIR = {"godot": "terrakiln", "unity": "Assets/StreamingAssets/Terrakiln", "unreal": "TerrakilnData"}


def export_kit_files(slug: str, log=print) -> Path:
    """Write build/kit/ (plain GLBs, props, placements) from the last build's buffers."""
    from .build import blender_command
    folder = area_dir(slug)
    out = folder / "build"
    buffers = out / "buffers"
    if not (buffers / "manifest.json").exists():
        raise FileNotFoundError(f"no build for {slug} yet: run `terrakiln build {slug}` first")
    pack_dir = out / "pack"
    if not pack_dir.exists():
        from .stylepack import load_stylepack
        from .regions import pack_for_bbox
        from .fetch import Area
        pack_dir = load_stylepack(pack_for_bbox(Area.load(folder).bbox)["pack"]).blender_dir(pack_dir)
    cmd = blender_command() + ["--chunks", str(buffers), "--pack", str(pack_dir), "--out", str(out),
                               "--photos", str(out / "photos"), "--kit-only"]
    log("  Blender: engine export (plain GLBs, one file per prop model)")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(out))
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-40:]
        if line.startswith("[build_scene]"):
            log("  " + line.strip()[14:])
    if p.wait() != 0:
        raise RuntimeError("Blender kit export failed:\n" + "\n".join(tail))
    kd = out / "kit"
    meta = json.loads((kd / "area_meshes.json").read_text())
    layout = json.loads((folder / "layout.json").read_text())
    for c in meta["chunks"]:
        x0, y0, x1, y1 = c["bounds"]
        c["centre"] = [round((x0 + x1) / 2, 2), 0.0, round(-(y0 + y1) / 2, 2)]
    area = {"format": "terrakiln-kit/1", "slug": slug, "origin_lonlat": layout["origin_lonlat"],
            "epsg": layout["epsg"], "chunk_size": layout["chunk_size"], "axes": "axes.glb",
            "units": "metres, glTF axes (X east, Y up, Z south)", **meta}
    tj = out / "traffic.json"
    if tj.exists():
        area["traffic"] = "traffic.json"
        shutil.copy(tj, kd / "traffic.json")
    (kd / "area.json").write_text(json.dumps(area))
    (kd / "area_meshes.json").unlink()
    n = sum(len(c["props"]) for c in area["chunks"])
    log(f"  kit files: {len(area['chunks'])} chunks, {len(area['models'])} prop models, {n} props")
    return kd


def make_kit(slug: str, engine: str, out: str | Path | None = None, reuse: bool = False, log=print) -> Path:
    """A ready project for `engine` with the place in it. Returns the project folder."""
    engines = ENGINES if engine == "all" else (engine,)
    for e in engines:
        if e not in ENGINES:
            raise ValueError(f"unknown engine {e!r}: pick one of {', '.join(ENGINES)} or all")
    kd = area_dir(slug) / "build" / "kit"
    if not (reuse and (kd / "area.json").exists()):
        kd = export_kit_files(slug, log)
    last = None
    for e in engines:
        dest = Path(out) / e if out and len(engines) > 1 else Path(out) if out else area_dir(slug) / "build" / "kits" / e
        dest.mkdir(parents=True, exist_ok=True)
        # the template first (keeps anything the user added to an existing project), then the place
        shutil.copytree(TEMPLATES / e, dest, dirs_exist_ok=True)
        data = dest / DATA_DIR[e] / slug
        if data.exists():
            shutil.rmtree(data)
        shutil.copytree(kd, data)
        idx = dest / DATA_DIR[e] / "areas.json"
        areas = json.loads(idx.read_text()) if idx.exists() else {"areas": []}
        areas["areas"] = [slug] + [a for a in areas["areas"] if a != slug]   # the newest place opens first
        idx.write_text(json.dumps(areas, indent=1))
        log(f"  {e} project: {dest}")
        last = dest
    return last
