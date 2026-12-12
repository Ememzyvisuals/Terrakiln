"""build_area: layout, geometry, then Blender in its own process for GLB export and previews."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .fetch import area_dir
from .geometry import build_chunks
from .layout import build_layout
from .photos import rectify
from .stylepack import load_stylepack
from .views import pick_views

SCENE_SCRIPT = Path(__file__).parent / "blender" / "build_scene.py"


class BlenderNotFound(RuntimeError):
    pass


def blender_command() -> list[str]:
    """How to run Blender here: $PLACEFORGE_BLENDER, the bpy module in this Python, or blender on PATH."""
    exe = os.environ.get("PLACEFORGE_BLENDER")
    if exe:
        return [exe, "-b", "--factory-startup", "--python", str(SCENE_SCRIPT), "--"]
    if importlib.util.find_spec("bpy") is not None:
        return [sys.executable, str(SCENE_SCRIPT)]
    found = shutil.which("blender")
    if found:
        return [found, "-b", "--factory-startup", "--python", str(SCENE_SCRIPT), "--"]
    raise BlenderNotFound("Blender not found. Install Blender 4.2 or newer and set PLACEFORGE_BLENDER "
                          "to its executable, or `pip install bpy` in this Python.")


def _photo_textures(layout: dict, out: Path, log) -> dict:
    tex = {}
    for b in layout["buildings"]:
        r = b.get("recipe") or {}
        photo = r.get("photo")
        if not photo or not Path(photo).exists():
            continue
        fp = np.asarray(b["footprint"])
        # the photographed wall: the longest front, or the whole width if none is marked
        L = float(np.max(np.hypot(*(np.roll(fp, -1, 0) - fp).T)))
        H = b["style"].get("ground_height", 3.6) + (b["floors"] - 1) * b["style"].get("floor_height", 3.0)
        name = f"photo_{b['id'][:8]}"
        pf = r.get("photo_facade") or {}
        rectify(Path(photo), pf.get("corners"), out / f"{name}.jpg", L, H)
        tex[b["id"]] = name
        log(f"  photo texture {name} for building {b['id'][:8]}")
    return tex


def compress_glbs(folder: Path, log=print) -> bool:
    """Meshopt-compress every GLB with gltf-transform when Node is available. Returns True if done."""
    npx = shutil.which("npx")
    if not npx:
        log("  npx not found: GLBs left uncompressed (install Node.js for meshopt compression)")
        return False
    from concurrent.futures import ThreadPoolExecutor

    def one(f):
        tmp = f.with_suffix(".tmp.glb")
        r = subprocess.run([npx, "-y", "@gltf-transform/cli@4", "meshopt", str(f), str(tmp)],
                           capture_output=True, text=True, cwd=str(folder))
        if r.returncode != 0 or not tmp.exists():
            return (r.stderr or r.stdout)[-300:]
        tmp.replace(f)
        return None

    with ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex:
        errors = [e for e in ex.map(one, sorted(folder.glob("*.glb"))) if e]
    if errors:
        log("  gltf-transform failed on some files, those stay uncompressed: " + errors[0])
        return False
    return True


def build_area(slug: str, pack: str = "lagos", out: str | Path | None = None, render: bool = True,
               export: bool = True, blend: bool = True, compress: bool = True, samples: int = 24,
               res: str = "1280x720", views: list | None = None, only_views: list | None = None,
               relayout: bool = True, log=print) -> dict:
    t0 = time.time()
    folder = area_dir(slug)
    out = Path(out) if out else folder / "build"
    out.mkdir(parents=True, exist_ok=True)
    log(f"[1/4] layout for {slug}")
    lp = folder / "layout.json"
    if relayout or not lp.exists():
        layout = build_layout(slug, pack, log=log)
    else:
        layout = json.loads(lp.read_text())
    photos_dir = out / "photos"
    photo_tex = _photo_textures(layout, photos_dir, log)
    log("[2/4] geometry")
    buffers = out / "buffers"
    if buffers.exists():
        shutil.rmtree(buffers)
    manifest = build_chunks(layout, buffers, photo_tex, log=log)
    (buffers / "manifest.json").write_text(json.dumps(manifest))
    views = views or pick_views(layout)
    (out / "views.json").write_text(json.dumps(views, indent=1))
    log("[3/4] Blender: meshes, materials, props" + (", GLB export" if export else "") + (", previews" if render else ""))
    cmd = blender_command() + ["--chunks", str(buffers), "--pack", str(load_stylepack(pack).folder),
                               "--out", str(out), "--photos", str(photos_dir), "--views", str(out / "views.json"),
                               "--samples", str(samples), "--res", res]
    if blend:
        cmd.append("--blend")
    if not export:
        cmd.append("--no-export")
    if not render:
        cmd.append("--no-render")
    if only_views:
        cmd += ["--only-views", *only_views]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(out))
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-40:]
        if line.startswith("[build_scene]"):
            log("  " + line.strip()[14:])
    if p.wait() != 0:
        raise RuntimeError("Blender step failed:\n" + "\n".join(tail))
    result = json.loads((out / "build_result.json").read_text())
    if export and compress:
        log("[4/4] compressing GLB chunks")
        if compress_glbs(out / "chunks", log):
            for c in result["chunks"]:
                c["bytes"] = (out / c["file"]).stat().st_size
    summary = {
        "slug": slug, "out": str(out), "seconds": round(time.time() - t0, 1),
        "buildings": len(layout["buildings"]),
        "triangles_lod0": sum(c["tris_lod0"] for c in manifest["chunks"]),
        "triangles_lod1": sum(c["tris_lod1"] for c in manifest["chunks"]),
        "chunks": len(manifest["chunks"]),
        "glb_mb": round(sum(c["bytes"] for c in result["chunks"]) / 1e6, 1),
        "blend": str(out / "district.blend") if blend else None,
        "previews": result["previews"],
        "photo_buildings": len(photo_tex),
    }
    (out / "chunks.json").write_text(json.dumps({"frame": layout["frame"], "origin_lonlat": layout["origin_lonlat"],
                                                 "epsg": layout["epsg"], "chunk_size": layout["chunk_size"],
                                                 "chunks": result["chunks"]}, indent=1))
    log(f"done in {summary['seconds']} s")
    return summary
