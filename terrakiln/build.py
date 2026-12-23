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
from .markers import build_markers, counts as marker_counts
from .photos import rectify
from .stylepack import load_stylepack
from .views import pick_views

SCENE_SCRIPT = Path(__file__).parent / "blender" / "build_scene.py"


class BlenderNotFound(RuntimeError):
    pass


def blender_command() -> list[str]:
    """How to run Blender here: $TERRAKILN_BLENDER, the bpy module in this Python, or blender on PATH."""
    exe = os.environ.get("TERRAKILN_BLENDER")
    if exe:
        return [exe, "-b", "--factory-startup", "--python", str(SCENE_SCRIPT), "--"]
    if importlib.util.find_spec("bpy") is not None:
        return [sys.executable, str(SCENE_SCRIPT)]
    found = shutil.which("blender")
    if found:
        return [found, "-b", "--factory-startup", "--python", str(SCENE_SCRIPT), "--"]
    raise BlenderNotFound("Blender not found. Install Blender 4.2 or newer and set TERRAKILN_BLENDER "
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
    for b in layout["buildings"]:
        lm = b.get("landmark") or {}
        if lm.get("sign_mat"):
            sign_images(lm, out)
    from .signage import make_images
    make_images(layout, out)
    return tex


def sign_images(lm: dict, out: Path):
    """Lettering for a structure's sign and the face of its clock, drawn as pictures."""
    from PIL import Image, ImageDraw, ImageFont
    out.mkdir(parents=True, exist_ok=True)
    sh = lm.get("shape") or {}
    text = sh.get("sign_text") or lm.get("name", "").upper()
    bg = sh.get("sign_color", "#1d3f8c")
    fg = sh.get("letter_color", "#f2f2ee")
    span = float(sh.get("span", 14.0))
    W = 2048
    Lb = span + 3.0 + 0.6     # the sign fills the opening between the pylons
    H = max(160, int(W * 2.3 / Lb))
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    serif = sh.get("sign_font") == "serif"
    def font(sz, bold=True):
        for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if serif else
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except OSError:
                continue
        return ImageFont.load_default()
    # a round crest at the left, then the name, sized to fill the panel
    if sh.get("sign_crest", True):
        r = int(H * 0.36)
        cx, cy = int(H * 0.55), H // 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#d9a521", outline=fg, width=max(3, H // 60))
        d.ellipse([cx - r * 0.62, cy - r * 0.62, cx + r * 0.62, cy + r * 0.62], fill=bg)
        x0 = cx + r + int(H * 0.25)
    else:
        x0 = int(H * 0.3)
    sz = int(H * 0.5)
    while sz > 10:
        f = font(sz)
        w = d.textlength(text, font=f)
        if w <= W - x0 - int(H * 0.2):
            break
        sz -= 4
    f = font(sz)
    bb = d.textbbox((0, 0), text, font=f)
    d.text((x0, (H - (bb[3] - bb[1])) // 2 - bb[1]), text, font=f, fill=fg)
    if not sh.get("sign_crest", True):
        # centre the name when no crest sits at its left
        bb = d.textbbox((0, 0), text, font=f)
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        d.text(((W - (bb[2] - bb[0])) // 2 - bb[0], (H - (bb[3] - bb[1])) // 2 - bb[1]), text, font=f, fill=fg)
    img.save(out / f"{lm['sign_mat']}.png")
    if lm.get("crest_mat") and sh.get("crest"):
        from .crest import draw_crest
        draw_crest(sh["crest"], 1024, sh["crest"].get("rim", "#d2a63a")).convert("RGB").save(out / f"{lm['crest_mat']}.png")
    if lm.get("precinct"):
        precinct_images(lm, out, font)
    if lm.get("clock_mat"):
        ci = Image.new("RGB", (512, 224), "#0b0b0c")
        dc = ImageDraw.Draw(ci)
        f = font(150)
        bb = dc.textbbox((0, 0), "07:45", font=f)
        dc.text(((512 - (bb[2] - bb[0])) // 2 - bb[0], (224 - (bb[3] - bb[1])) // 2 - bb[1]), "07:45", font=f, fill="#ff3b22")
        ci.save(out / f"{lm['clock_mat']}.png")


def precinct_images(lm: dict, out: Path, font):
    """The welcome board and the CCTV notice in front of a gate (see precinct.py)."""
    from PIL import Image, ImageDraw
    sh = lm.get("shape") or {}
    pr = sh.get("precinct") or {}
    slug = lm["sign_mat"][5:]
    lines = pr.get("board_text") or [lm.get("name", "").upper()]
    img = Image.new("RGB", (1500, 720), "#f4f4f0")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1499, 719], outline="#1d3f8c", width=22)
    d.rectangle([22, 22, 1477, 150], fill="#1d3f8c")
    f = font(84)
    t = lines[0]
    w = d.textlength(t, font=f)
    while w > 1380:
        f = font(f.size - 4); w = d.textlength(t, font=f)
    d.text(((1500 - w) / 2, 40), t, font=f, fill="#f4f4f0")
    y = 210
    for t in lines[1:]:
        f = font(70 if y < 300 else 56, bold=y < 300)
        w = d.textlength(t, font=f)
        while w > 1380:
            f = font(f.size - 4); w = d.textlength(t, font=f)
        d.text(((1500 - w) / 2, y), t, font=f, fill="#1d3f8c" if y < 300 else "#8a2f26")
        y += 120
    img.save(out / f"board_{slug}.png")
    c = Image.new("RGB", (880, 560), "#f6d23a")
    d = ImageDraw.Draw(c)
    d.rectangle([0, 0, 879, 559], outline="#111111", width=18)
    for i, t in enumerate(("CCTV", "IN OPERATION", "24 HOURS")):
        f = font((170, 92, 70)[i])
        w = d.textlength(t, font=f)
        d.text(((880 - w) / 2, (40, 250, 390)[i]), t, font=f, fill="#111111")
    c.save(out / f"cctv_{slug}.png")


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

    def clean(f):
        # a texture Blender could not write comes out with no image; three.js skips it but
        # gltf-transform stops, so drop it and the material slots that point at it
        g = json.loads(f.read_text())
        bad = {i for i, t in enumerate(g.get("textures", []))
               if "source" not in t and not any("source" in (v or {}) for v in (t.get("extensions") or {}).values())}
        if not bad:
            return

        def strip(o):
            if isinstance(o, dict):
                for k in [k for k, v in o.items() if isinstance(v, dict) and v.get("index") in bad and k.endswith("Texture")]:
                    del o[k]
                for v in o.values():
                    strip(v)
            elif isinstance(o, list):
                for v in o:
                    strip(v)
        strip(g.get("materials", []))
        f.write_text(json.dumps(g))

    def one_sep(f):
        clean(f)
        # a .gltf with shared textures: compress the mesh data, keep pointing at chunks/textures/
        tmpd = folder / ".meshopt" / f.stem
        tmpd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([npx, "-y", "@gltf-transform/cli@4", "meshopt", str(f), str(tmpd / f.name)],
                           capture_output=True, text=True, cwd=str(folder))
        res = None
        if r.returncode != 0 or not (tmpd / f.name).exists():
            res = (r.stderr or r.stdout)[-300:]
        else:
            bins = list(tmpd.glob("*.bin"))
            old = f.with_suffix(".bin")
            if old.exists():
                old.unlink()
            for bfile in bins:
                bfile.replace(folder / bfile.name)
            (tmpd / f.name).replace(f)
        shutil.rmtree(tmpd, ignore_errors=True)
        return res

    with ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex:
        errors = [e for e in ex.map(one, sorted(folder.glob("*.glb"))) if e]
        errors += [e for e in ex.map(one_sep, sorted(folder.glob("*.gltf"))) if e]
    shutil.rmtree(folder / ".meshopt", ignore_errors=True)
    if errors:
        log("  gltf-transform failed on some files, those stay uncompressed: " + errors[0])
        return False
    return True


def flythrough_path(layout: dict, views: list, target: str | None, seconds: float, fps: int = 24):
    """A drone shot for a short video: from high over the district, round and down onto a
    landmark's front (or the named view), ending at its front view."""
    import math
    tv = None
    for v in views:
        if (target and v["name"] == target) or (not target and v["name"].startswith("front_")):
            tv = v
            break
    if tv is None:
        return None
    lx, ly, lz = tv["loc"]
    ax, ay, az = tv["look_at"]
    dx, dy = lx - ax, ly - ay
    D = max(math.hypot(dx, dy), 1.0)
    ux, uy = dx / D, dy / D
    # swing in from the side: start high and wide, 70 degrees off the front axis
    keys = []
    for ang, dist, h, lens in ((1.25, 520.0, 260.0, 24), (0.75, 300.0, 140.0, 24), (0.3, 150.0, 55.0, 26),
                               (0.0, D + 25.0, lz + 14.0, tv.get("lens", 28)), (0.0, D, lz, tv.get("lens", 28))):
        c, s_ = math.cos(ang), math.sin(ang)
        rx, ry = ux * c - uy * s_, ux * s_ + uy * c
        keys.append({"loc": [ax + rx * dist, ay + ry * dist, max(lz, h)], "look_at": [ax, ay, az], "lens": lens})
    return {"fps": fps, "seconds": seconds, "target": tv["name"], "keys": keys}


def make_shot_files(slug: str, spec: dict | str, target=None, seconds: float = 14.0, render: bool = True,
                    blend: bool = False, samples: int = 12, res: str = "1280x720", log=print) -> dict:
    """A camera shot over a built place (see terrakiln/shots.py): build/shots/<name>/ gets
    shot.json (the camera for every frame, in the place's metres), camera.json and camera.glb (the
    same in glTF metres, for engines and three.js), the rendered video when render is on, and with
    blend on, district.blend carries the animated camera."""
    from .shots import make_shot, preset
    from .gltf_camera import camera_poses, write_camera_glb
    from .views import pick_views
    folder = area_dir(slug)
    layout = json.loads((folder / "layout.json").read_text())
    vp = folder / "build" / "views.json"
    views = json.loads(vp.read_text()) if vp.exists() else pick_views(layout)
    if isinstance(spec, str):
        spec = preset(spec, layout, views, target=target, seconds=seconds)
    shot = make_shot(layout, views, spec)
    d = folder / "build" / "shots" / shot["name"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "shot.json").write_text(json.dumps({**shot, "spec": spec}))
    (d / "camera.json").write_text(json.dumps({"name": shot["name"], "fps": shot["fps"],
                                               "units": "metres, glTF axes (X east, Y up, Z south)",
                                               "frames": camera_poses(shot)}))
    write_camera_glb(shot, d / "camera.glb")
    log(f"shot {shot['name']}: {len(shot['frames'])} frames ({shot['seconds']:.1f} s), camera in {d}")
    out = {"shot": str(d / "shot.json"), "camera_glb": str(d / "camera.glb"), "frames": len(shot["frames"])}
    if render or blend:
        r = build_area(slug, relayout=False, export=False, blend=blend, render=render, samples=samples, res=res,
                       only_views=["__no_previews__"], fly_spec={**shot, "samples": samples}, log=log)
        out["video"] = r.get("flythrough_mp4")
        if blend:
            out["blend"] = str(folder / "build" / "district.blend")
    return out


def build_area(slug: str, pack: str | None = None, out: str | Path | None = None, render: bool = True,
               export: bool = True, blend: bool = True, compress: bool = True, samples: int = 24,
               res: str = "1280x720", views: list | None = None, only_views: list | None = None,
               relayout: bool | None = None, night: bool = False, flythrough: float = 0.0,
               fly_target: str | None = None, fly_spec: dict | None = None, light: dict | None = None,
               reuse_geometry: bool = False, log=print) -> dict:
    t0 = time.time()
    folder = area_dir(slug)
    if not pack:  # pick the region's pack from where the area is on earth
        from .fetch import Area
        from .regions import pack_for_bbox
        pick = pack_for_bbox(Area.load(folder).bbox)
        pack = pick["pack"]
        log(f"style pack: {pack} ({pick['why']})")
    out = Path(out) if out else folder / "build"
    out.mkdir(parents=True, exist_ok=True)
    log(f"[1/4] layout for {slug}")
    lp = folder / "layout.json"
    if relayout is None:  # keep a layout that someone has edited by hand
        relayout = not (lp.exists() and json.loads(lp.read_text()).get("edits"))
        if not relayout:
            log("  layout.json has edits: keeping it (pass relayout=True to start again from the map)")
    if relayout or not lp.exists():
        # a facade pinned on a building by hand survives a fresh layout
        pins = {}
        if lp.exists():
            for b in json.loads(lp.read_text()).get("buildings", []):
                if b.get("style", {}).get("facade"):
                    pins[b["id"]] = b["style"]["facade"]
        layout = build_layout(slug, pack, log=log)
        for b in layout["buildings"]:
            if b["id"] in pins:
                b["style"]["facade"] = pins[b["id"]]
    else:
        layout = json.loads(lp.read_text())
    ensure_ids(layout)
    from .landmarks import place_structures, refresh_landmarks, clear_inside_landmarks
    had = any((b.get("landmark") or {}).get("structure") for b in layout["buildings"])
    placed = place_structures(layout, folder, log)
    if refresh_landmarks(layout, folder) | clear_inside_landmarks(layout, log) or placed or had:
        lp.write_text(json.dumps(layout))
    from .models import assign_models
    if assign_models(layout, log):
        lp.write_text(json.dumps(layout))
    from .people import add_people
    from .geometry import TerrainField as _TF
    if add_people(layout, _TF(layout), log):
        lp.write_text(json.dumps(layout))
    if relayout or "markers" not in layout:
        from .geometry import TerrainField
        layout["markers"] = build_markers(layout, TerrainField(layout))
        lp.write_text(json.dumps(layout))
    log(f"  markers: {marker_counts(layout['markers'])}")
    (out / "markers.json").write_text(json.dumps(layout["markers"]))
    from .network import write_traffic
    from .geometry import TerrainField as _TFn
    tpath = write_traffic(layout, _TFn(layout), out)
    if tpath:
        t_ = json.loads(tpath.read_text())
        log(f"  traffic network: {len(t_['lanes'])} lanes, {len(t_['vehicles'])} vehicles, {len(t_['trains'])} trains")
    photos_dir = out / "photos"
    photo_tex = _photo_textures(layout, photos_dir, log)
    log("[2/4] geometry")
    buffers = out / "buffers"
    import hashlib
    stamp = hashlib.sha1((lp.read_bytes() if lp.exists() else b"") + str(pack).encode()).hexdigest()
    st = buffers / "stamp.txt"
    if reuse_geometry and (buffers / "manifest.json").exists() and st.exists() and st.read_text() == stamp:
        # the same layout and pack as the last build (a new camera shot or light): the chunk
        # buffers are already right, so go straight to Blender
        log("  geometry unchanged since the last build: reusing it")
        manifest = json.loads((buffers / "manifest.json").read_text())
        views = views or pick_views(layout)
    else:
        if buffers.exists():
            shutil.rmtree(buffers)
        facades = []
        photo_regions = load_stylepack(pack).cfg.get("photo_regions", ["lagos"])
        if layout.get("photo_facades", True):
            from .facades import prepare as prepare_facades
            facades = prepare_facades(photos_dir, log, regions=photo_regions)
        goods = None
        if layout.get("shop_stock", True):   # real 3D shelves of stock and hung garments, by region
            from .geometry import shop_stock
            goods = shop_stock(photo_regions)
        views = views or pick_views(layout)
        # a landmark's signs go on the face its front view looks at
        by_id = {b["id"]: b for b in layout["buildings"]}
        for v in views:
            if v.get("name", "").startswith("front_") and v.get("building") in by_id:
                dx, dy = v["loc"][0] - v["look_at"][0], v["loc"][1] - v["look_at"][1]
                L = (dx * dx + dy * dy) ** 0.5
                if L > 1:
                    by_id[v["building"]]["_sign_normal"] = [dx / L, dy / L]
        manifest = build_chunks(layout, buffers, photo_tex, log=log, facades=facades, goods=goods)
        if render or flythrough:  # a wide satellite photo for the ground past the build's edge
            from .fetch import Area
            from .imagery import context_image
            try:
                manifest["context"] = context_image(folder / "raw", Area.load(folder).bbox, layout["epsg"],
                                                    layout["origin_lonlat"], log=log)
            except Exception as ex:
                log(f"  horizon photo skipped ({type(ex).__name__})")
            sea_rule = (layout.get("street_rules") or {}).get("sea")
            if sea_rule and layout.get("sea_far"):
                try:
                    from .geometry import far_sea_mesh
                    path = far_sea_mesh(layout, buffers / "context_sea.npz")
                    if path:
                        manifest.setdefault("context", {})["sea_mesh"] = str(path)
                except Exception as ex:
                    log(f"  open sea past the edge skipped ({type(ex).__name__}: {ex})")
            # a skyline needs the city around it standing, not a flat photo that reads as sea
            rules = layout.get("street_rules") or {}
            want = rules.get("context_city")
            if want is None:
                want = any((b.get("height") or 0) >= 60 for b in layout["buildings"])
            if want:
                try:
                    from .context_city import context_buildings, context_city_mesh
                    from .fetch import Area
                    rows = context_buildings(folder, Area.load(folder).bbox, log=log)
                    path = context_city_mesh(layout, rows, buffers / "context_city.npz")
                    if path:
                        manifest.setdefault("context", {})["city_mesh"] = str(path)
                except Exception as ex:
                    log(f"  context city skipped ({type(ex).__name__}: {ex})")
        manifest["night"] = (layout.get("street_rules") or {}).get("night") or {}
        (buffers / "manifest.json").write_text(json.dumps(manifest))
        st.write_text(stamp)
    (out / "views.json").write_text(json.dumps(views, indent=1))
    log("[3/4] Blender: meshes, materials, props" + (", GLB export" if export else "") + (", previews" if render else ""))
    cmd = blender_command() + ["--chunks", str(buffers), "--pack", str(load_stylepack(pack).blender_dir(out / "pack")),
                               "--out", str(out), "--photos", str(photos_dir), "--views", str(out / "views.json"),
                               "--samples", str(samples), "--res", res]
    if blend:
        cmd.append("--blend")
    if not export:
        cmd.append("--no-export")
    else:   # old chunk files from an earlier build would be served beside the new ones
        cd = out / "chunks"
        if cd.exists():
            shutil.rmtree(cd)
    if not render:
        cmd.append("--no-render")
    if only_views:
        cmd += ["--only-views", *only_views]
    if night:
        cmd.append("--night")
    # lighting: the pack's own "light" (a desert pack wants a clear low sun), then this build's
    lpack = load_stylepack(pack)
    open_light = {"sky": "syferfontein_18d_clear_puresky", "haze": 0.12} if layout.get("open_land") else {}
    lt = {**open_light, **(lpack.cfg.get("light") or {}), **(light or {})}
    if lt.get("sky"):   # a sky by name from the packs' skies/ folder (Poly Haven sky photos)
        lt["sky_path"] = str(lpack.find(f"skies/{lt.pop('sky')}.hdr").resolve())
    if lt:
        cmd += ["--light", json.dumps(lt)]
    cmd += ["--markers", str(out / "markers.json")]
    if fly_spec and (render or (blend and fly_spec.get("frames"))):   # a shot: {fps, keys or frames, speeds}
        fp = dict(fly_spec)
        (out / "flythrough.json").write_text(json.dumps(fp, indent=1))
        cmd += ["--flythrough", str(out / "flythrough.json"), "--fly-samples", str(fp.get("samples", 10))]
    elif flythrough and render:
        fp = flythrough_path(layout, views, fly_target, flythrough)
        if fp:
            (out / "flythrough.json").write_text(json.dumps(fp, indent=1))
            cmd += ["--flythrough", str(out / "flythrough.json")]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(out))
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-40:]
        if line.startswith("[build_scene]"):
            log("  " + line.strip()[14:])
    if p.wait() != 0:
        raise RuntimeError("Blender step failed:\n" + "\n".join(tail))
    result = json.loads((out / "build_result.json").read_text())
    if result.get("flythrough") and shutil.which("ffmpeg"):
        fdir = Path(result["flythrough"])
        mp4 = fdir / f"{slug}_{fdir.name}.mp4" if fdir.parent.name == "shots" else out / f"{slug}_flythrough.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fp.get("fps", 24)),
                        "-i", str(Path(result["flythrough"]) / "f_%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", str(mp4)], check=False)
        if mp4.exists():
            log(f"  flythrough video {mp4}")
            result["flythrough_mp4"] = str(mp4)
    if export:   # a three.js page that loads the chunks with their levels of detail
        shutil.copytree(Path(__file__).parent / "viewer", out / "viewer", dirs_exist_ok=True)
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
        "triangles_lod2": sum(c.get("tris_lod2", 0) for c in manifest["chunks"]),
        "triangles_lod3": sum(c.get("tris_lod3", 0) for c in manifest["chunks"]),
        "chunks": len(manifest["chunks"]),
        "glb_mb": round(sum(c["bytes"] for c in result["chunks"]) / 1e6, 1),
        "blend": str(out / "district.blend") if blend else None,
        "previews": result["previews"],
        "photo_buildings": len(photo_tex),
        "flythrough_mp4": result.get("flythrough_mp4"),
    }
    (out / "chunks.json").write_text(json.dumps({"frame": layout["frame"], "origin_lonlat": layout["origin_lonlat"],
                                                 "epsg": layout["epsg"], "chunk_size": layout["chunk_size"],
                                                 "chunks": result["chunks"]}, indent=1))
    write_scene(layout, manifest, result, out)
    summary["scene"] = str(out / "scene.json")
    log(f"done in {summary['seconds']} s")
    return summary


def ensure_ids(layout: dict) -> None:
    """Give every prop a stable id (kind_n) so tools and games can name it."""
    for kind, items in layout.get("props", {}).items():
        used = {p["id"] for p in items if p.get("id")}
        n = 0
        for p in items:
            if not p.get("id"):
                while f"{kind}_{n}" in used:
                    n += 1
                p["id"] = f"{kind}_{n}"
                used.add(p["id"])


def write_scene(layout: dict, manifest: dict, result: dict, out: Path) -> Path:
    """scene.json: a readable list of everything in the build, for people, agents and game code.
    Building numbers match the _BUILDING vertex attribute in the chunk GLBs (index + 1)."""
    from shapely.geometry import Polygon
    blds = []
    for i, b in enumerate(layout["buildings"]):
        poly = Polygon(b["footprint"])
        c = poly.centroid
        H = b["style"].get("ground_height", 3.6) + (b["floors"] - 1) * b["style"].get("floor_height", 3.0)
        lm = b.get("landmark") or {}
        blds.append({"n": i + 1, "id": b["id"], "name": b.get("name") or lm.get("name"), "class": b.get("class"),
                     "floors": b["floors"], "height_m": round(H, 1), "area_m2": round(poly.area),
                     "centre": [round(c.x, 1), round(c.y, 1), round(float(b.get("base_z", 0)), 1)],
                     "shops": b.get("shops", 0), "ground_floor": b["style"].get("ground_floor"),
                     "window_style": b["style"].get("window_style"),
                     "recipe": bool(b.get("recipe")), "landmark": lm.get("template") or lm.get("name"),
                     "source": _provenance(b)})
    props = [{"id": p["id"], "kind": k, "file": p["file"], "pos": [p["x"], p["y"], p.get("z", 0.0)],
              "heading": p.get("heading", 0.0)} for k, items in layout["props"].items() for p in items]
    scene = {
        "about": "Terrakiln scene. Units are metres, z up, x east, y north, origin at origin_lonlat. "
                 "In the GLBs the axes are glTF's (y up, -z north). Building n matches the _BUILDING "
                 "vertex attribute in the chunk meshes. Markers are also empties in markers.glb.",
        "slug": layout["slug"], "origin_lonlat": layout["origin_lonlat"], "epsg": layout["epsg"],
        "frame": layout["frame"], "chunks": result.get("chunks", []),
        "night": {"lit_window_materials": ["glass_lit_warm", "glass_lit_cool", "louvre_lit_warm", "louvre_lit_cool"],
                  "warm": [1.0, 0.48, 0.18], "cool": [0.80, 0.92, 1.0],
                  "glow_materials": ["signs"], "street_lights": "markers.street_light"},
        "buildings": blds, "props": props, "markers": layout.get("markers", {}),
    }
    p = out / "scene.json"
    p.write_text(json.dumps(scene, indent=1))
    write_geojson(layout, blds, out)
    return p


def _provenance(b: dict) -> dict:
    """Where each part of a building came from, in OpenGeoWorld's words: measured (satellite
    heights), mapped (OpenStreetMap / Overture tags), estimated (filled in from the area's style
    pack) or generated (detail made up to look right: windows, shops, props)."""
    hs = b.get("height_source") or "estimated"
    height = "measured" if hs in ("google_2.5d", "ghsl") else "estimated" if hs == "estimated" else "mapped"
    mapped = set(b.get("mapped") or [])
    return {"footprint": "mapped", "height": height,
            "roof": "mapped" if "roof" in mapped else "estimated",
            "colour": "mapped" if "wall_color" in mapped else ("photo" if b.get("recipe") else "estimated"),
            "facade_detail": "generated"}


def write_geojson(layout: dict, blds: list, out: Path) -> Path:
    """buildings.geojson: every building footprint in real longitude and latitude with its height,
    floors, name and sources, so the build opens in QGIS, kepler.gl or a web map next to the 3D."""
    from pyproj import Transformer
    tr = Transformer.from_crs(layout["epsg"], 4326, always_xy=True)
    fwd = Transformer.from_crs(4326, layout["epsg"], always_xy=True)
    x0, y0 = fwd.transform(*layout["origin_lonlat"])
    feats = []
    for b, info in zip(layout["buildings"], blds):
        ring = list(b["footprint"]) + [b["footprint"][0]]
        lon, lat = tr.transform([x0 + q[0] for q in ring], [y0 + q[1] for q in ring])
        props = {k: info[k] for k in ("n", "id", "name", "class", "floors", "height_m", "area_m2", "landmark", "source")}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": [[[round(a, 7), round(c, 7)] for a, c in zip(lon, lat)]]}})
    p = out / "buildings.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return p
