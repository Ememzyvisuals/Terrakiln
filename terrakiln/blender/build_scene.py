"""Turn Terrakiln geometry buffers into a Blender scene, GLB chunks and preview renders.

This file runs inside Blender's Python (the pip `bpy` module, or `blender -b -P`).
Terrakiln starts it as a separate process, so the rest of Terrakiln never
imports Blender. It only reads the chunk folder that `terrakiln.geometry`
wrote (manifest.json plus .npz buffers) and the style pack folder.

    python -m terrakiln.blender.build_scene --chunks DIR --pack DIR --out DIR \
        [--views views.json] [--blend] [--samples 24] [--res 1280x720]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import bpy
from mathutils import Vector

# material name -> (texture set in the pack or None, roughness, metallic, flat colour if no texture)
MATERIALS = {
    "plaster": ("plaster", 0.85, 0.0, None),
    "concrete": ("concrete", 0.9, 0.0, None),
    "ground": ("ground", 0.95, 0.0, None),
    "asphalt": ("asphalt", 0.9, 0.0, None),
    "shutter": ("shutter", 0.55, 0.6, None),
    "louvre": ("shutter", 0.35, 0.3, None),
    "zinc_galv": ("zinc_galv", 0.5, 0.7, None),
    "zinc_rust": ("zinc_rust", 0.75, 0.3, None),
    "iron": (None, 0.6, 0.5, (0.04, 0.04, 0.045)),
    "glass": (None, 0.08, 0.0, None),
    "interior": (None, 0.95, 0.0, None),
    "paint": (None, 0.7, 0.0, None),
    "frame": (None, 0.35, 0.65, None),
    "water": (None, 0.04, 0.0, (0.030, 0.042, 0.030)),
    "bars": (None, 0.6, 0.5, (0.035, 0.035, 0.04)),
    "blockwall": ("blockwall", 0.92, 0.0, None),
    "grass": ("grass", 0.95, 0.0, None),
    "signs": ("signs", 0.6, 0.0, None),
    "ads": ("ads", 0.75, 0.0, None),
    "grime_streak": ("grime_streak", 0.95, 0.0, None),
    "grime_splash": ("grime_splash", 0.95, 0.0, None),
}
# artwork with lettering keeps more pixels in the game export so it stays readable
TEX_KEEP = {"signs_color.jpg": 2048, "ads_color.jpg": 2048, "water_ripples": 1024}
PHOTOS = Path(".")  # set from --photos
# props dropped from the far-away LOD
LOD1_SKIP = {"clutter", "water_tank", "parasol", "stall",
             "shutter_door", "iron_gate", "ac_unit", "generator", "chair",
             "goods", "litter", "bush", "plant_pot", "okada"}


def log(*a):
    print("[build_scene]", *a, flush=True)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"


# ---------------------------------------------------------------- materials
def _tex(nt, path: Path, non_color=False):
    t = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.get(path.name) or bpy.data.images.load(str(path))
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    t.image = img
    return t


def make_bars_image():
    """Alpha mask for burglar-proof bars: 6 uprights per tile and two rails, plus top and bottom frame."""
    w, h = 384, 128
    a = np.zeros((h, w), np.float32)
    bar = 5
    for k in range(7):
        x = int(round(k * w / 6))
        a[:, max(0, x - bar // 2):min(w, x + bar // 2 + 1)] = 1
    for v in (0.0, 0.33, 0.66, 1.0):
        y = int(round(v * (h - 1)))
        a[max(0, y - 2):min(h, y + 3), :] = 1
    rgba = np.zeros((h, w, 4), np.float32)
    rgba[..., :3] = 1.0
    rgba[..., 3] = a
    img = bpy.data.images.new("bars_mask", w, h, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_water_normal(size=1024, seed=5):
    """Tileable ripple normal map: wind ripples of many sizes summed from integer wave counts,
    so the tile repeats without seams. One UV unit of water is 20 m."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, size, endpoint=False)
    U, V = np.meshgrid(u, u)
    dx = np.zeros((size, size)); dy = np.zeros((size, size))
    for _ in range(46):
        k = rng.uniform(10, 90)
        a = rng.normal(0.35, 0.5)  # wind mostly one way, with cross chop
        kx, ky = int(round(k * math.cos(a))), int(round(k * math.sin(a)))
        if kx == 0 and ky == 0:
            continue
        amp = 1.0 / (kx * kx + ky * ky) ** 0.5
        ph = 2 * math.pi * (kx * U + ky * V) + rng.uniform(0, 6.28)
        c = np.cos(ph) * amp * 2 * math.pi
        dx += c * kx; dy += c * ky
    s_ = 0.9 / max(np.abs(dx).max(), np.abs(dy).max())
    n = np.stack([-dx * s_, -dy * s_, np.ones_like(dx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = n * 0.5 + 0.5
    img = bpy.data.images.new("water_ripples", size, size, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_material(name: str, pack: Path, tex_size: int | None):
    spec = MATERIALS.get(name)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    if spec is None:  # a photo texture, named after its file
        photo = PHOTOS / name
        cands = [p for p in (photo.with_suffix(".jpg"), photo.with_suffix(".png")) if p.exists()]
        if cands:
            t = _tex(nt, cands[0])
            nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.85
        return m
    tex, rough, metal, flat = spec
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if name == "bars":
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.get("bars_mask") or make_bars_image()
        rnd = nt.nodes.new("ShaderNodeMath"); rnd.operation = "ROUND"
        nt.links.new(t.outputs["Alpha"], rnd.inputs[0])
        nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
        bsdf.inputs["Base Color"].default_value = (*flat, 1)
        m.surface_render_method = "DITHERED"
        m.use_backface_culling = False
        return m
    if name == "water":
        # murky lagoon water: a dark green-brown body, mirror-like at low angles, wind ripples
        bsdf.inputs["Base Color"].default_value = (*flat, 1)
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Specular IOR Level"].default_value = 0.6
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.get("water_ripples") or make_water_normal()
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.55
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        return m
    if name.startswith("grime"):
        # dirt decal: dark colour with alpha, laid a few millimetres off the wall
        t = _tex(nt, pack / "textures" / f"{tex}.png")
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
        m.surface_render_method = "DITHERED"
        m.use_backface_culling = False
        return m
    if tex:
        col = pack / "textures" / f"{tex}_color.jpg"
        t = _tex(nt, col)
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        rp = pack / "textures" / f"{tex}_rough.jpg"
        if rp.exists():
            r = _tex(nt, rp, non_color=True)
            nt.links.new(r.outputs["Color"], bsdf.inputs["Roughness"])
        npth = pack / "textures" / f"{tex}_normal.jpg"
        if npth.exists():
            n = _tex(nt, npth, non_color=True)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.8
            nt.links.new(n.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    elif flat:
        bsdf.inputs["Base Color"].default_value = (*flat, 1)
    else:
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    if name == "glass":
        bsdf.inputs["Specular IOR Level"].default_value = 0.7
    return m


def get_material(name, pack, tex_size=None):
    return bpy.data.materials.get(name) or make_material(name, pack, tex_size)


# ---------------------------------------------------------------- meshes
def mesh_from_npz(path: Path, name: str, pack: Path):
    z = np.load(path)
    mats = sorted({k.split("|")[0] for k in z.files})
    vs, uvs, cs, ts, mi = [], [], [], [], []
    off = 0
    for i, m in enumerate(mats):
        v, uv, c, t = z[f"{m}|v"], z[f"{m}|uv"], z[f"{m}|c"], z[f"{m}|t"]
        if len(t) == 0:
            continue
        vs.append(v); uvs.append(uv); cs.append(c); ts.append(t + off); mi.append(np.full(len(t), i, np.int32))
        off += len(v)
    if not vs:
        return None
    V = np.concatenate(vs); UV = np.concatenate(uvs); C = np.concatenate(cs); T = np.concatenate(ts); MI = np.concatenate(mi)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(T) * 3)
    me.loops.foreach_set("vertex_index", T.astype(np.int32).ravel())
    me.polygons.add(len(T))
    me.polygons.foreach_set("loop_start", np.arange(0, len(T) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("material_index", MI)
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", UV[T.ravel()].astype(np.float32).ravel())
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", C.astype(np.float32).ravel())
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    for m in mats:
        me.materials.append(get_material(m, pack))
    ob = bpy.data.objects.new(name, me)
    return ob


# ---------------------------------------------------------------- props
_protos: dict[str, bpy.types.Mesh] = {}


def prop_mesh(file: str, pack: Path):
    if file in _protos:
        return _protos[file]
    p = pack / "props" / file
    if not p.exists():
        _protos[file] = None
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(p))
    new = [o for o in bpy.data.objects if o not in before]
    me = None
    for o in new:
        if o.type == "MESH" and me is None:
            me = o.data
            me.name = Path(file).stem
        bpy.data.objects.remove(o, do_unlink=True)
    _protos[file] = me
    return me


# ---------------------------------------------------------------- scene
def build(chunks_dir: Path, pack: Path, out: Path, lods=(0, 1)):
    man = json.loads((chunks_dir / "manifest.json").read_text())
    sc = bpy.context.scene
    built = {0: [], 1: []}
    for lod in lods:
        col = bpy.data.collections.new(f"LOD{lod}")
        sc.collection.children.link(col)
        for ch in man["chunks"]:
            f = chunks_dir / ch["files"][f"lod{lod}"]
            root = bpy.data.objects.new(f"{ch['id']}_lod{lod}", None)
            col.objects.link(root)
            ob = mesh_from_npz(f, f"{ch['id']}_lod{lod}_mesh", pack)
            parts = [root]
            if ob:
                col.objects.link(ob); ob.parent = root; parts.append(ob)
            for i, p in enumerate(ch.get("props", [])):
                kind = p.get("kind", "")
                if lod == 1 and kind in LOD1_SKIP:
                    continue
                me = prop_mesh(p["file"], pack)
                if me is None:
                    continue
                po = bpy.data.objects.new(f"{ch['id']}_{kind}_{i}", me)
                po.location = (p["x"], p["y"], p.get("z", 0.0))
                po.rotation_euler = (0, 0, p.get("heading", 0.0))
                s = p.get("scale", 1.0)
                po.scale = tuple(s) if isinstance(s, (list, tuple)) else (s, s, s)
                po["tk_prop"] = 1
                col.objects.link(po); po.parent = root; parts.append(po)
            built[lod].append((ch, root, parts))
        if lod == 1:
            col.hide_render = True
    return man, built


def game_materials(built, tex_px=512):
    """Lighter materials for game export: colour map only (downsized), vertex colours, no normal or
    roughness maps. LOD1 drops textures entirely and keeps the average texture colour."""
    for img in list(bpy.data.images):
        if img.name in ("bars_mask", "water_ripples") or not img.has_data and not img.filepath:
            continue
        if img.colorspace_settings.name == "Non-Color":
            continue
        lim = TEX_KEEP.get(img.name, tex_px)
        if max(img.size) > lim:
            k = lim / max(img.size)
            img.scale(max(1, int(img.size[0] * k)), max(1, int(img.size[1] * k)))
    for m in list(bpy.data.materials):
        if not m.use_nodes:
            continue
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            continue
        for inp in ("Roughness", "Normal"):
            if m.name == "water":
                continue  # the ripples are the water, keep them in the game too
            for l in list(bsdf.inputs[inp].links):
                nt.links.remove(l)
    lod1_cache = {}
    for ch, root, parts in built.get(1, []):
        for o in parts:
            if o.type != "MESH" or not o.name.endswith("_mesh"):
                continue
            for i, m in enumerate(o.data.materials):
                if m is None or m.name == "bars":
                    continue
                if m.name not in lod1_cache:
                    flat = m.copy(); flat.name = m.name + "_far"
                    nt = flat.node_tree
                    tex = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image]
                    mix = next((n for n in nt.nodes if n.type == "MIX"), None)
                    if tex and mix is not None:
                        px = np.empty(len(tex[0].image.pixels), np.float32)
                        tex[0].image.pixels.foreach_get(px)
                        mean = px.reshape(-1, 4)[:, :3].mean(0)
                        for l in list(mix.inputs["A"].links):
                            nt.links.remove(l)
                        mix.inputs["A"].default_value = (*mean, 1)
                        for n in tex:
                            nt.nodes.remove(n)
                    lod1_cache[m.name] = flat
                o.data.materials[i] = lod1_cache[m.name]
    # windows on far buildings are already dark bands, so bars go
    for ch, root, parts in built.get(1, []):
        for o in parts:
            if o.type == "MESH" and o.name.endswith("_mesh"):
                for i, m in enumerate(o.data.materials):
                    if m and m.name == "bars":
                        o.data.materials[i] = bpy.data.materials.get("iron")


def export_chunks(built, out: Path, jpeg_quality=80):
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    index = []
    for lod, items in built.items():
        for ch, root, parts in items:
            bpy.ops.object.select_all(action="DESELECT")
            for o in parts:
                o.hide_set(False)
                o.select_set(True)
            path = out / "chunks" / f"{ch['id']}_lod{lod}.glb"
            bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                                      export_apply=False, export_gpu_instances=True,
                                      export_vertex_color="MATERIAL", export_image_format="AUTO",
                                      export_jpeg_quality=jpeg_quality, export_cameras=False,
                                      export_lights=False, export_yup=True)
            index.append({"id": ch["id"], "lod": lod, "file": f"chunks/{path.name}", "bounds": ch["bounds"],
                          "bytes": path.stat().st_size})
    return index


# ---------------------------------------------------------------- render
def setup_render(samples: int, res: tuple[int, int], sky_hdr: Path | None = None):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    for attr, val in (("sun_disc", False), ("sun_elevation", math.radians(52)), ("sun_rotation", math.radians(125)),
                      ("altitude", 50.0), ("air_density", 1.2), ("aerosol_density", 2.5)):
        if hasattr(sky, attr):
            setattr(sky, attr, val)
        elif attr in sky.inputs:
            sky.inputs[attr].default_value = val
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.35
    sun_energy = 4.5
    if sky_hdr and sky_hdr.exists():  # a photographed sky (Poly Haven HDRI) for real daylight and clouds
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(sky_hdr))
        mapping = nt.nodes.new("ShaderNodeMapping")
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value[2] = math.radians(-55)
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.9
        sun_energy = 3.2
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = sun_energy
    sun.data.color = (1.0, 0.95, 0.88)
    sun.data.angle = math.radians(1.5)
    sun.rotation_euler = (math.radians(38), 0, math.radians(-35))
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.clip_start = 0.3
    cam.data.clip_end = 6000
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def add_context_ground(man):
    """Render-only ground around the district so previews do not show the edge of the world."""
    x0, y0, x1, y1 = man["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    me = bpy.data.meshes.new("context_ground")
    R = 6000
    me.from_pydata([(cx - R, cy - R, -0.7), (cx + R, cy - R, -0.7), (cx + R, cy + R, -0.7), (cx - R, cy + R, -0.7)],
                   [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("context_ground")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.07, 0.062, 0.05, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
    me.materials.append(m)
    ob = bpy.data.objects.new("context_ground", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def render_views(views, cam, out: Path):
    sc = bpy.context.scene
    shots = []
    (out / "previews").mkdir(parents=True, exist_ok=True)
    for v in views:
        cam.location = Vector(v["loc"])
        d = Vector(v["look_at"]) - cam.location
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = v.get("lens", 28)
        # a street camera can stand where a prop was placed: hide props right around the lens
        # (and for a building view, anything standing in the line of sight to the front)
        a2 = cam.location.xy
        b2 = Vector(v["look_at"][:2])
        ab = b2 - a2
        for ob in bpy.data.objects:
            if ob.get("tk_prop"):
                pxy = Vector(ob.matrix_world.translation[:2])
                near = (pxy - a2).length < 3.5
                if not near and v["name"].startswith(("recipe", "landmark")) and ab.length > 1:
                    t = max(0.0, min(0.8, (pxy - a2).dot(ab) / ab.length_squared))
                    near = (pxy - (a2 + ab * t)).length < 3.0
                ob.hide_render = near
        p = out / "previews" / f"{v['name']}.png"
        sc.render.filepath = str(p)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        log(f"rendered {p.name} in {time.time() - t:.0f} s")
        shots.append(str(p))
    return shots


def default_views(man):
    x0, y0, x1, y1 = man["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = max(x1 - x0, y1 - y0)
    return [{"name": "overview", "loc": [cx - 0.55 * R, cy - 0.75 * R, 0.55 * R], "look_at": [cx, cy, 0], "lens": 30}]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default=".", help="folder of straightened photo textures")
    ap.add_argument("--views", help="views.json: [{name, loc, look_at, lens}]")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--blend", action="store_true", help="also save district.blend for clean-up in Blender")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--only-views", nargs="*")
    a = ap.parse_args(argv)
    global PHOTOS
    PHOTOS = Path(a.photos)
    chunks, pack, out = Path(a.chunks), Path(a.pack), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reset()
    man, built = build(chunks, pack, out, lods=(0,) if a.no_export else (0, 1))
    log(f"scene built in {time.time() - t0:.1f} s, {len(bpy.data.objects)} objects")
    result = {"chunks": [], "previews": []}
    if not a.no_render:
        w, h = (int(x) for x in a.res.split("x"))
        cam = setup_render(a.samples, (w, h), Path(a.pack) / "sky.hdr")
        ctx = add_context_ground(man)
        views = json.loads(Path(a.views).read_text()) if a.views else default_views(man)
        if a.only_views:
            views = [v for v in views if v["name"] in a.only_views]
        result["previews"] = render_views(views, cam, out)
        bpy.data.objects.remove(ctx, do_unlink=True)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "district.blend"), compress=True)
        log("saved district.blend")
    if not a.no_export:
        t = time.time()
        game_materials(built)
        result["chunks"] = export_chunks(built, out)
        log(f"exported {len(result['chunks'])} GLB files in {time.time() - t:.1f} s, "
            f"{sum(c['bytes'] for c in result['chunks']) / 1e6:.1f} MB")
    (out / "build_result.json").write_text(json.dumps(result, indent=1))
    log(f"done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
