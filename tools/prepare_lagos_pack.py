"""Refine free CC0 source assets into the Lagos style pack.

Run with Blender's Python (pip package `bpy`, or `blender -b -P`):

    python tools/prepare_lagos_pack.py --src ~/terrakiln-sources --out terrakiln/stylepacks/lagos

Every prop is cleaned the same way before it goes into the pack:
  * all meshes joined into one object, parents and transforms applied
  * turned so it faces +X, scaled to real-world size in metres
  * origin moved to the bottom centre, so it stands on the ground
  * materials recoloured or given their texture, junk materials merged
  * exported as a small GLB (glTF is Y up; Blender X stays X)

Source folders are the CC0 asset packs from Kenney and Quaternius and the
ambientCG texture sets. `tools/get_sources.sh` downloads them.
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Matrix

KENNEY = "opengameart-kenney-3d-art"
RL = "github/realistic"
QUAT = "opengameart-quaternius-3d-art"
G = "GLB format"
PHA = "polyhaven-models-architecture"
PHI = "polyhaven-models-industrial-and-infrastructure"
PHC = "polyhaven-models-containers-and-storage"

# hex colours are sRGB
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb(hexstr: str):
    h = hexstr.lstrip("#")
    return tuple(_lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)) + (1.0,)


BODY = (94, 160, 242)  # the blue body colour in Quaternius CarTexture.png
CAR_TEX = f"{QUAT}/lowpoly-cars/Car Pack/Car Pack/Blends/CarTexture.png"
TAXI_TEX = f"{QUAT}/lowpoly-cars/Car Pack/Car Pack/Blends/TaxiTexture.png"

# out file -> recipe
# size: ("x"|"y"|"z"|"long", metres)  - which extent of the turned model is set to that size
# rotz: degrees to turn the source so its front faces +X
# mats: material name (or "*") -> (hex colour, roughness, metallic) or "texture:<path>"
# keep: only these source objects; drop: remove parts whose name contains these; moves: shift named source parts (assembling kits); decimate: keep this share of faces
# anchor: "back" puts the back face at x = 0 (wall pieces), else the centre
# tint: recolour the base colour textures, keeping their dirt; tex_max: shrink textures
PROPS = {
    # realistic textured vehicles (CC0 scan-style models), all refined below: recoloured to Lagos
    # liveries, front turned to +X, sized to the real vehicle
    "danfo.glb": dict(  # Ford Transit style minibus painted danfo yellow with the black bands
        src=f"{RL}/van_minibus.glb", rotz=90, size=("long", 5.3),
        mats={"Paint_silver": ("#e9a90a", .45, .1)}, stripes=True),
    "taxi.glb": dict(src=f"{RL}/blue-sedan-car.glb", rotz=90, size=("long", 4.6), repaint=(220, "#f2b90f"), tex_max=1024),
    "car_sedan.glb": dict(src=f"{RL}/champagne-luxury-sedan.glb", rotz=90, size=("long", 4.8), tex_max=1024),
    "car_sedan_dark.glb": dict(src=f"{RL}/black-sedan-car.glb", rotz=90, size=("long", 4.7), tex_max=1024),
    "car_suv.glb": dict(src=f"{RL}/blue-sedan-car.glb", rotz=90, size=("long", 4.6), repaint=(220, "#c4c7cb"), tex_max=1024),
    "car_hatch.glb": dict(src=f"{RL}/blue-sedan-car.glb", rotz=90, size=("long", 4.6), tex_max=1024),
    "car_hatch_red.glb": dict(src=f"{RL}/blue-sedan-car.glb", rotz=90, size=("long", 4.6), repaint=(220, "#7e1a1f"), tex_max=1024),
    # market umbrellas: twelve-panel umbrella on a wooden pole, repainted in the colours seen in Lagos markets
    "parasol_a.glb": dict(src=f"{RL}/resort_parasol.glb", size=("z", 2.7), double_sided=True,
                          mats={"resort_teal": ("#b81d26", .85, 0), "resort_ivory": ("#ece6d6", .85, 0)}),
    "parasol_b.glb": dict(src=f"{RL}/resort_parasol.glb", size=("z", 2.7), double_sided=True,
                          mats={"resort_teal": ("#1f4fa8", .85, 0), "resort_ivory": ("#f0c22c", .85, 0)}),
    "parasol_c.glb": dict(src=f"{RL}/resort_parasol.glb", size=("z", 2.7), double_sided=True,
                          mats={"resort_teal": ("#2e7d3c", .85, 0), "resort_ivory": ("#ece6d6", .85, 0)}),
    "parasol_d.glb": dict(src=f"{RL}/resort_parasol.glb", size=("z", 2.7), double_sided=True,
                          mats={"resort_teal": ("#f2c618", .85, 0), "resort_ivory": ("#1d1d1f", .85, 0)}),
    # coconut and date palms with full frond crowns and hanging nuts
    "palm_a.glb": dict(src=f"{RL}/coconut-palm-tree.glb", size=("z", 12.0), double_sided=True, tex_max=1024),
    "palm_b.glb": dict(src=f"{RL}/tropical-coconut-palm.glb", rotz=40, size=("z", 10.5), double_sided=True, tex_max=1024),
    "palm_c.glb": dict(src=f"{RL}/date-palm-tree.glb", size=("z", 7.5), double_sided=True, tex_max=1024),
    # keke: detailed three-wheeler with chrome, seats and canopy, repainted keke yellow
    "keke.glb": dict(src=f"{RL}/tuktuk_sendit.glb", rotz=-90, size=("long", 2.7), repaint=(185, "#f2bd14", 45), tex_max=1024),
    "stall_a.glb": dict(  # open wooden display rack, as traders set out goods
        src="polyhaven-models-furniture/wooden_display_shelves_01/1k/wooden_display_shelves_01_1k.gltf",
        rotz=0, size=("z", 1.6), decimate=0.6, tex_max=512),
    "stall_b.glb": dict(  # long painted bench used as a selling table
        src="polyhaven-models-furniture/painted_wooden_bench/1k/painted_wooden_bench_1k.gltf",
        rotz=90, size=("long", 1.8), decimate=0.5, tex_max=512),
    "stall_c.glb": dict(  # bare market table
        src="polyhaven-models-furniture/painted_wooden_table/1k/painted_wooden_table_1k.gltf",
        rotz=0, size=("z", 0.8), decimate=0.5, tex_max=512),
    "electric_pole.glb": dict(  # pole with a cross arm and insulators, assembled from the kit
        src=f"{PHI}/modular_electricity_poles/1k/modular_electricity_poles_1k.gltf",
        keep=["pole_large", "connection_large_01"], moves={"connection_large_01": (3.0, 0.0, 1.46)},
        rotz=90, size=("z", 9.0), decimate=0.25, tex_max=512),
    "streetlight.glb": dict(
        src=f"{KENNEY}/city-kit-roads/kenney_city-kit-roads_2.2/Models/{G}/light-curved.glb",
        rotz=90, size=("z", 8.0), mats={"*": ("#8d9196", .42, .85)}),  # galvanised steel, not toy white
    "container_kiosk.glb": dict(  # painted roadside kiosk with a serving window and small tables
        src=f"{RL}/street-food-kiosk.glb", rotz=90, size=("z", 2.7), tex_max=1024),
    "water_tank.glb": dict(
        src=f"{KENNEY}/survival-kit/kenney_survival-kit/Models/{G}/barrel.glb",
        rotz=0, size=("z", 1.6), mats={"*": ("#141414", .55, 0)}),
    "barrel.glb": dict(
        src=f"{PHC}/barrel_03/1k/barrel_03_1k.gltf", rotz=0, size=("z", 0.9), tint="#1f4fa8",
        decimate=0.5, tex_max=256),
    "crate.glb": dict(
        src=f"{PHC}/plastic_jerrycan/1k/plastic_jerrycan_1k.gltf", rotz=0, size=("z", 0.45),
        tint="#e8c21c", decimate=0.4, tex_max=256),
    "crate_large.glb": dict(
        src=f"{PHC}/plastic_crate_01/1k/plastic_crate_01_1k.gltf", rotz=0, size=("long", 0.6),
        decimate=0.4, tex_max=256),
    "shutter_door_blue.glb": dict(
        src=f"{PHA}/rollershutter_door/1k/rollershutter_door_1k.gltf", keep=["rollershutter_door"],
        rotz=90, size=("z", 2.4), anchor="back", tint="#2f5d9e", tex_max=512),
    "shutter_door_maroon.glb": dict(
        src=f"{PHA}/rollershutter_door/1k/rollershutter_door_1k.gltf", keep=["rollershutter_door"],
        rotz=90, size=("z", 2.4), anchor="back", tint="#7a2630", tex_max=512),
    "shutter_door_green.glb": dict(
        src=f"{PHA}/rollershutter_door/1k/rollershutter_door_1k.gltf", keep=["rollershutter_door"],
        rotz=90, size=("z", 2.4), anchor="back", tint="#2f6b45", tex_max=512),
    "shutter_door_grey.glb": dict(
        src=f"{PHA}/rollershutter_door/1k/rollershutter_door_1k.gltf", keep=["rollershutter_door"],
        rotz=90, size=("z", 2.4), anchor="back", tint="#8a8f94", tex_max=512),
    "iron_gate.glb": dict(
        src=f"{PHA}/large_iron_gate/1k/large_iron_gate_1k.gltf",
        rotz=90, size=("z", 2.9), anchor="back", decimate=0.12, tex_max=512),
    "ac_unit.glb": dict(
        src=f"{PHI}/exterior_aircon_unit/1k/exterior_aircon_unit_1k.gltf", keep=["exterior_aircon_unit"],
        rotz=90, size=("z", 0.62), anchor="back", decimate=0.15, tex_max=256),
    "ac_unit_rusted.glb": dict(
        src=f"{PHI}/exterior_aircon_unit/1k/exterior_aircon_unit_1k.gltf", keep=["exterior_aircon_unit_rusted"],
        rotz=90, size=("z", 0.62), anchor="back", decimate=0.15, tex_max=256),
    "generator.glb": dict(
        src=f"{PHI}/portable_generator/1k/portable_generator_1k.gltf", keep=["portable_generator"],
        rotz=90, size=("long", 0.7), decimate=0.08, tex_max=256),
    "basket.glb": dict(
        src=f"{PHC}/wicker_basket_01/1k/wicker_basket_01_1k.gltf", rotz=0, size=("long", 0.5),
        decimate=0.3, tex_max=256),
    "carton.glb": dict(
        src=f"{PHC}/cardboard_box_01/1k/cardboard_box_01_1k.gltf", rotz=0, size=("long", 0.55),
        decimate=0.5, tex_max=256),
    "chair.glb": dict(
        src="polyhaven-models-furniture/plastic_monobloc_chair_01/1k/plastic_monobloc_chair_01_1k.gltf",
        rotz=90, size=("z", 0.85), decimate=0.3, tex_max=256),
}

# texture sets copied as they are: pack name -> ambientCG set
# (walls, roofs, shutters, roads and concrete come from tools/prepare_textures.py)
TEXTURES = {
    "ground": "ambientcg-materials-concrete/Concrete001",
}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_any(path: Path):
    if path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))


def join_meshes() -> bpy.types.Object:
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            continue
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return ob


def bounds(ob):
    vs = [v.co for v in ob.data.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    return mn, mx


def orient_scale(ob, rotz_deg: float, size):
    ob.data.transform(Matrix.Rotation(math.radians(rotz_deg), 4, "Z"))
    mn, mx = bounds(ob)
    ext = mx - mn
    axis, metres = size
    cur = {"x": ext.x, "y": ext.y, "z": ext.z, "long": max(ext.x, ext.y)}[axis]
    s = metres / cur
    c = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    ob.data.transform(Matrix.Scale(s, 4) @ Matrix.Translation(-c))
    ob.data.update()


def flat_material(name, colour, rough, metal):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgb(colour)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def texture_material(name, img_path: Path, swap=None):
    if swap:
        from PIL import Image
        import tempfile
        im = Image.open(img_path).convert("RGB")
        px = im.load()
        for x in range(im.width):
            for y in range(im.height):
                for src, hexstr in swap.items():
                    if px[x, y] == tuple(src):
                        h = hexstr.lstrip("#")
                        px[x, y] = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        img_path = Path(tempfile.mkdtemp()) / (img_path.stem + "_" + name + ".png")
        im.save(img_path)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(img_path))
    t.interpolation = "Closest"  # palette textures: keep colours crisp
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.55
    return m


def apply_materials(ob, mats: dict, src_root: Path, swap=None):
    if not mats:
        return
    cache = {}
    for i, slot in enumerate(ob.material_slots):
        key = slot.material.name.split(".")[0] if slot.material else ""
        full = slot.material.name if slot.material else ""
        spec = mats.get(full) or mats.get(key) or mats.get("*")
        if spec is None:
            continue
        ck = str(spec)
        if ck not in cache:
            if isinstance(spec, str) and spec.startswith("texture:"):
                cache[ck] = texture_material(f"tex_{len(cache)}", src_root / spec[8:], swap)
            else:
                cache[ck] = flat_material("c" + spec[0].lstrip("#"), *spec)
        slot.material = cache[ck]
    # merge slots that now share a material
    bpy.ops.object.material_slot_remove_unused()


def add_stripes(ob):
    """Danfo look: two black bands along both sides of the yellow body."""
    import bmesh
    mn, mx = bounds(ob)
    L, W, H = mx.x - mn.x, mx.y - mn.y, mx.z - mn.z
    black = flat_material("danfo_stripe", "#111111", .5, 0)
    ob.data.materials.append(black)
    idx = len(ob.data.materials) - 1
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for zc, hh in ((0.40, 0.045), (0.31, 0.03)):
        for sy in (-1, 1):
            # find the body surface at this height so the band sits on it
            ys = [v.co.y * sy for v in bm.verts if abs(v.co.z - (mn.z + zc * H)) < 0.08 * H and abs(v.co.x) < 0.3 * L]
            yb = (max(ys) if ys else W / 2) + 0.006
            r = bmesh.ops.create_cube(bm, size=1.0)
            vs = r["verts"]
            bmesh.ops.scale(bm, vec=(0.86 * L, 0.01, hh * H), verts=vs)
            bmesh.ops.translate(bm, vec=(0, sy * yb, mn.z + zc * H), verts=vs)
            for f in {f for v in vs for f in v.link_faces}:
                f.material_index = idx
    bm.to_mesh(ob.data)
    bm.free()


def hue_shift(ob, degrees: float):
    """Turn the hue of the object's palette textures (greys stay grey): one model, more colours."""
    import numpy as np
    done = {}
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type != "TEX_IMAGE" or not n.image:
                continue
            if n.image.name not in done:
                img = n.image.copy()
                img.name = n.image.name + f"_h{int(degrees)}"
                px = np.empty(len(img.pixels), np.float32)
                n.image.pixels.foreach_get(px)
                px = px.reshape(-1, 4)
                r, g, b = px[:, 0], px[:, 1], px[:, 2]
                mx, mn = px[:, :3].max(1), px[:, :3].min(1)
                d = mx - mn + 1e-9
                h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
                h = (h + degrees / 360.0) % 1.0
                sat = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
                i = np.floor(h * 6).astype(int) % 6
                f = h * 6 - np.floor(h * 6)
                p_, q_, t_ = mx * (1 - sat), mx * (1 - f * sat), mx * (1 - (1 - f) * sat)
                choices = [(mx, t_, p_), (q_, mx, p_), (p_, mx, t_), (p_, q_, mx), (t_, p_, mx), (mx, p_, q_)]
                out = np.zeros_like(px[:, :3])
                for k, (cr, cg, cb) in enumerate(choices):
                    sel = i == k
                    out[sel, 0], out[sel, 1], out[sel, 2] = cr[sel], cg[sel], cb[sel]
                px[:, :3] = out
                img.pixels.foreach_set(px.ravel())
                img.pack()
                done[n.image.name] = img
            n.image = done[n.image.name]


def keep_only(names):
    for o in list(bpy.context.scene.objects):
        if o.type == "MESH" and o.name.split(".")[0] not in names:
            bpy.data.objects.remove(o, do_unlink=True)


def decimate(ob, ratio: float):
    mod = ob.modifiers.new("dec", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier=mod.name)


def anchor_back(ob):
    mn, _ = bounds(ob)
    ob.data.transform(Matrix.Translation((-mn.x, 0, 0)))
    ob.data.update()


def _base_images(ob):
    imgs = []
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None or not b.inputs["Base Color"].links:
            continue
        n = b.inputs["Base Color"].links[0].from_node
        if n.type == "TEX_IMAGE" and n.image:
            imgs.append((n, n.image))
    return imgs


def tint_images(ob, hexstr: str):
    """Paint the base colour: keep each pixel's light and dirt, take the hue from hexstr."""
    import numpy as np
    col = np.array(rgb(hexstr)[:3], np.float32)
    for n, im in _base_images(ob):
        img = im.copy()
        img.name = im.name + "_" + hexstr.lstrip("#")
        px = np.empty(len(img.pixels), np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        lum = px[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        k = lum / max(1e-4, float(np.median(lum)))
        px[:, :3] = np.clip(col[None, :] * k[:, None], 0, 1)
        img.pixels.foreach_set(px.ravel())
        img.pack()
        n.image = img



def repaint(ob, src_hue: float, hexstr: str, width: float = 40.0):
    """Respray the body: texels near src_hue (degrees) and clearly coloured take the new paint,
    keeping their own shading and dirt; glass, tyres, chrome and trim stay as they are."""
    import numpy as np
    hx = hexstr.lstrip("#")
    col = np.array([int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)  # texels are sRGB
    for n, im in _base_images(ob):
        img = im.copy()
        img.name = im.name + "_paint_" + hexstr.lstrip("#")
        px = np.empty(len(img.pixels), np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        mx, mn = px[:, :3].max(1), px[:, :3].min(1)
        d = mx - mn + 1e-9
        h = (np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0) % 360
        sat = d / (mx + 1e-9)
        dh = np.abs((h - src_hue + 180) % 360 - 180)
        sel = (dh < width) & (sat > 0.18) & (mx > 0.03)
        if not sel.any():
            continue
        k = mx[sel] / max(1e-4, float(np.percentile(mx[sel], 80)))
        px[sel, :3] = np.clip(col[None, :] * k[:, None], 0, 1)
        img.pixels.foreach_set(px.ravel())
        img.pack()
        n.image = img

def grade_bark(ob):
    """Turn orange and red-brown texels (the source's cartoon trunks) into grey-brown bark."""
    import numpy as np
    bark = np.array(rgb("#5d5146")[:3], np.float32)
    for n, im in _base_images(ob):
        img = im.copy()
        img.name = im.name + "_bark"
        px = np.empty(len(img.pixels), np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        warm = (r > g * 1.12) & (r > b * 1.3)
        lum = px[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        if warm.any():
            k = lum[warm] / max(1e-4, float(np.median(lum[warm])))
            px[warm, :3] = np.clip(bark[None, :] * (0.6 + 0.4 * k[:, None]), 0, 1)
        img.pixels.foreach_set(px.ravel())
        img.pack()
        n.image = img


def make_umbrella(ob, colours):
    """Refine the toy parasol: drop its table disc, widen the canopy, sew panels in alternating colours."""
    import bmesh
    mn, mx = bounds(ob)
    H = mx.z - mn.z
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    drop = [f for f in bm.faces
            if 0.12 < f.calc_center_median().z / H < 0.34 and f.calc_center_median().xy.length / H > 0.06]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    for v in bm.verts:
        zr = v.co.z / H
        if zr > 0.6:  # wider canopy
            v.co.x *= 1.4
            v.co.y *= 1.4
        if zr > 0.77:  # steeper roof, like a real market umbrella
            v.co.z = 0.77 * H + (v.co.z - 0.77 * H) * 1.25
    fabric = [flat_material(f"fabric_{i}", c, 0.8, 0.0) for i, c in enumerate(colours)]
    metal = flat_material("pole", "#3b3c3e", 0.5, 0.6)
    ob.data.materials.clear()
    for m in fabric + [metal]:
        ob.data.materials.append(m)
    canopy = [f for f in bm.faces if f.calc_center_median().z / H > 0.62 and f.calc_center_median().xy.length > 0.08]
    # panels are the sectors between the canopy's corner ribs
    rim = max(v.co.xy.length for v in bm.verts)
    corners = sorted(math.atan2(v.co.y, v.co.x) for v in bm.verts if v.co.xy.length > rim * 0.97)
    a0 = corners[0] if corners else 0.0
    n_panels = 6
    for f in bm.faces:
        f.material_index = len(fabric)
    for f in canopy:
        c = f.calc_center_median()
        k = int(((math.atan2(c.y, c.x) - a0) % (2 * math.pi)) / (2 * math.pi / n_panels))
        f.material_index = k % len(fabric)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def shrink_textures(ob, size: int):
    seen = set()
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.name not in seen:
                seen.add(n.image.name)
                w, h = n.image.size
                if max(w, h) > size:
                    n.image.scale(min(w, size), min(h, size))
                    n.image.pack()


def cleanup(ob, double_sided=False):
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0005)
    bpy.ops.mesh.delete_loose()
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in ob.data.materials:
        if m:
            m.use_backface_culling = not double_sided


def export(ob, path: Path):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_apply=True, export_cameras=False, export_lights=False,
                              export_yup=True)


def render_check(files, out_png: Path):
    """Two views per prop: front (from +X) and three-quarter, on one sheet."""
    reset()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = 300, 240
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.6, 0.65, 1)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.5; sun.rotation_euler = (math.radians(40), 0, math.radians(30))
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
    sc.camera = cam
    from PIL import Image
    tiles = []
    for f in files:
        for o in [o for o in sc.objects if o.type == "MESH"]:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.import_scene.gltf(filepath=str(f))
        obs = [o for o in sc.objects if o.type == "MESH"]
        mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
        for o in obs:
            for c in o.bound_box:
                wv = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, wv)); mx = Vector(map(max, mx, wv))
        ctr = (mn + mx) / 2; r = (mx - mn).length
        for k, (az, el) in enumerate(((0, 12), (35, 25))):
            a, e = math.radians(az), math.radians(el)
            cam.location = ctr + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * r * 1.5
            d = ctr - cam.location
            cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
            p = out_png.parent / f"_{f.stem}_{k}.png"
            sc.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            tiles.append((f.stem, p))
    cols = 6
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * 300, rows * 240), "white")
    from PIL import ImageDraw
    dr = ImageDraw.Draw(sheet)
    for i, (name, p) in enumerate(tiles):
        im = Image.open(p)
        x, y = (i % cols) * 300, (i // cols) * 240
        sheet.paste(im, (x, y)); dr.text((x + 4, y + 4), name, fill="black")
        p.unlink()
    sheet.save(out_png)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder holding the downloaded source packs")
    ap.add_argument("--out", required=True, help="style pack folder")
    ap.add_argument("--only", nargs="*", help="only these prop files")
    ap.add_argument("--check", help="write a contact sheet PNG of the refined props here")
    a = ap.parse_args(argv)
    src, out = Path(a.src).expanduser(), Path(a.out)
    (out / "props").mkdir(parents=True, exist_ok=True)
    (out / "textures").mkdir(parents=True, exist_ok=True)
    done = []
    for name, r in PROPS.items():
        if a.only and name not in a.only:
            continue
        reset()
        import_any(src / r["src"])
        if r.get("keep"):
            keep_only(r["keep"])
        for o in list(bpy.context.scene.objects):  # drop: parts whose name contains any of these
            if o.type == "MESH" and any(d in o.name for d in r.get("drop", [])):
                bpy.data.objects.remove(o, do_unlink=True)
        for oname, d in r.get("moves", {}).items():
            o = bpy.data.objects.get(oname)
            if o:
                o.location = o.location + Vector(d)
        bpy.context.view_layer.update()  # join_meshes reads matrix_world
        ob = join_meshes()
        orient_scale(ob, r.get("rotz", 0), r["size"])
        if r.get("anchor") == "back":
            anchor_back(ob)
        if r.get("decimate"):
            decimate(ob, r["decimate"])
        if r.get("tint"):
            tint_images(ob, r["tint"])
        if r.get("bark"):
            grade_bark(ob)
        if r.get("tex_max"):
            shrink_textures(ob, r["tex_max"])
        apply_materials(ob, r.get("mats"), src, r.get("swap"))
        if r.get("hue"):
            hue_shift(ob, r["hue"])
        if r.get("repaint"):
            repaint(ob, *r["repaint"])
        if r.get("stripes"):
            add_stripes(ob)
        if r.get("umbrella"):
            make_umbrella(ob, r["umbrella"])
        cleanup(ob, r.get("double_sided", False) or bool(r.get("umbrella")))
        ob.name = Path(name).stem
        export(ob, out / "props" / name)
        mn, mx = bounds(ob)
        ext = mx - mn
        print(f"OK {name}: {ext.x:.2f} x {ext.y:.2f} x {ext.z:.2f} m, {len(ob.data.polygons)} faces")
        done.append(out / "props" / name)
    for name, rel in TEXTURES.items():
        d = src / rel
        if not d.exists():
            print("missing texture set", rel); continue
        base = d.name
        for kind, suffix in (("color", "Color"), ("normal", "NormalGL"), ("rough", "Roughness")):
            f = d / "1K-JPG" / f"{base}_1K-JPG_{suffix}.jpg"
            if f.exists():
                shutil.copy(f, out / "textures" / f"{name}_{kind}.jpg")
    if a.check and done:
        render_check(done, Path(a.check))
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
