"""Props for the Accra, Nairobi, Johannesburg and Cairo packs, refined in Blender from downloaded
models (Objaverse) and from the Lagos pack's own vehicles.

    python3 tools/prepare_africa_cities.py --objaverse DIR [--only name ...] [--check sheet.png]

--objaverse DIR holds the Objaverse GLBs named <uid>.glb. Every model is joined, cleaned, decimated
to a game budget, turned so its front faces +X, sized to the real thing, stood on z=0 and given the
paint of its city:
  * Toyota HiAce, the minibus of all four cities: Johannesburg's white minibus taxi, Nairobi's
    matatu with the yellow band the law asks for, Accra's trotro in faded cream, blue and green
  * Lagos Crafter recoloured: Nairobi's big matatu (white, yellow band), Accra's big trotro
  * Lagos Corolla with Accra's taxi paint: yellow front and rear corners on any body colour
  * Cairo: the black-and-white Lada taxi, the white Peugeot 504 service taxi, the tuk-tuk, and
    the rooftop satellite dishes
  * Nairobi's flat-topped acacia, Johannesburg's jacaranda (the Lagos tree in purple bloom)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1] / "terrakiln" / "stylepacks"
LAGOS = ROOT / "lagos" / "props"


def srgb(hexcol):
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


def paint(name, hexcol, metal=0.0, rough=0.5, alpha=1.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*srgb(hexcol), 1)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    if alpha < 1:
        bs.inputs["Alpha"].default_value = alpha
        m.surface_render_method = "BLENDED"
    return m


def set_mat(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def join(objs):
    for o in bpy.data.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    mw = ob.matrix_world.copy()
    ob.parent = None
    ob.matrix_world = mw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.data.objects):
        if o is not ob:
            bpy.data.objects.remove(o, do_unlink=True)
    return ob


def bounds(ob):
    vs = [v.co for v in ob.data.vertices]
    return (Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs))),
            Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs))))


def xform(ob, m):
    ob.data.transform(m)
    ob.data.update()


def decimate(ob, faces):
    n = len(ob.data.polygons)
    if n <= faces:
        return
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new("dec", "DECIMATE")
    mod.ratio = faces / n
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier="dec")


def vehicle(ob, length, rotz=0.0):
    """Front to +X (rotz turns the source first), real length, centred, wheels on z=0."""
    if rotz:
        xform(ob, Matrix.Rotation(math.radians(rotz), 4, "Z"))
    mn, mx = bounds(ob)
    d = mx - mn
    if d.y > d.x:   # long side along Y: turn it onto X
        xform(ob, Matrix.Rotation(math.radians(90), 4, "Z"))
        mn, mx = bounds(ob)
        d = mx - mn
    k = length / d.x
    xform(ob, Matrix.Scale(k, 4))
    mn, mx = bounds(ob)
    xform(ob, Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))))


def upright(ob, height):
    mn, mx = bounds(ob)
    k = height / (mx.z - mn.z)
    xform(ob, Matrix.Scale(k, 4))
    mn, mx = bounds(ob)
    xform(ob, Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))))


def faces_to_mat(ob, mat, test):
    """Move the faces that pass test(centre, normal, bounds) to mat (a painted band, a corner)."""
    me = ob.data
    if mat.name not in [m.name for m in me.materials if m]:
        me.materials.append(mat)
    idx = [i for i, m in enumerate(me.materials) if m and m.name == mat.name][0]
    mn, mx = bounds(ob)
    for p in me.polygons:
        if test(p.center, p.normal, mn, mx, p.material_index):
            p.material_index = idx


def save(ob, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for o in bpy.data.objects:
        o.select_set(o is ob)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_apply=True, export_image_format="AUTO", export_yup=True)
    mn, mx = bounds(ob)
    print(f"saved {path.relative_to(ROOT)}: {len(ob.data.polygons)} faces, "
          f"{mx.x - mn.x:.2f} x {mx.y - mn.y:.2f} x {mx.z - mn.z:.2f} m")


# ------------------------------------------------------------------ the HiAce minibus
HIACE = "bb0b919780374dc2b190af711e3201d7"


def hiace(src, body_hex, band_hex=None):
    """Body paint per city; glass, tyres, rims, trim and seals in their own finishes."""
    reset()
    obs = load(src / f"{HIACE}.glb")
    roles = {"Object_3": paint("hiace_body", body_hex, 0.35, 0.38), "Object_2": paint("hiace_glass", "#1e262b", 0.2, 0.05),
             "Object_7": paint("tyre", "#1b1b1b", 0.0, 0.85), "Object_5": paint("rim", "#b9bcbf", 0.8, 0.35),
             "Object_6": paint("trim", "#2b2b2b", 0.1, 0.6), "Object_8": paint("seal", "#121212", 0.0, 0.7),
             "Object_9": paint("chrome", "#c8c8c8", 0.9, 0.2), "Object_4": paint("grille", "#3a3a3a", 0.4, 0.5)}
    for o in obs:
        base = o.name.split(".")[0]
        set_mat(o, roles.get(base, roles["Object_6"]))
    ob = join(obs)
    decimate(ob, 32000)
    vehicle(ob, 4.69)
    if band_hex:
        # Kenya's matatu band: a yellow stripe along both sides and round the back, below the windows
        band = paint("band", band_hex, 0.3, 0.4)
        body = [i for i, m in enumerate(ob.data.materials) if m and m.name.startswith("hiace_body")][0]
        faces_to_mat(ob, band, lambda c, n, mn, mx, mi: mi == body and
                     0.43 < (c.z - mn.z) / (mx.z - mn.z) < 0.52 and abs(n.z) < 0.5 and n.x < 0.45)
    return ob


# ------------------------------------------------------------------ Lagos vehicles repainted
def repaint_lagos(file, colours):
    """colours: material name -> hex, the rest stays as the Lagos model has it."""
    reset()
    obs = load(LAGOS / file)
    ob = join(obs)
    for i, m in enumerate(ob.data.materials):
        if m and m.name.split(".")[0] in colours:
            nm = m.copy()
            bs = nm.node_tree.nodes.get("Principled BSDF")
            for l in list(bs.inputs["Base Color"].links):
                nm.node_tree.links.remove(l)
            bs.inputs["Base Color"].default_value = (*srgb(colours[m.name.split(".")[0]]), 1)
            ob.data.materials[i] = nm
    return ob


def accra_taxi(file, body_mat, body_hex):
    """Any body colour, with the front and rear corners painted yellow as every Accra taxi has."""
    ob = repaint_lagos(file, {body_mat: body_hex})
    body = [i for i, m in enumerate(ob.data.materials) if m and m.name.startswith(body_mat)]
    yellow = paint("taxi_yellow", "#f0b400", 0.3, 0.35)
    faces_to_mat(ob, yellow, lambda c, n, mn, mx, mi: mi in body and abs(c.x - (mn.x + mx.x) / 2) > 0.31 * (mx.x - mn.x)
                 and n.z < 0.55)
    return ob


# ------------------------------------------------------------------ Cairo
LADA = "95d34f63b5b14e2197fd41383776e031"
P504 = "71831821ad8a4884b78b5996e6039fc5"
TUKTUK = "916b76665fb9458cac7473bd446cdd98"
DISH = "929f056abe02416da19d7b1aa805d235"


def cairo_taxi(src):
    """The old Cairo taxi: a Lada-shaped saloon in black with white doors."""
    reset()
    obs = load(src / f"{LADA}.glb")
    black, white = paint("taxi_black", "#111111", 0.3, 0.35), paint("taxi_white", "#ecebe6", 0.3, 0.35)
    glass, tyre = paint("glass", "#20272b", 0.2, 0.05), paint("tyre", "#1b1b1b", 0.0, 0.85)
    keep = []
    for o in obs:
        base = o.name.split(".")[0]
        if base == "Icosphere":
            continue   # a stray sphere in the source
        set_mat(o, glass if base == "Object_8" else black if base == "Object_7" else tyre)
        keep.append(o)
    for o in obs:
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    ob = join(keep)
    vehicle(ob, 4.07)
    faces_to_mat(ob, white, lambda c, n, mn, mx, mi: ob.data.materials[mi].name.startswith("taxi_black") and
                 abs(n.y) > 0.75 and abs(c.x) < 0.24 * (mx.x - mn.x) and
                 0.22 < (c.z - mn.z) / (mx.z - mn.z) < 0.62)
    return ob


def service_taxi(src):
    """The Peugeot 504 estate that carries seven passengers between Cairo's districts, in white."""
    reset()
    obs = load(src / f"{P504}.glb")
    ob = join(obs)
    for i, m in enumerate(ob.data.materials):
        bs = m.node_tree.nodes.get("Principled BSDF") if m and m.node_tree else None
        if bs is None:
            continue
        c = bs.inputs["Base Color"].default_value
        if any(w in m.name.lower() for w in ("glass", "mirror", "light", "wheel", "plastic")):
            continue
        if c[2] > 0.15 and c[2] > c[0] * 1.6:   # the source's blue body paint
            ob.data.materials[i] = paint("service_white", "#efeee9", 0.3, 0.35)
    vehicle(ob, 4.80)
    return ob


def tuktuk(src):
    """Cairo's three-wheeler: maroon body, dark trim, the source's lettering and roof sign taken off."""
    reset()
    obs = load(src / f"{TUKTUK}.glb")
    drop = [o for o in obs if o.name.startswith(("typeMesh", "pCube25", "Cube"))]
    for o in drop:
        bpy.data.objects.remove(o, do_unlink=True)
    obs = [o for o in obs if o not in drop]
    maroon, dark = paint("tuk_maroon", "#7c1f24", 0.3, 0.4), paint("tuk_dark", "#2a2a2a", 0.2, 0.6)
    for o in obs:
        for i, m in enumerate(o.data.materials):
            nm = (m.name if m else "").split(".")[0]
            if nm.startswith("Blue"):
                o.data.materials[i] = maroon
            elif nm.startswith("Pink"):
                o.data.materials[i] = dark
    ob = join(obs)
    decimate(ob, 30000)
    vehicle(ob, 2.65, rotz=180)
    return ob


def dish(src):
    """The dish's own axis (its thinnest direction) turned to look up 40 degrees over +X."""
    import numpy as np
    reset()
    ob = join(load(src / f"{DISH}.glb"))
    v = np.array([vv.co[:] for vv in ob.data.vertices])
    c = v - v.mean(0)
    w, vecs = np.linalg.eigh(c.T @ c)
    axis = Vector(vecs[:, 0])
    # the concave side faces where the rim is: the rim sits forward of the dish's middle
    far = c[np.argsort(np.abs(c @ vecs[:, 0]))[-50:]]
    if (far @ vecs[:, 0]).mean() < 0:
        axis = -axis
    want = Vector((math.cos(math.radians(40)), 0, math.sin(math.radians(40))))
    xform(ob, axis.rotation_difference(want).to_matrix().to_4x4())
    upright(ob, 0.95)
    return ob


# ------------------------------------------------------------------ trees
ACACIA = "bb14c2bb679b4d0bb1c578a27e2ddabf"


def acacia(src):
    reset()
    ob = join(load(src / f"{ACACIA}.glb"))
    upright(ob, 7.5)
    return ob


def jacaranda():
    """The Lagos broad tree with its leaves in jacaranda bloom (Johannesburg in October): the leaf
    picture's own shading kept, its colour turned to lavender, written into a new picture."""
    import numpy as np
    reset()
    ob = join(load(LAGOS / "tree_a.glb"))
    for m in ob.data.materials:
        if not (m and "leaves" in m.name):
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and "diff" in n.image.name:
                img = n.image
                px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
                lum = px[:, :3] @ np.array([0.3, 0.55, 0.15], np.float32)
                lum = lum / max(float(np.percentile(lum[px[:, 3] > 0.5], 90)), 1e-3)
                bloom = np.array(srgb("#9d7fd8"), np.float32)
                deep = np.array(srgb("#5b3f9a"), np.float32)
                t = np.clip(lum, 0, 1.2)[:, None]
                px[:, :3] = deep * (1 - np.clip(t, 0, 1)) + bloom * np.clip(t, 0, 1.2)
                new = bpy.data.images.new("jacaranda_leaves_diff", img.size[0], img.size[1], alpha=True)
                new.pixels = px.ravel().tolist()
                new.file_format = "PNG"
                new.pack()
                n.image = new
    return ob


def build(src: Path, only=None):
    jobs = {
        "johannesburg/minibus_taxi.glb": lambda: hiace(src, "#f1f1ed"),
        "johannesburg/minibus_taxi_cream.glb": lambda: hiace(src, "#e9e1cc"),
        "east_africa/tree_jacaranda.glb": jacaranda,
        "nairobi/matatu_hiace.glb": lambda: hiace(src, "#f1f1ed", band_hex="#f2c200"),
        "nairobi/matatu_crafter.glb": lambda: repaint_lagos("danfo_crafter.glb", {"ce9a90a": "#f1f1ed", "danfo_stripe": "#f2c200"}),
        "nairobi/acacia.glb": lambda: acacia(src),
        "accra/trotro_cream.glb": lambda: hiace(src, "#ddd3b6"),
        "accra/trotro_blue.glb": lambda: hiace(src, "#8fa9bd"),
        "accra/trotro_green.glb": lambda: hiace(src, "#7f9c7a"),
        "accra/trotro_crafter.glb": lambda: repaint_lagos("bus_crafter.glb", {"Car_Paint": "#e2dccb"}),
        "accra/taxi_accra_red.glb": lambda: accra_taxi("car_corolla_red.glb", "e180body", "#8e1c1c"),
        "accra/taxi_accra_blue.glb": lambda: accra_taxi("car_corolla_red.glb", "e180body", "#24416b"),
        "accra/taxi_accra_grey.glb": lambda: accra_taxi("car_corolla_red.glb", "e180body", "#8d9196"),
        "cairo/taxi_cairo.glb": lambda: cairo_taxi(src),
        "cairo/service_taxi.glb": lambda: service_taxi(src),
        "cairo/tuktuk.glb": lambda: tuktuk(src),
        "cairo/sat_dish.glb": lambda: dish(src),
    }
    for rel, fn in jobs.items():
        if only and Path(rel).stem not in only:
            continue
        ob = fn()
        save(ob, ROOT / rel.split("/")[0] / "props" / rel.split("/")[1])


def sheet(files, out):
    """Each prop from the front (+X) and three-quarter, for a look before it ships."""
    import numpy as np
    from PIL import Image
    tiles = []
    for f in files:
        for view in ("front", "three"):
            reset()
            ob = join(load(f))
            mn, mx = bounds(ob)
            size = max(mx - mn)
            ctr = (mn + mx) / 2
            sc = bpy.context.scene
            sc.render.engine = "CYCLES"
            sc.cycles.samples = 12
            sc.render.resolution_x, sc.render.resolution_y = 360, 270
            w = bpy.data.worlds.new("w"); sc.world = w; w.color = (0.75, 0.78, 0.82)
            sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN")); sc.collection.objects.link(sun)
            sun.data.energy = 3.5; sun.rotation_euler = (0.7, 0.2, 0.9)
            cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
            off = Vector((size * 1.6, 0, size * 0.35)) if view == "front" else Vector((size * 1.1, -size * 1.2, size * 0.6))
            cam.location = ctr + off
            cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
            p = Path(f"/tmp/sheet_{Path(f).stem}_{view}.png")
            sc.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            tiles.append((Path(f).stem, p))
    cols = 4
    im = Image.new("RGB", (360 * cols, 270 * ((len(tiles) + cols - 1) // cols)), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    for i, (name, p) in enumerate(tiles):
        x, y = (i % cols) * 360, (i // cols) * 270
        im.paste(Image.open(p).convert("RGB"), (x, y))
        d.text((x + 6, y + 6), name, fill=(180, 0, 0))
    im.save(out, quality=85)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--objaverse", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--check")
    a = ap.parse_args(argv)
    build(Path(a.objaverse), a.only)
    if a.check:
        files = sorted(p for c in ("accra", "nairobi", "johannesburg", "cairo", "east_africa")
                       for p in (ROOT / c / "props").glob("*.glb")
                       if not a.only or p.stem in a.only)
        sheet([str(f) for f in files], a.check)
