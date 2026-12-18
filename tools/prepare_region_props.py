"""Region props for the non-Lagos style packs, refined in Blender from downloaded models.

Run with Blender's Python (bpy as a module works too):
    python3 tools/prepare_region_props.py --objaverse DIR --polyhaven DIR

--objaverse DIR holds the Objaverse GLBs named <uid>.glb (any sub-folder), --polyhaven DIR the
Poly Haven glTF folders (fire_hydrant/, modular_fire_escape/). Every model is cleaned the same
way: meshes joined, transforms applied, scaled to a real size, stood on z=0 and turned to the
convention the builder uses (a kerb prop's +X faces the road, a wall kit's +X faces out).
"""
import argparse
import glob
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1] / "terrakiln" / "stylepacks"

# uid -> (pack, file, kind, target size, colour)
OBJAVERSE = {
    "98041e31c4ad4cecbd70eb7c1fd6ffb5": ("nyc", "streetlight_nyc.glb", "lamp", 8.5, "#2b2f2e"),
    "b1707caba97c422db9d344695c621b46": ("gulf", "streetlight_gulf.glb", "lamp_twin", 10.0, "#c9ccd0"),
    "78339c366835415fbc58032e99268590": ("uk_oldtown", "streetlight_uk.glb", "lamp", 5.4, "#17191a"),
    "c5ee84d7f319449b9dba1495d701df11": ("nyc", "water_tower_nyc.glb", "upright", 6.8, None),
    # Gulf palms: two date palms and a fan palm, the trees that line Dubai's roads
    "b9922dd105ee4536b9ca983c26f58e66": ("gulf", "date_palm_b.glb", "palm", 6.5, None),
    "e8c0ea53410947b0b7f20d33702f4098": ("gulf", "fan_palm.glb", "upright", 11.0, None),
}
CAB_UID = "3fde813eb7544f06a1a1ac0a944347eb"   # its roof sign goes on the yellow Camry


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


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
    ob.matrix_world = mw  # keep the import's Y-up turn and any parent transforms
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # drop empties and stray objects left from the import
    for o in list(bpy.data.objects):
        if o is not ob:
            bpy.data.objects.remove(o, do_unlink=True)
    return ob


def bounds(ob):
    vs = [v.co for v in ob.data.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    return mn, mx


def xform(ob, m):
    ob.data.transform(m)
    ob.data.update()


def up_is_z(ob):
    """Some Objaverse models come in Y-up even after glTF import: stand them up."""
    mn, mx = bounds(ob)
    d = mx - mn
    if d.y > d.z * 1.6 and d.y > d.x * 1.6:
        xform(ob, Matrix.Rotation(math.radians(90), 4, "X"))


def stand(ob, height=None, length=None):
    mn, mx = bounds(ob)
    d = mx - mn
    k = height / d.z if height else length / max(d.x, d.y)
    xform(ob, Matrix.Scale(k, 4))
    mn, mx = bounds(ob)
    xform(ob, Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))))


def pole_to_origin_arm_to_x(ob):
    """Street lamp: the pole foot goes to the origin and the arm reaches along +X (over the road)."""
    mn, mx = bounds(ob)
    h = mx.z - mn.z
    foot = [v.co for v in ob.data.vertices if v.co.z < mn.z + 0.08 * h]
    c = sum((Vector((v.x, v.y, 0)) for v in foot), Vector()) / max(len(foot), 1)
    xform(ob, Matrix.Translation(Vector((-c.x, -c.y, -mn.z))))
    top = [v.co for v in ob.data.vertices if v.co.z > 0.6 * h]
    t = sum((Vector((v.x, v.y, 0)) for v in top), Vector()) / max(len(top), 1)
    if t.length > 0.15:  # an arm on one side: turn it to +X
        xform(ob, Matrix.Rotation(-math.atan2(t.y, t.x), 4, "Z"))


def recolour(ob, hexcol):
    if not hexcol:
        return
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        bs = m.node_tree.nodes.get("Principled BSDF")
        if not bs:
            continue
        name = m.name.lower()
        if any(w in name for w in ("glass", "light", "lamp", "bulb", "emis")):
            continue  # keep the lantern glass
        for l in list(bs.inputs["Base Color"].links):
            m.node_tree.links.remove(l)
        bs.inputs["Base Color"].default_value = (*lin, 1)
        bs.inputs["Metallic"].default_value = 0.6
        bs.inputs["Roughness"].default_value = 0.45


def palm_colours(ob):
    """A palm that came with no materials: bark below the crown, green fronds above."""
    if any(m for m in ob.data.materials):
        return
    import bmesh
    def mat(name, hexcol, rough):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
        lin = tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*lin, 1)
        m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = rough
        return m
    ob.data.materials.clear()
    ob.data.materials.append(mat("PalmBark", "#7a6650", 0.9))
    ob.data.materials.append(mat("PalmLeaf", "#5d7a3a", 0.7))
    mn, mx = bounds(ob)
    cut = mn.z + 0.62 * (mx.z - mn.z)
    for p in ob.data.polygons:
        z = sum((ob.data.vertices[v].co.z for v in p.vertices)) / len(p.vertices)
        # trunk: narrow, near the middle; fronds spread out wide or sit up in the crown
        cx = sum((ob.data.vertices[v].co.x for v in p.vertices)) / len(p.vertices)
        cy = sum((ob.data.vertices[v].co.y for v in p.vertices)) / len(p.vertices)
        wide = (cx * cx + cy * cy) ** 0.5 > 0.45
        p.material_index = 1 if (z > cut or wide) else 0


def lit_cards(ob):
    """Leaf cards that came unlit (emission) with their cut-outs baked black into a JPEG: rebuild
    each as a normal lit material, and cut the black away into an alpha mask."""
    import numpy as np
    for m in ob.data.materials:
        if not m or not m.node_tree:
            continue
        nt = m.node_tree
        if not any(n.type == "EMISSION" for n in nt.nodes):
            continue
        texn = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
        if texn is None:
            continue
        img = texn.image
        px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
        if img.file_format == "JPEG":
            lum = px[:, :3].max(axis=1)
            px[:, 3] = (lum > 0.08).astype(np.float32)
            new = bpy.data.images.new(img.name + "_cut", img.size[0], img.size[1], alpha=True)
            new.pixels = px.ravel().tolist()
            new.file_format = "PNG"
            new.pack()
            img = new
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = img
        nt.links.new(t.outputs["Color"], bs.inputs["Base Color"])
        nt.links.new(t.outputs["Alpha"], bs.inputs["Alpha"])
        bs.inputs["Roughness"].default_value = 0.75
        nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
        m.surface_render_method = "DITHERED"


TINTS = {"water_tower_nyc.glb": "#6f5846"}  # weathered cedar, not fresh pine


def tint(ob, hexcol):
    """Multiply the model's own texture by a colour, keeping the grain."""
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        nt = m.node_tree
        bs = nt.nodes.get("Principled BSDF")
        if not bs:
            continue
        links = list(bs.inputs["Base Color"].links)
        if not links:
            c = bs.inputs["Base Color"].default_value
            bs.inputs["Base Color"].default_value = (c[0] * lin[0] * 2, c[1] * lin[1] * 2, c[2] * lin[2] * 2, 1)
            continue
        src = links[0].from_socket
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*lin, 1)
        nt.links.new(src, mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bs.inputs["Base Color"])


def unlit_to_pbr(ob, rough=0.7, metal=0.0):
    """A scan exported unlit (emission) glows and takes no shadow in a lit street: rebuild each such
    material as a plain Principled surface reading the same photo."""
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        nt = m.node_tree
        if not any(n.type == "EMISSION" for n in nt.nodes):
            continue
        img = next((n.image for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
        for n in list(nt.nodes):
            if n.type not in ("TEX_IMAGE", "UVMAP", "TEX_COORD"):
                nt.nodes.remove(n)
        tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bs.inputs["Roughness"].default_value = rough
        bs.inputs["Metallic"].default_value = metal
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bs.outputs[0], out.inputs["Surface"])
        if tex and img:
            nt.links.new(tex.outputs["Color"], bs.inputs["Base Color"])


def repaint(ob, hexcol, keep=0.25):
    """Paint over the model's colour map: its light and shade stay, its hue becomes the paint, with
    a little of the old colour (rust, dirt) left showing. Written into the pixels, so any engine
    sees it (a shader tint does not always survive the glTF export)."""
    import numpy as np
    paint = np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    done = set()
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type != "TEX_IMAGE" or not n.image or n.image.name in done:
                continue
            if not any(l.to_socket.name == "Base Color" or l.to_node.type == "MIX" for l in n.outputs["Color"].links):
                continue
            img = n.image
            w, h = img.size
            px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
            lum = px[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            shade = np.clip(lum / max(float(lum.mean()), 1e-3), 0.3, 1.8)[..., None]
            px[..., :3] = paint * shade * (1 - keep) + px[..., :3] * keep
            img.pixels[:] = np.clip(px, 0, 1).ravel()
            img.pack()
            done.add(img.name)


def save(ob, pack, name):
    out = ROOT / pack / "props" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    for o in bpy.data.objects:
        o.select_set(o is ob)
    bpy.ops.export_scene.gltf(filepath=str(out), use_selection=True, export_format="GLB",
                              export_image_format="JPEG", export_jpeg_quality=85, export_apply=True)
    mn, mx = bounds(ob)
    print("saved", out.relative_to(ROOT), [round(v, 2) for v in (mx - mn)], len(ob.data.polygons))


def find(folder, uid):
    hits = glob.glob(os.path.join(folder, "**", uid + ".glb"), recursive=True)
    return hits[0] if hits else None


def objaverse_props(folder):
    for uid, (pack, name, kind, size, col) in OBJAVERSE.items():
        f = find(folder, uid)
        if not f:
            print("missing", uid)
            continue
        reset()
        ob = join(load(f))
        up_is_z(ob)
        stand(ob, height=size)
        if kind.startswith("lamp"):
            pole_to_origin_arm_to_x(ob)
        if kind == "lamp_twin":  # arms both ways: one over the road, one over the pavement
            mn, mx = bounds(ob)
            if mx.y - mn.y > mx.x - mn.x:
                xform(ob, Matrix.Rotation(math.radians(90), 4, "Z"))
        recolour(ob, col)
        if kind == "palm":
            lit_cards(ob)
            palm_colours(ob)
        if name in TINTS:
            tint(ob, TINTS[name])
        save(ob, pack, name)


def nyc_taxi(folder):
    """New York cab: the pack's yellow Camry plus the roof light from a downloaded cab."""
    f = find(folder, CAB_UID)
    reset()
    cab = join(load(f))
    mn, mx = bounds(cab)
    if mx.y - mn.y > mx.x - mn.x:  # long side along X, like the pack's cars
        xform(cab, Matrix.Rotation(math.radians(90), 4, "Z"))
    stand(cab, length=4.9)
    mn, mx = bounds(cab)
    h = mx.z - mn.z
    # keep only the roof light: everything in the top slice of the car
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(cab.data)
    # the light is the parts that sit wholly above the roof line, near the middle of the car
    bm.verts.ensure_lookup_table()
    seen, comps = set(), []
    for v in bm.verts:
        if v.index in seen:
            continue
        comp, st = [], [v]
        seen.add(v.index)
        while st:
            x = st.pop()
            comp.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    st.append(y)
        comps.append(comp)
    # the sign is the part with the car's highest point, plus whatever sits right around it
    top = max(comps, key=lambda c: max(v.co.z for v in c))
    tx = sum(v.co.x for v in top) / len(top)
    ty = sum(v.co.y for v in top) / len(top)
    tz = min(v.co.z for v in top)
    drop = []
    for comp in comps:
        cx = sum(c.co.x for c in comp) / len(comp)
        cy = sum(c.co.y for c in comp) / len(comp)
        if comp is not top and (abs(cx - tx) > 0.35 or abs(cy - ty) > 0.35 or
                                min(c.co.z for c in comp) < tz - 0.12):
            drop.extend(comp)
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bm.to_mesh(cab.data)
    bm.free()
    cab.name = "roof_light"
    smn, smx = bounds(cab)
    camry = ROOT / "lagos" / "props" / "taxi_camry.glb"
    car = join_keep(load(camry), keep=cab)
    cmn, cmx = bounds(car)
    # the roof's highest point, over the middle of the car
    roof = [v.co for v in car.data.vertices if abs(v.co.y) < 0.3 and v.co.z > cmx.z - 0.05]
    rx = sum(v.x for v in roof) / max(len(roof), 1)
    xform(cab, Matrix.Translation(Vector((rx - (smn.x + smx.x) / 2, -(smn.y + smx.y) / 2, cmx.z - smn.z - 0.02))))
    for o in bpy.data.objects:
        o.select_set(o in (cab, car))
    bpy.context.view_layer.objects.active = car
    bpy.ops.object.join()
    save(bpy.context.view_layer.objects.active, "nyc", "taxi_nyc.glb")


def join_keep(objs, keep):
    """join() for a second model while another object stays in the scene."""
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
        if o not in (ob, keep):
            bpy.data.objects.remove(o, do_unlink=True)
    return ob


def hydrant(folder):
    reset()
    objs = [o for o in load(Path(folder) / "fire_hydrant" / "fire_hydrant.gltf") if "aged" not in o.name]
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o not in objs:
            bpy.data.objects.remove(o, do_unlink=True)
    ob = join(objs)
    stand(ob, height=0.78)
    dec = ob.modifiers.new("dec", "DECIMATE")
    dec.ratio = 0.15
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="dec")
    save(ob, "nyc", "fire_hydrant.glb")


def fire_escape(folder, floor_h=3.2):
    """One storey of a New York fire escape from the Poly Haven kit: a platform with its railing
    and the stair up to the next platform. Wall at x=0, the escape stands out along +X, z=0 is
    the platform deck; the builder stacks one per upper floor."""
    reset()
    objs = {o.name: o for o in load(Path(folder) / "modular_fire_escape" / "modular_fire_escape.gltf")}
    pick = {k: v for k, v in objs.items() if k.endswith(("platform_middle", "railing_middle", "stairs"))}
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o not in pick.values():
            bpy.data.objects.remove(o, do_unlink=True)
    for o in pick.values():
        o.parent = None
    bpy.ops.object.select_all(action="DESELECT")
    for o in pick.values():
        o.select_set(True)
    bpy.context.view_layer.objects.active = list(pick.values())[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    def ob(suffix):
        return next(v for k, v in pick.items() if k.endswith(suffix))
    plat, rail, stairs = ob("platform_middle"), ob("railing_middle"), ob("stairs")
    pmn, pmx = bounds(plat)
    deck = pmx.z
    # the wall side is where the brackets under the deck end
    low = [v.co for v in plat.data.vertices if v.co.z < pmn.z + 0.05]
    wall_y = sum(v.y for v in low) / max(len(low), 1)
    wall_side = pmx.y if wall_y > (pmn.y + pmx.y) / 2 else pmn.y
    rmn, _ = bounds(rail)
    xform(rail, Matrix.Translation(Vector((0, 0, deck - rmn.z))))
    smn, smx = bounds(stairs)
    xform(stairs, Matrix.Translation(Vector((0, 0, -smn.z))))
    xform(stairs, Matrix.Diagonal(Vector((1, 1, floor_h / (smx.z - smn.z), 1))))
    xform(stairs, Matrix.Translation(Vector((0, 0, deck))))
    for o in (plat, rail, stairs):
        xform(o, Matrix.Translation(Vector((-(pmn.x + pmx.x) / 2, -wall_side, -deck))))
        # out (away from the wall) becomes +X
        xform(o, Matrix.Rotation(math.radians(90 if wall_side > 0 else -90), 4, "Z"))
    for o in bpy.data.objects:
        o.select_set(o in (plat, rail, stairs))
    bpy.context.view_layer.objects.active = plat
    bpy.ops.object.join()
    unit = bpy.context.view_layer.objects.active
    save(unit, "nyc", "fire_escape_unit.glb")


def steel_gates(folder):
    """Lagos compound gate: a scanned two-leaf steel sheet gate with its wicket door (the solid
    Gbagada kind, not a see-through grille). Laid like iron_gate.glb: 2.92 m across along Y, 2.9 m
    tall, the sheet in the X=0 plane, foot at z=0. One stays rusted as scanned, one painted over."""
    f = find(folder, "658e2be775d74bc29e64f7336865013e")
    if not f:
        print("missing steel gate")
        return
    for name, col in (("steel_gate_rust.glb", None), ("steel_gate_paint.glb", "#5b6670")):
        reset()
        ob = join(load(f))
        up_is_z(ob)
        # turn the sheet so its thin side faces X: the widest spread of points in plan goes to Y
        xs = [v.co.x for v in ob.data.vertices]; ys = [v.co.y for v in ob.data.vertices]
        mx_, my_ = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx_) ** 2 for x in xs); syy = sum((y - my_) ** 2 for y in ys)
        sxy = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys))
        ang = 0.5 * math.atan2(2 * sxy, sxx - syy)  # main axis angle from X
        xform(ob, Matrix.Rotation(math.pi / 2 - ang, 4, "Z"))
        mn, mx = bounds(ob)
        d = mx - mn
        xform(ob, Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))))
        xform(ob, Matrix.Diagonal(Vector((1.0, 2.92 / d.y, 2.9 / d.z, 1))))
        # the scan is 46k faces; a street holds dozens of gates, so thin it to about 7k
        dec = ob.modifiers.new("dec", "DECIMATE"); dec.ratio = 0.15
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="dec")
        unlit_to_pbr(ob)
        if col:
            repaint(ob, col)
        save(ob, "lagos", name)


TEMPERATE_TREES = {  # Objaverse uid: (file, height m, clear trunk m). A straight-trunked street linden for
    # New York and old towns, limbed up so people walk under the crown as on a real kerb.
    "5d2541d5e24f424ca87f610955eebc9d": ("tree_linden.glb", 9.5, 3.4),
}


def limb_up(ob, clear):
    """Street trees are pruned: no leaves or side branches below head height."""
    import bmesh
    leafy = {i for i, m in enumerate(ob.data.materials) if m and "bark" not in m.name.lower()
             and "trunk" not in m.name.lower() and "wood" not in m.name.lower()}
    # the trunk's own axis: bark between knee and head height, by median so a stray low limb
    # does not pull it aside; the tree is centred on it
    bark = [v.co for p in ob.data.polygons if p.material_index not in leafy for v in
            (ob.data.vertices[i] for i in p.vertices) if 0.3 < v.co.z < 2.2]
    if bark:
        cx = sorted(v.x for v in bark)[len(bark) // 2]
        cy = sorted(v.y for v in bark)[len(bark) // 2]
        xform(ob, Matrix.Translation(Vector((-cx, -cy, 0))))
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    dead = []
    for f in bm.faces:
        c = f.calc_center_median()
        r = math.hypot(c.x, c.y)
        low = min(v.co.z for v in f.verts)
        if (f.material_index in leafy and low < clear) or (c.z < clear and r > 0.7):
            dead.append(f)
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def tone_images(ob, bark, mult):
    """Scale the photo of each bark (or leaf) material by an RGB factor, in the pixels themselves."""
    import numpy as np
    done = set()
    for m in ob.data.materials:
        if not m or not m.use_nodes:
            continue
        is_bark = any(k in m.name.lower() for k in ("bark", "trunk", "wood"))
        if is_bark != bark:
            continue
        for n in m.node_tree.nodes:
            img = getattr(n, "image", None)
            if n.type != "TEX_IMAGE" or not img or img.name in done or img.colorspace_settings.name == "Non-Color":
                continue
            px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
            px[:, :3] *= np.asarray(mult, dtype=np.float32)
            img.pixels[:] = np.clip(px, 0, 1).ravel()
            img.pack()
            done.add(img.name)


def temperate_trees(folder):
    for uid, (name, h, clear) in TEMPERATE_TREES.items():
        f = find(folder, uid)
        if not f:
            print("missing", uid)
            continue
        reset()
        ob = join(load(f))
        up_is_z(ob)
        # trunk foot to the origin: centre on the lowest tenth, not the crown
        mn, mx = bounds(ob)
        stand(ob, height=h)
        mn, mx = bounds(ob)
        foot = [v.co for v in ob.data.vertices if v.co.z < mn.z + 0.06 * (mx.z - mn.z)]
        if foot:
            c = sum((Vector((v.x, v.y, 0)) for v in foot), Vector()) / len(foot)
            xform(ob, Matrix.Translation(Vector((-c.x, -c.y, 0))))
        limb_up(ob, clear)
        unlit_to_pbr(ob, rough=0.8)
        tone_images(ob, True, (0.52, 0.48, 0.44))    # pale bark to a linden's grey-brown
        tone_images(ob, False, (0.62, 0.74, 0.52))   # lime leaves to a summer street-tree green
        save(ob, "global", name)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--objaverse", required=True)
    ap.add_argument("--polyhaven", required=True)
    ap.add_argument("--only", default="", help="comma list: objaverse,taxi,hydrant,fire_escape,gates,trees")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    if only:
        for k, fn in (("objaverse", lambda: objaverse_props(a.objaverse)), ("taxi", lambda: nyc_taxi(a.objaverse)),
                      ("hydrant", lambda: hydrant(a.polyhaven)), ("fire_escape", lambda: fire_escape(a.polyhaven)),
                      ("gates", lambda: steel_gates(a.objaverse)), ("trees", lambda: temperate_trees(a.objaverse))):
            if k in only:
                fn()
        sys.exit(0)
    objaverse_props(a.objaverse)
    nyc_taxi(a.objaverse)
    hydrant(a.polyhaven)
    fire_escape(a.polyhaven)
    steel_gates(a.objaverse)
    temperate_trees(a.objaverse)
