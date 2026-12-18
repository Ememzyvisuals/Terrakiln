"""Landmark towers from downloaded models: cleaned in Blender and saved next to their templates.

Run with Blender's Python (bpy as a module works too):
    python3 tools/prepare_landmark_models.py --objaverse DIR

Each model is joined, cut to a budget, stood upright at its real height with its origin at the
bottom centre and its front along +X. Glass that the street rules light at night gets curtain-wall
UVs (u counts 1.5 m bays round the tower, v counts floors) and a material named curtain_<tint>_<n>,
which the scene builder swaps for its own curtain glass: mullions by day, lit offices at night.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
import bmesh  # noqa: E402  (after bpy: the bpy module brings bmesh with it)
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_region_props import bounds, find, load, reset  # noqa: E402

LM = Path(__file__).resolve().parents[1] / "terrakiln" / "landmarks"

# uid -> (folder, file, real height m, budget, {mesh: role}); role is curtain_<tint>_<lit 1-4>,
# "skin" (the clear outer glass of a double skin), or a hex colour
MODELS = {
    "e24fd5a66bbb4faaa7a8e26d3e7478fa": ("shanghai", "shanghai_tower.glb", 632.0, 90000, {
        "Object_2": "skin", "Object_5": "curtain_silver_1", "Object_8": "curtain_silver_1",
        "Object_3": "#8a8f94", "Object_4": "#c9ccd0", "Object_6": "#c9ccd0", "Object_7": "#c9ccd0"}),
    "ce4389da68b54732b216fc04f765d4db": ("shanghai", "shanghai_world_financial_center.glb", 492.0, 12000, {
        "Object_2": "#b9c0c7", "Object_3": "curtain_blue_1"}),
}


def lin(h):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))


def material(role):
    m = bpy.data.materials.new(role if role.startswith("curtain_") else f"lm_{role.strip('#')}")
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    if role == "skin":
        m.name = "lm_skin_glass"
        bs.inputs["Base Color"].default_value = (0.55, 0.62, 0.68, 1)
        bs.inputs["Metallic"].default_value = 0.0
        bs.inputs["Roughness"].default_value = 0.04
        bs.inputs["Transmission Weight"].default_value = 0.85
        bs.inputs["IOR"].default_value = 1.45
    elif role.startswith("curtain_"):
        bs.inputs["Base Color"].default_value = (0.2, 0.3, 0.4, 1)   # stand-in; the scene builder swaps it
        bs.inputs["Roughness"].default_value = 0.05
    else:
        bs.inputs["Base Color"].default_value = (*lin(role), 1)
        bs.inputs["Metallic"].default_value = 0.5
        bs.inputs["Roughness"].default_value = 0.4
    return m


def curtain_uvs(ob, fh=4.2):
    """Cylindrical UVs round the tower's axis: u in 1.5 m bays along the girth, v in floors."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    uv = bm.loops.layers.uv.verify()
    zmin = min(v.co.z for v in bm.verts)
    for f in bm.faces:
        us = []
        for lp in f.loops:
            co = lp.vert.co
            r = math.hypot(co.x, co.y)
            a = math.atan2(co.y, co.x)
            us.append((a, r, co.z))
        # a face across the seam: keep its angles together
        amin = min(a for a, _, _ in us)
        for k, lp in enumerate(f.loops):
            a, r, z = us[k]
            if a - amin > math.pi:
                a -= 2 * math.pi
            lp[uv].uv = (a * max(r, 1.0) / 1.5, (z - zmin) / fh)
    bm.to_mesh(ob.data)
    bm.free()


def prepare(folder, uid):
    sub, name, height, budget, roles = MODELS[uid]
    reset()
    objs = load(find(folder, uid))
    for o in objs:
        o.data.name = o.name
    bpy.context.view_layer.update()
    # real height, origin at the bottom centre of the whole model
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)])
    mx = Vector([max(p[i] for p in pts) for i in range(3)])
    k = height / (mx.z - mn.z)
    to = Matrix.Scale(k, 4) @ Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z)))
    mats = {}
    for o in objs:
        o.data.transform(to @ o.matrix_world)
        o.matrix_world = Matrix.Identity(4)
        o.parent = None
        role = roles.get(o.name, "#9aa0a6")
        if role not in mats:
            mats[role] = material(role)
        o.data.materials.clear()
        o.data.materials.append(mats[role])
        if role.startswith("curtain_"):
            curtain_uvs(o)
    for o in list(bpy.data.objects):
        if o not in objs:
            bpy.data.objects.remove(o, do_unlink=True)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    if tris > budget:
        m = ob.modifiers.new("dec", "DECIMATE")
        m.ratio = budget / tris
        bpy.ops.object.modifier_apply(modifier=m.name)
    out = LM / sub / name
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(out), use_selection=True, export_format="GLB", export_apply=True)
    mn, mx = bounds(ob)
    print("saved", out.name, [round(v, 1) for v in (mx - mn)], len(ob.data.polygons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objaverse", required=True)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    for uid in MODELS:
        prepare(a.objaverse, uid)


if __name__ == "__main__":
    main()
