"""Boats, ships and trains for the moving parts of a place (river traffic, a metro on its viaduct).

Run with Blender's Python (bpy as a module works too):
    python3 tools/prepare_transport.py --objaverse DIR

DIR holds the Objaverse GLBs named <uid>.glb. Each model is cleaned in Blender: water planes and
stands that came with it are dropped, meshes joined, cut down to a game budget, turned so it
points along +X, scaled to the real length and set at its waterline (boats) or rails (trains).
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_region_props import bounds, find, join, reset, save, up_is_z, xform  # noqa: E402

# uid -> (file, kind, real length m, triangle budget, draft as a share of the height)
MODELS = {
    "1eed183d4d89465b906eef3cf407e227": ("boat_river_cruise.glb", "boat", 62.0, 30000, 0.10),
    "5566ea4f906347e7afcc864ab241628a": ("ferry.glb", "boat", 38.0, 30000, 0.12),
    "8b9df0c4e1af4f7f855ad5f4e8a223a5": ("boat_sightseeing.glb", "boat", 24.0, 20000, 0.14),
    "38cd0b9138c64c4fa5fb125c5f6796f6": ("yacht.glb", "boat", 21.0, 14000, 0.16),
    "6362d3e9b11e4396aaafa854c3aa6f06": ("container_ship.glb", "boat", 150.0, 40000, 0.18),
    "58b4495be6d14084ae6b8265ef082ed7": ("metro_car.glb", "train", 19.5, 24000, 0.0),
    # city buses for road traffic, wheels on the road
    "4ef3179268ee4de8bf12e9f4905bbde9": ("bus_city.glb", "bus", 12.0, 20000, 0.0),
    "050e8acd0bbc4da0902a8a874ef10fca": ("bus_japan.glb", "bus", 10.5, 16000, 0.0),
}
# models whose front came in facing -X after along_x (checked on a contact sheet)
TURN = set()


def load_clean(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    bpy.context.view_layer.update()

    def box(o):
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        mn = Vector([min(p[i] for p in pts) for i in range(3)])
        mx = Vector([max(p[i] for p in pts) for i in range(3)])
        return mx - mn
    sizes = {o: box(o) for o in objs}
    big = max(max(d) for d in sizes.values())
    keep = []
    for o, d in sizes.items():
        flat = sorted(d)
        # a sea, ground or display plane: broad, paper thin and as big as the whole model
        if flat[0] < 0.01 * flat[2] and flat[2] > 0.6 * big and len(o.data.polygons) < 600:
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        keep.append(o)
    return keep


def decimate(ob, budget):
    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    if tris <= budget:
        return
    bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("dec", "DECIMATE")
    m.ratio = budget / tris
    m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=m.name)


def along_x(ob):
    mn, mx = bounds(ob)
    d = mx - mn
    if d.z > d.x and d.z > d.y:      # came in lying on its end: the length is up
        xform(ob, Matrix.Rotation(math.radians(90), 4, "Y"))
        mn, mx = bounds(ob)
        d = mx - mn
    if d.y > d.x:
        xform(ob, Matrix.Rotation(math.radians(90), 4, "Z"))


def place(ob, length, draft):
    mn, mx = bounds(ob)
    k = length / (mx.x - mn.x)
    xform(ob, Matrix.Scale(k, 4))
    mn, mx = bounds(ob)
    h = mx.z - mn.z
    xform(ob, Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z - draft * h))))


def main(folder, only=()):
    for uid, (name, kind, length, budget, draft) in MODELS.items():
        if only and name not in only:
            continue
        f = find(folder, uid)
        if not f:
            print("missing", uid)
            continue
        reset()
        ob = join(load_clean(f))
        up_is_z(ob)
        along_x(ob)
        if kind == "train":
            mn, mx = bounds(ob)
            if (mx.y - mn.y) > 1.15 * (mx.z - mn.z):   # the car came in on its side, roof to -Y
                xform(ob, Matrix.Rotation(math.radians(-90), 4, "X"))
        if uid in TURN:
            xform(ob, Matrix.Rotation(math.pi, 4, "Z"))
        decimate(ob, budget)
        place(ob, length, draft)
        save(ob, "global", name)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--objaverse", required=True)
    ap.add_argument("--only", nargs="*", default=())
    a = ap.parse_args(argv)
    main(a.objaverse, a.only)
