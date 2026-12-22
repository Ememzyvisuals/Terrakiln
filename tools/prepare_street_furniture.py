"""Refine downloaded street furniture into pack props: benches, litter bins, bollards, traffic
signals, bus shelters and bicycle racks, placed where the map has them (see layout's mapped
street furniture).

Each model is joined into one mesh, turned so its front faces +X (a kerb prop's +X faces the road:
the sitter on a bench, the open side of a shelter, the lamps of a traffic signal facing the
traffic), scaled to its real size in metres, set with its origin at the bottom centre, thinned
when it is heavy, and written to terrakiln/stylepacks/lagos/props/ (the root of every pack chain,
so every pack has them).

    python3 tools/prepare_street_furniture.py <folder with the downloaded GLBs>

Sources (Objaverse, Sketchfab uploads): bench 01a5b644, litter bin 2b359b9b, bollard 1ccd0c76,
traffic signal 30f36147, bus shelter 977fe8fc, bicycle rack 597656d3.
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SRC = Path(sys.argv[-1])
OUT = Path(__file__).resolve().parents[1] / "terrakiln/stylepacks/lagos/props"

# name: (source uid, turn about Z in degrees so the front faces +X, size: ("height"|"length", metres))
ITEMS = {
    "bench": ("01a5b64427984632bb44242da3813bb1", 90, ("length", 1.8)),
    "litter_bin": ("2b359b9b474a421b9532dea5342bff25", 0, ("height", 1.0)),
    "bollard": ("1ccd0c761fc744a3a62e168044a9d2eb", 0, ("height", 0.95)),
    "traffic_signal": ("30f361478c8143fbb463dcf9b2a0cb61", 90, ("height", 3.6)),
    "bus_shelter": ("977fe8fc309548299cbc537f382e1a03", 0, ("height", 2.6)),
    "bike_rack": ("597656d383f94bca8fa098905a126ee1", 90, ("length", 1.6)),
}


def refine(name, uid, turn, size):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SRC / f"{uid}.glb"))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in bpy.data.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    for o in meshes:   # bake every parent and node transform into the mesh
        o.data = o.data.copy()
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world = Matrix.Identity(4)
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    for o in list(bpy.data.objects):
        if o != ob:
            bpy.data.objects.remove(o)
    me = ob.data
    me.transform(Matrix.Rotation(math.radians(turn), 4, "Z"))
    vs = [v.co for v in me.vertices]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    dims = hi - lo
    kind, metres = size
    k = metres / (dims.z if kind == "height" else max(dims.x, dims.y))
    me.transform(Matrix.Translation(Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z))))
    me.transform(Matrix.Scale(k, 4))
    ob.name = me.name = name
    if len(me.polygons) > 20000:   # games: keep street furniture light
        mod = ob.modifiers.new("thin", "DECIMATE")
        mod.ratio = 20000 / len(me.polygons)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(OUT / f"{name}.glb"), export_format="GLB", use_selection=True)
    print(name, [round(d * k, 2) for d in dims], len(me.polygons), "faces")


for n, (u, t, s) in ITEMS.items():
    refine(n, u, t, s)
