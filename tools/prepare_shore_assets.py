"""Shore assets for every style pack: rock armour, mangrove roots, beach sand and mud.

Sources are CC0 scans from Poly Haven (rock_07, boulder_01, root_cluster_01 models;
coast_sand_01 and brown_mud_02 textures) at 1k. Download them into --src, then run with
Blender's Python:

    python tools/prepare_shore_assets.py --src /tmp/shore_src --out terrakiln/stylepacks/lagos
"""
from __future__ import annotations

import argparse
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

MODELS = {
    # out file: (source gltf, target size along longest side in m, triangle budget)
    "rock_a.glb": ("rock_07/rock_07.gltf", 1.3, 1600),
    "rock_b.glb": ("boulder_01/boulder_01.gltf", 1.6, 1800),
    "mangrove_roots.glb": ("root_cluster_01/root_cluster_01.gltf", 2.6, 4000),
}
TEXTURES = {"sand": "coast_sand_01", "mud": "brown_mud_02"}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def one_mesh():
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.context.view_layer.update()
    for o in ms:
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world = o.matrix_world.Identity(4)
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in ms:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1:
        bpy.ops.object.join()
    return ms[0]


def fit(ob, size, tris):
    me = ob.data
    n = sum(len(p.vertices) - 2 for p in me.polygons)
    if n > tris:
        mod = ob.modifiers.new("dec", "DECIMATE")
        mod.ratio = tris / n
        bpy.ops.object.modifier_apply(modifier="dec")
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    s = size / float(max(hi[0] - lo[0], hi[1] - lo[1]))
    c = (lo + hi) / 2
    v = (v - np.array([c[0], c[1], lo[2]])) * s
    me.vertices.foreach_set("co", v.ravel())
    me.update()
    for img in bpy.data.images:  # 1k scans are more than a rock in the distance needs
        if img.size[0] > 512:
            img.scale(512, 512)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    for name, (gl, size, tris) in MODELS.items():
        reset()
        bpy.ops.import_scene.gltf(filepath=str(src / gl))
        ob = one_mesh()
        fit(ob, size, tris)
        bpy.ops.export_scene.gltf(filepath=str(out / "props" / name), export_format="GLB", use_selection=False,
                                  export_image_format="JPEG", export_jpeg_quality=82)
        print("wrote", name, sum(len(p.vertices) - 2 for p in ob.data.polygons), "tris")
    from PIL import Image
    for kind, ph in TEXTURES.items():
        for part, suf in (("diff", "color"), ("nor", "normal"), ("rough", "rough")):
            im = Image.open(src / f"{ph}_{part}.jpg").convert("RGB")
            im.save(out / "textures" / f"{kind}_{suf}.jpg", quality=86)
        print("wrote", kind, "textures")


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
