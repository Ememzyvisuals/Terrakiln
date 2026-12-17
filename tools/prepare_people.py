"""Street people from the free Microsoft Rocketbox avatars (MIT), posed with its own mocap.

Each avatar is imported with its rig, given a frame of one of Rocketbox's motion-captured idle
clips (breathing, holding a bag, on the phone), the pose is baked into the mesh, the rig is
dropped, and the model is decimated and saved as a small GLB facing -y with its feet at the
origin, the form terrakiln/people.py expects in ~/.terrakiln/people/.

    python tools/prepare_people.py --src <microsoft-rocketbox checkout> --out ~/.terrakiln/people
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

AV = "Assets/Avatars"
AN = "Assets/Animations/all_animations_max_motextr_static"
# out name: (avatar folder, clip, frame fraction, height m)
PEOPLE = {
    "person_rb_m04": ("Adults/Male_Adult_04", "m_idle_breathe_01", 0.3, 1.76),
    "person_rb_m12": ("Adults/Male_Adult_12", "m_cell_phone_talk_01", 0.4, 1.78),
    "person_rb_m18": ("Adults/Male_Adult_18", "m_hold_bag_idle", 0.5, 1.74),
    "person_rb_f22": ("Adults/Female_Party_02", "f_idle_breathe_01", 0.5, 1.66),
    "person_rb_bf01": ("Professions/Business_Female_01", "f_cell_phone_textmessage", 0.5, 1.66),
    "person_rb_bm05": ("Professions/Business_Male_05", "m_idle_breathe_02" if False else "m_idle_breathe_01", 0.7, 1.80),
    "person_rb_cm03": ("Professions/Construction_Male_03", "m_hold_bag_idle", 0.2, 1.77),
    "person_rb_wm01": ("Professions/Wood_Male_01", "m_cell_phone_talk_01", 0.7, 1.75),
}
# avatars whose scanned skin is lighter than the place's people: skin pixels are taken to this
# tone (linear RGB), keeping their shading and detail
SKIN = {"person_rb_f22": (0.21, 0.105, 0.062), "person_rb_wm01": (0.22, 0.11, 0.065)}


def deepen_skin(img, tone):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    mx, mn = px[:, :3].max(1), px[:, :3].min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    skin = (r >= g) & (g >= b * 0.92) & (sat > 0.12) & (sat < 0.72) & (mx > 0.06) & ((r - g) > (g - b) * 0.45)
    lum = px[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ref = np.median(lum[skin]) if skin.any() else 1.0
    k = (np.clip(lum / max(ref, 1e-4), 0.45, 1.6) ** 1.25)[:, None]
    px[skin, :3] = (np.array(tone, np.float32)[None, :] * k[skin])
    img.pixels.foreach_set(px.ravel())
    img.update()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def imp(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False, ignore_leaf_bones=True)
    return [o for o in bpy.data.objects if o not in before]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tris", type=int, default=9000)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, (folder, clip, frac, height) in PEOPLE.items():
        reset()
        stem = folder.split("/")[-1]
        objs = imp(src / AV / folder / "Export" / f"{stem}.fbx")
        arm = next(o for o in objs if o.type == "ARMATURE")
        meshes = [o for o in objs if o.type == "MESH"]
        tex = src / AV / folder / "Textures"
        for img in list(bpy.data.images):
            f = tex / Path(img.filepath).name
            if f.exists():
                img.filepath = str(f)
                img.reload()
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            for nd in list(mat.node_tree.nodes):
                if nd.type == "TEX_IMAGE" and (nd.image is None or not Path(bpy.path.abspath(nd.image.filepath)).exists()):
                    mat.node_tree.nodes.remove(nd)
            for nd in list(mat.node_tree.nodes):
                if nd.type == "NORMAL_MAP" and not nd.inputs["Color"].is_linked:
                    mat.node_tree.nodes.remove(nd)
        anim = imp(src / AN / f"{clip}.max.fbx")
        aarm = next(o for o in anim if o.type == "ARMATURE")
        act = aarm.animation_data.action
        f0, f1 = act.frame_range
        bpy.context.scene.frame_set(int(f0 + (f1 - f0) * frac))
        aarm.matrix_world = arm.matrix_world.copy()
        # the clips were captured on a skeleton whose rest pose differs from the avatar's T-pose,
        # so the pose is carried over bone by bone in world space, not as local rotations
        names = {b.name for b in aarm.pose.bones}
        for pbn in arm.pose.bones:
            if pbn.name in names and pbn.parent is not None:
                c = pbn.constraints.new("COPY_ROTATION")
                c.target, c.subtarget = aarm, pbn.name
        bpy.context.view_layer.update()
        bpy.context.view_layer.update()
        # bake the pose into each mesh, then join
        for m in meshes:
            bpy.context.view_layer.objects.active = m
            for mod in list(m.modifiers):
                if mod.type == "ARMATURE":
                    bpy.ops.object.modifier_apply(modifier=mod.name)
            m.data.transform(m.matrix_world)
            m.parent = None
            m.matrix_world = Matrix.Identity(4)
        # facing: toes ahead of the feet
        pb = arm.pose.bones
        foot = arm.matrix_world @ pb["Bip01 L Foot"].head
        toe = arm.matrix_world @ pb["Bip01 L Foot"].tail
        fwd = Vector((toe.x - foot.x, toe.y - foot.y, 0)).normalized()
        bpy.data.objects.remove(arm, do_unlink=True)
        for o in anim:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active
        me = ob.data
        # turn so it faces -y
        ang = math.atan2(fwd.y, fwd.x) - (-math.pi / 2)
        me.transform(Matrix.Rotation(-ang, 4, "Z"))
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        lo, hi = v.min(0), v.max(0)
        s = height / float(hi[2] - lo[2])
        c = (lo + hi) / 2
        v = (v - np.array([c[0], c[1], lo[2]])) * s
        me.vertices.foreach_set("co", v.ravel())
        me.update()
        n = sum(len(p.vertices) - 2 for p in me.polygons)
        if n > a.tris:
            mod = ob.modifiers.new("dec", "DECIMATE")
            mod.ratio = a.tris / n
            bpy.ops.object.modifier_apply(modifier="dec")
        for mat in me.materials:  # hair and lashes cut out by alpha, everything matte like cloth and skin
            if not mat or not mat.use_nodes:
                continue
            b = mat.node_tree.nodes.get("Principled BSDF")
            if b:
                b.inputs["Roughness"].default_value = 0.75
                for l in list(b.inputs["Specular IOR Level"].links if "Specular IOR Level" in b.inputs else []):
                    mat.node_tree.links.remove(l)
            if b and b.inputs["Alpha"].is_linked:
                mat.surface_render_method = "DITHERED"
        for img in bpy.data.images:
            if name in SKIN and any(k in img.filepath for k in ("head_color", "body_color")):
                deepen_skin(img, SKIN[name])
            if img.size[0] > 1024:
                img.scale(1024, 1024)
        bpy.ops.export_scene.gltf(filepath=str(out / f"{name}.glb"), export_format="GLB",
                                  export_image_format="JPEG", export_jpeg_quality=85, export_animations=False)
        print("wrote", name, sum(len(p.vertices) - 2 for p in me.polygons), "tris", "dims", np.round(hi - lo, 2), "fwd", fwd)


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
