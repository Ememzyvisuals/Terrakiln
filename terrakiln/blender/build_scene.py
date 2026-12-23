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
from mathutils import Matrix, Vector

# material name -> (texture set in the pack or None, roughness, metallic, flat colour if no texture)
MATERIALS = {
    "plaster": ("plaster", 0.85, 0.0, None),
    "concrete": ("concrete", 0.9, 0.0, None),
    "paving": ("paving", 0.9, 0.0, None),  # sidewalks and paths: a region's own flags or pavers
    "roofdeck": ("roofdeck", 0.92, 0.0, None),
    "wall2": ("wall2", 0.85, 0.0, None),
    "wall3": ("wall3", 0.85, 0.0, None),
    "wall4": ("wall4", 0.85, 0.0, None),
    "ground": ("ground", 0.95, 0.0, None),
    "asphalt": ("asphalt", 0.9, 0.0, None),
    "shutter": ("shutter", 0.55, 0.6, None),
    "louvre": ("shutter", 0.35, 0.3, None),
    "zinc_galv": ("zinc_galv", 0.5, 0.7, None),
    "zinc_rust": ("zinc_rust", 0.75, 0.3, None),
    "roof_tiles": ("roof_tiles", 0.8, 0.0, None),
    "roof_slate": ("roof_slate", 0.7, 0.0, None),
    "ballast": ("ballast", 0.95, 0.0, None),
    "iron": (None, 0.6, 0.5, (0.04, 0.04, 0.045)),
    "glass": (None, 0.08, 0.0, None),
    "shopglass": (None, 0.04, 0.0, (0.62, 0.68, 0.70)),
    "interior": (None, 0.95, 0.0, None),
    "paint": (None, 0.7, 0.0, None),
    "frame": (None, 0.35, 0.65, None),
    "water": (None, 0.04, 0.0, (0.030, 0.042, 0.030)),
    "pool": (None, 0.03, 0.0, (0.06, 0.42, 0.55)),
    "sea": (None, 0.03, 0.0, (0.05, 0.25, 0.3)),
    "bars": (None, 0.6, 0.5, (0.035, 0.035, 0.04)),
    "blockwall": ("blockwall", 0.92, 0.0, None),
    "grass": ("grass", 0.95, 0.0, None),
    "dust": ("dust", 0.95, 0.0, None),
    "signs": ("signs", 0.6, 0.0, None),
    "ads": ("ads", 0.75, 0.0, None),
    "grime_streak": ("grime_streak", 0.95, 0.0, None),
    "grime_splash": ("grime_splash", 0.95, 0.0, None),
}
TEX_FALLBACK = {"ballast": "concrete", "roof_tiles": "zinc_rust", "roof_slate": "zinc_galv", "paving": "concrete", "roofdeck": "concrete", "wall2": "plaster", "wall3": "plaster", "wall4": "plaster"}
# artwork with lettering keeps more pixels in the game export so it stays readable
TEX_KEEP = {"signs_color.jpg": 2048, "ads_color.jpg": 2048, "water_ripples": 1024}
PHOTOS = Path(".")  # set from --photos
NIGHT = False  # set from --night: lit windows, street lights, glowing signs
LIT = {"warm": (1.0, 0.48, 0.18), "cool": (0.80, 0.92, 1.0),
       "blue": (0.25, 0.55, 1.0), "gold": (1.0, 0.68, 0.25), "violet": (0.62, 0.35, 1.0)}
# props dropped from the far-away LOD
LOD1_SKIP = {"grass_clump", "clutter", "water_tank", "parasol", "stall",
             "shutter_door", "iron_gate", "ac_unit", "generator", "chair",
             "goods", "litter", "bush", "plant_pot", "okada", "win_part"}
# the far copy of a chunk is seen from hundreds of metres: only big things that change the
# skyline stay (the rest would cost draw calls and texture memory for a few pixels)
LOD1_KEEP = {"building_model", "landmark", "billboard", "tree", "palm", "custom"}
# farther still: from 600 m the trees that green a park or a street stay, from 1.3 km only
# buildings and landmarks (a scanned tree is 100,000 points)
LOD_KEEP = {1: LOD1_KEEP, 2: {"building_model", "landmark", "tree", "palm", "custom"},
            3: {"building_model", "landmark", "custom"}}
LODS = (0, 1, 2, 3)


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


TEX_SCALE: dict = {}  # texture set -> UV scale, from the pack's "texture_scale"


def _scale_uvs(m, tex: str, k: float):
    nt = m.node_tree
    imgs = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith(tex + "_")]
    if not imgs:
        return
    uv = nt.nodes.new("ShaderNodeUVMap")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (k, k, 1.0)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    for n in imgs:
        nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])


CURTAIN_TINTS = {"blue": (0.10, 0.20, 0.32), "silver": (0.42, 0.47, 0.52), "green": (0.13, 0.27, 0.27),
                 "dark": (0.05, 0.07, 0.10), "bronze": (0.26, 0.20, 0.14), "gold": (0.45, 0.35, 0.18),
                 "rose": (0.50, 0.12, 0.26)}


def curtain_material(name: str):
    """Glass curtain wall: u counts 1.5 m bays and v counts floors (geometry.curtain_strip). Reflective
    glass, aluminium mullions, an opaque spandrel at each slab; at night a share of the offices lit."""
    _, tint, lb = name.split("_")
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nd, lk = nt.nodes, nt.links
    bsdf = nd["Principled BSDF"]
    uv = nd.new("ShaderNodeUVMap")
    sep = nd.new("ShaderNodeSeparateXYZ")
    lk.new(uv.outputs["UV"], sep.inputs[0])

    def op(kind, a, b=None, clamp=False):
        n = nd.new("ShaderNodeMath"); n.operation = kind; n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                lk.new(x, n.inputs[i])
        return n.outputs[0]
    u, v = sep.outputs["X"], sep.outputs["Y"]
    fu, fv = op("FRACT", u), op("FRACT", v)
    mull = op("MAXIMUM", op("LESS_THAN", fu, 0.05), op("LESS_THAN", fv, 0.035))
    span = op("LESS_THAN", fv, 0.24)            # spandrel panel hiding the slab
    glass = (*CURTAIN_TINTS.get(tint, CURTAIN_TINTS["blue"]), 1)
    if tint == "block":
        # a far-off block of flats or offices: pale wall, a dark window in every other bay
        fu2 = op("FRACT", op("DIVIDE", u, 2.0))
        win = op("MULTIPLY", op("MULTIPLY", op("GREATER_THAN", fu2, 0.3), op("LESS_THAN", fu2, 0.8)),
                 op("MULTIPLY", op("GREATER_THAN", fv, 0.3), op("LESS_THAN", fv, 0.8)))
        mull = op("SUBTRACT", 1.0, win)        # "mullion" = the wall around the windows
        span = op("MULTIPLY", mull, 0.0)
        glass = (0.06, 0.07, 0.08, 1)
    mix = nd.new("ShaderNodeMix"); mix.data_type = "RGBA"
    mix.inputs[6].default_value = glass
    mix.inputs[7].default_value = tuple(c * 0.55 for c in glass[:3]) + (1,)
    lk.new(span, mix.inputs[0])
    mix2 = nd.new("ShaderNodeMix"); mix2.data_type = "RGBA"
    lk.new(mix.outputs[2], mix2.inputs[6])
    mix2.inputs[7].default_value = (0.58, 0.55, 0.50, 1) if tint == "block" else (0.55, 0.57, 0.60, 1)
    lk.new(mull, mix2.inputs[0])
    lk.new(mix2.outputs[2], bsdf.inputs["Base Color"])
    lk.new(op("ADD", op("MULTIPLY", mull, 0.25), 0.06), bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0 if tint == "block" else 0.75
    bsdf.inputs["Specular IOR Level"].default_value = 0.5 if tint == "block" else 0.9
    if tint == "block":
        lk.new(op("ADD", op("MULTIPLY", mull, 0.7), 0.15), bsdf.inputs["Roughness"])
    if NIGHT:
        # offices lit in blocks of two bays, floor by floor: some warm, mostly cool white LED
        cell = nd.new("ShaderNodeCombineXYZ")
        lk.new(op("FLOOR", op("DIVIDE", u, 2.0)), cell.inputs[0])
        lk.new(op("FLOOR", v), cell.inputs[1])
        wn = nd.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"
        lk.new(cell.outputs[0], wn.inputs["Vector"])
        # g: a ball lit all over (TV tower pearls). Offices: late at night a few floors still on,
        # not a chequerboard
        # whole floors stay dark (people gone home), and on the floors still working most offices
        # are on: lit bands with dark floors between, as a real skyline at night
        if lb == "g":
            lit = op("LESS_THAN", wn.outputs["Value"], 1.0)
        else:
            # each building its own pattern: whole floors (40 bays wide) on or off, and now and then
            # a block of six floors where a firm still works late; on a working floor most offices lit
            rnd = nd.new("ShaderNodeObjectInfo").outputs["Random"]
            seed = op("ADD", op("MULTIPLY", rnd, 97.0), 3.1)

            def noise(x, y):
                c = nd.new("ShaderNodeCombineXYZ")
                lk.new(x, c.inputs[0]); lk.new(y, c.inputs[1]); lk.new(seed, c.inputs[2])
                n = nd.new("ShaderNodeTexWhiteNoise"); n.noise_dimensions = "3D"
                lk.new(c.outputs[0], n.inputs["Vector"])
                return n.outputs["Value"]
            band = op("FLOOR", op("DIVIDE", u, 40.0))
            floor_on = op("LESS_THAN", noise(band, op("FLOOR", v)), 0.10 + 0.04 * int(lb))
            block_on = op("LESS_THAN", noise(band, op("ADD", op("FLOOR", op("DIVIDE", v, 6.0)), 500.0)), 0.07)
            lit = op("MULTIPLY", op("MAXIMUM", floor_on, block_on), op("LESS_THAN", wn.outputs["Value"], 0.72))
        on = op("MULTIPLY", lit, op("SUBTRACT", 1.0, op("MAXIMUM", mull, span), clamp=True))
        col = nd.new("ShaderNodeMix"); col.data_type = "RGBA"
        col.inputs[6].default_value = (*LIT["cool"], 1) if lb != "g" else tuple(min(1.0, c * 2.2) for c in glass[:3]) + (1,)
        col.inputs[7].default_value = (*LIT["warm"], 1) if lb != "g" else tuple(min(1.0, c * 2.2) for c in glass[:3]) + (1,)
        lk.new(op("LESS_THAN", wn.outputs["Color"], 0.3), col.inputs[0])
        lk.new(col.outputs[2], bsdf.inputs["Emission Color"])
        # each office a little brighter or dimmer than the next; the glass glows faintly all over
        # from the lobby and corridor lights behind it
        lvl = op("ADD", 0.45, op("MULTIPLY", op("FRACT", op("MULTIPLY", wn.outputs["Value"], 37.0)), 0.9))
        glow = op("MULTIPLY", op("SUBTRACT", 1.0, op("MAXIMUM", mull, span), clamp=True), 0.0 if lb == "g" else 0.015)
        lk.new(op("ADD", op("MULTIPLY", op("MULTIPLY", on, lvl), 1.6 if lb != "g" else 2.4), glow),
               bsdf.inputs["Emission Strength"])
    return m


GLOBAL_TEX = Path(__file__).resolve().parents[1] / "stylepacks" / "global" / "textures"


def facade_material(name: str, pack: Path):
    """A far wall's windows (geometry._facade_far): a picture of 4 x 4 of Terrakiln's own close-up
    windows (tools/make_facade_atlas.py) tiled across the panel and tinted by the wall paint in
    the vertex colour. At night the same windows lit from inside, a share of them per building:
    each window's place in the atlas (floor of 4 uv) and the building's number (vertex alpha) pick
    which rooms are lit."""
    fam = name[len("facade_"):]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nd, lk = nt.nodes, nt.links
    bsdf = nd["Principled BSDF"]
    vcol = nd.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"

    def pic(kind, ext):
        for d in (pack / "textures", GLOBAL_TEX):
            p = d / f"facade_{fam}_{kind}.{ext}"
            if p.exists():
                return _tex(nt, p)
        return None
    t = pic("color", "png")
    if t is None:
        lk.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
        return m
    mix = nd.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    lk.new(t.outputs["Color"], mix.inputs["A"])
    lk.new(vcol.outputs["Color"], mix.inputs["B"])
    lk.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.78
    if NIGHT:
        nt_ = pic("night", "jpg")
        if nt_ is not None:
            uv = nd.new("ShaderNodeUVMap")
            vm = nd.new("ShaderNodeVectorMath"); vm.operation = "SCALE"; vm.inputs["Scale"].default_value = 4.0
            lk.new(uv.outputs["UV"], vm.inputs[0])
            fl = nd.new("ShaderNodeVectorMath"); fl.operation = "FLOOR"
            lk.new(vm.outputs[0], fl.inputs[0])
            sep = nd.new("ShaderNodeSeparateXYZ"); lk.new(fl.outputs[0], sep.inputs[0])
            cmb = nd.new("ShaderNodeCombineXYZ")
            lk.new(sep.outputs["X"], cmb.inputs["X"]); lk.new(sep.outputs["Y"], cmb.inputs["Y"])
            k = nd.new("ShaderNodeMath"); k.operation = "MULTIPLY"; k.inputs[1].default_value = 97.0
            lk.new(vcol.outputs["Alpha"], k.inputs[0]); lk.new(k.outputs[0], cmb.inputs["Z"])
            wn = nd.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"
            lk.new(cmb.outputs[0], wn.inputs["Vector"])
            # each building lights its own share of rooms: the alpha to 1/20 (geometry._facade_far)
            s20 = nd.new("ShaderNodeMath"); s20.operation = "MULTIPLY"; s20.inputs[1].default_value = 20.0
            lk.new(vcol.outputs["Alpha"], s20.inputs[0])
            fl20 = nd.new("ShaderNodeMath"); fl20.operation = "FLOOR"; lk.new(s20.outputs[0], fl20.inputs[0])
            share = nd.new("ShaderNodeMath"); share.operation = "DIVIDE"; share.inputs[1].default_value = 20.0
            lk.new(fl20.outputs[0], share.inputs[0])
            on = nd.new("ShaderNodeMath"); on.operation = "LESS_THAN"
            lk.new(wn.outputs["Value"], on.inputs[0]); lk.new(share.outputs[0], on.inputs[1])
            lk.new(nt_.outputs["Color"], bsdf.inputs["Emission Color"])
            st = nd.new("ShaderNodeMath"); st.operation = "MULTIPLY"; st.inputs[1].default_value = 1.6
            lk.new(on.outputs[0], st.inputs[0])
            lk.new(st.outputs[0], bsdf.inputs["Emission Strength"])
    return m


def make_material(name: str, pack: Path, tex_size: int | None):
    if name.startswith("facade_"):
        return facade_material(name, pack)
    if name.startswith("curtain_"):
        return curtain_material(name)
    if name == "shop_tube":
        # the fluorescent tube on a shop's ceiling: on by day and night
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes["Principled BSDF"]
        bs.inputs["Base Color"].default_value = (1, 1, 1, 1)
        bs.inputs["Emission Color"].default_value = (0.95, 0.98, 1.0, 1)
        bs.inputs["Emission Strength"].default_value = 12.0
        return m
    base, lit = (name.split("_lit_") + [None])[:2] if "_lit_" in name else (name, None)
    m = _make_material(name, base, pack, tex_size)
    tex = MATERIALS.get(base, (None,))[0]
    if tex and TEX_SCALE.get(tex) and m.node_tree:
        _scale_uvs(m, tex, float(TEX_SCALE[tex]))
    if lit:
        m["tk_lit"] = lit  # read by night previews and by games that switch the lights on
        if NIGHT:
            bsdf = m.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Emission Color"].default_value = (*LIT[lit], 1)
            bsdf.inputs["Emission Strength"].default_value = ((1.5 if lit == "warm" else 2.2) * (1.0 if base == "glass" else 0.7)
                                                              if lit in ("warm", "cool") else 6.0)
    if NIGHT and (name.startswith("clock_") or name.startswith("sign_")):
        bsdf = m.node_tree.nodes["Principled BSDF"]
        tx = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]
        if tx:
            m.node_tree.links.new(tx[0].outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 3.0 if name.startswith("clock_") else 0.8
    if NIGHT and base == "signs":
        bsdf = m.node_tree.nodes["Principled BSDF"]
        tx = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]
        if tx:
            m.node_tree.links.new(tx[0].outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 0.7
    return m


def _make_material(name: str, base: str, pack: Path, tex_size: int | None):
    spec = MATERIALS.get(base)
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
    if name == "sea":
        # open sea: the vertex colour carries shallow turquoise near the beach to deep blue offshore
        g = nt.nodes.new("ShaderNodeGamma"); g.inputs["Gamma"].default_value = 2.2
        nt.links.new(vcol.outputs["Color"], g.inputs["Color"])
        nt.links.new(g.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Specular IOR Level"].default_value = 0.45  # a cloud's reflection, not a white hole
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.get("water_ripples") or make_water_normal()
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.4
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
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
    cut = pack / "textures" / f"{tex}_color.png" if tex else None
    if name.startswith("grime") or (cut is not None and cut.exists()):
        # decals with holes: wall dirt, patchy grass over the bare ground, sand drifted on roads
        t = _tex(nt, cut if cut is not None and cut.exists() else pack / "textures" / f"{tex}.png")
        npth = pack / "textures" / f"{tex}_normal.jpg"
        if npth.exists():
            n = _tex(nt, npth, non_color=True)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.8
            nt.links.new(n.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
        m.surface_render_method = "DITHERED"
        m.use_backface_culling = False
        return m
    if tex and not (pack / "textures" / f"{tex}_color.jpg").exists() and tex in TEX_FALLBACK:
        tex = TEX_FALLBACK[tex]  # a pack without its own roof deck or second walling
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
    if base == "glass":
        bsdf.inputs["Specular IOR Level"].default_value = 0.7
    if base == "shopglass":
        # a shop's display window: clear enough to see the stock behind it, with a sky reflection
        bsdf.inputs["Specular IOR Level"].default_value = 0.6
        bsdf.inputs["Alpha"].default_value = 0.2
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(m, attr, val)
            except Exception:
                pass
    return m


def get_material(name, pack, tex_size=None):
    return bpy.data.materials.get(name) or make_material(name, pack, tex_size)


# ---------------------------------------------------------------- meshes
def mesh_from_npz(path: Path, name: str, pack: Path):
    z = np.load(path)
    mats = sorted({k.split("|")[0] for k in z.files})
    vs, uvs, cs, ts, mi, gs = [], [], [], [], [], []
    off = 0
    for i, m in enumerate(mats):
        v, uv, c, t = z[f"{m}|v"], z[f"{m}|uv"], z[f"{m}|c"], z[f"{m}|t"]
        if len(t) == 0:
            continue
        vs.append(v); uvs.append(uv); cs.append(c); ts.append(t + off); mi.append(np.full(len(t), i, np.int32))
        gs.append(z[f"{m}|g"] if f"{m}|g" in z.files else np.zeros(len(v), np.int32))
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
    G = np.concatenate(gs).astype(np.float32)
    if G.any():
        # building index + 1 per vertex (0 = street), exported as the glTF attribute _BUILDING so a
        # game can tell which building a ray hit and look it up in scene.json
        ga = me.attributes.new("_BUILDING", "FLOAT", "POINT")
        ga.data.foreach_set("value", G)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    for m in mats:
        me.materials.append(get_material(m, pack))
    ob = bpy.data.objects.new(name, me)
    return ob


# ---------------------------------------------------------------- props
_protos: dict[str, bpy.types.Mesh] = {}


CHUNKS = Path(".")  # set by build(): the folder of chunk buffers and shared parts


def prop_mesh(file: str, pack: Path):
    if file in _protos:
        return _protos[file]
    if file.endswith(".npz"):   # a shared building part made with the chunks (parts/win_*.npz)
        ob = mesh_from_npz(CHUNKS / file, Path(file).stem, pack) if (CHUNKS / file).exists() else None
        me = ob.data if ob else None
        if ob:
            bpy.data.objects.remove(ob, do_unlink=True)
        _protos[file] = me
        return me
    p = Path(file) if Path(file).is_absolute() else pack / "props" / file  # a full path: your own model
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
            # a landmark model's tower glass named curtain_<tint>_<n> takes the scene's own curtain
            # wall (mullions by day, a share of offices lit at night), like the generated towers
            for i, mt in enumerate(me.materials):
                if mt and mt.name.startswith("curtain_"):
                    me.materials[i] = get_material(mt.name.split(".")[0], pack)
            # downloaded models sometimes ship a glow on plain surfaces (a tree's leaves): only lamps
            # and signs give light, otherwise leaves shine green in the dark
            if not any(k in Path(file).stem for k in ("lamp", "light", "sign", "billboard", "neon", "screen")):
                for mt in me.materials:
                    bs = mt.node_tree.nodes.get("Principled BSDF") if mt and mt.node_tree else None
                    if bs is not None:
                        for l in list(bs.inputs["Emission Color"].links):
                            mt.node_tree.links.remove(l)
                        bs.inputs["Emission Strength"].default_value = 0.0
        bpy.data.objects.remove(o, do_unlink=True)
    _protos[file] = me
    return me


# Props that come in tens of thousands (grass tufts on lawns, wall AC boxes on towers). For previews
# and films each chunk draws them as one point cloud with geometry-node instances, so a big city
# centre fits in memory: a separate object for each of 150,000 tufts does not.
CLOUD_KINDS = {"grass_clump", "ac_unit", "win_part"}
# the shared window parts come in tens of thousands in every build, so they are always a cloud;
# the web and engine exports write their placements as lists instead of one object each
ALWAYS_CLOUD = {"win_part"}
CLOUD_PROPS: dict = {}   # cloud object name -> the placements it draws
_proto_obs = {}


def prop_cloud(name, file, ps, pack, col):
    po = _proto_obs.get(file)
    if po is None:
        po = bpy.data.objects.new(Path(file).stem + "_proto", prop_mesh(file, pack))
        po.location = (0, 0, -5000)          # the source model sits far under the ground
        col.objects.link(po)
        _proto_obs[file] = po
    me = bpy.data.meshes.new(name)
    n = len(ps)
    me.vertices.add(n)
    me.vertices.foreach_set("co", [c for p in ps for c in (p["x"], p["y"], p.get("z", 0.0))])
    rot = me.attributes.new("tk_rot", "FLOAT_VECTOR", "POINT")
    rot.data.foreach_set("vector", [c for p in ps for c in (0.0, 0.0, p.get("heading", 0.0))])
    scl = me.attributes.new("tk_scl", "FLOAT_VECTOR", "POINT")
    vals = []
    for p in ps:
        s = p.get("scale", 1.0)
        vals += list(s) if isinstance(s, (list, tuple)) else [s, s, s]
    scl.data.foreach_set("vector", vals)
    ng = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nd = ng.nodes
    gi, go = nd.new("NodeGroupInput"), nd.new("NodeGroupOutput")
    oi = nd.new("GeometryNodeObjectInfo")
    oi.transform_space = "ORIGINAL"
    oi.inputs["Object"].default_value = po
    oi.inputs["As Instance"].default_value = True
    iop = nd.new("GeometryNodeInstanceOnPoints")
    ra, sa = nd.new("GeometryNodeInputNamedAttribute"), nd.new("GeometryNodeInputNamedAttribute")
    for a, nm in ((ra, "tk_rot"), (sa, "tk_scl")):
        a.data_type = "FLOAT_VECTOR"
        a.inputs["Name"].default_value = nm
    lk = ng.links
    lk.new(gi.outputs[0], iop.inputs["Points"])
    lk.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    lk.new(ra.outputs["Attribute"], iop.inputs["Rotation"])
    lk.new(sa.outputs["Attribute"], iop.inputs["Scale"])
    lk.new(iop.outputs["Instances"], go.inputs[0])
    ob = bpy.data.objects.new(name, me)
    ob.modifiers.new("scatter", "NODES").node_group = ng
    col.objects.link(ob)
    return ob


def paint_materials(me):
    """Let each instance repaint a building model's walls: the object's colour (rgb) tints the
    texture's brightness and its alpha says how much paint covers the original texture."""
    me["tk_painted"] = 1
    for mat in me.materials:
        if mat is None or not mat.use_nodes or mat.get("tk_painted"):
            continue
        mat["tk_painted"] = 1
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        sock = bsdf.inputs["Base Color"]
        if sock.links:
            src = sock.links[0].from_socket
        else:
            rgbn = nt.nodes.new("ShaderNodeRGB")
            rgbn.outputs[0].default_value = sock.default_value
            src = rgbn.outputs[0]
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(src, bw.inputs[0])
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 1.55
        nt.links.new(bw.outputs[0], mul.inputs[0])
        tint = nt.nodes.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.0
        nt.links.new(mul.outputs[0], tint.inputs[6]); nt.links.new(oi.outputs["Color"], tint.inputs[7])
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(oi.outputs["Alpha"], mix.inputs[0])
        nt.links.new(src, mix.inputs[6]); nt.links.new(tint.outputs[2], mix.inputs[7])
        nt.links.new(mix.outputs[2], sock)


# ---------------------------------------------------------------- scene
def build(chunks_dir: Path, pack: Path, out: Path, lods=LODS, instancing=False):
    global CHUNKS
    CHUNKS = chunks_dir
    man = json.loads((chunks_dir / "manifest.json").read_text())
    sc = bpy.context.scene
    built = {lod: [] for lod in lods}
    for lod in lods:
        col = bpy.data.collections.new(f"LOD{lod}")
        sc.collection.children.link(col)
        for ch in man["chunks"]:
            if f"lod{lod}" not in ch["files"]:
                continue   # buffers from before four levels of detail
            f = chunks_dir / ch["files"][f"lod{lod}"]
            root = bpy.data.objects.new(f"{ch['id']}_lod{lod}", None)
            col.objects.link(root)
            ob = mesh_from_npz(f, f"{ch['id']}_lod{lod}_mesh", pack)
            parts = [root]
            if ob:
                col.objects.link(ob); ob.parent = root; parts.append(ob)
            clouds = {}
            for i, p in enumerate(ch.get("props", [])):
                kind = p.get("kind", "")
                if lod >= 1 and (kind in LOD1_SKIP or kind not in LOD_KEEP[min(lod, 3)]):
                    continue
                me = prop_mesh(p["file"], pack)
                if me is None:
                    continue
                if (kind in ALWAYS_CLOUD or instancing and kind in CLOUD_KINDS) and not p.get("paint"):
                    clouds.setdefault(p["file"], []).append(p)   # drawn as one instanced cloud below
                    continue
                if p.get("paint") and not me.get("tk_painted"):
                    paint_materials(me)
                po = bpy.data.objects.new(f"{ch['id']}_{kind}_{i}", me)
                if p.get("paint"):
                    po.color = tuple(p["paint"])
                po.location = (p["x"], p["y"], p.get("z", 0.0))
                po.rotation_euler = (0, 0, p.get("heading", 0.0))
                s = p.get("scale", 1.0)
                po.scale = tuple(s) if isinstance(s, (list, tuple)) else (s, s, s)
                po["tk_prop"] = 1
                po["tk_kind"] = kind
                if p.get("path"):   # the lane ahead (x, y, z every few metres) for moving traffic
                    po["tk_path"] = [c for q in p["path"] for c in q]
                col.objects.link(po); po.parent = root; parts.append(po)
            for file, ps in clouds.items():
                co = prop_cloud(f"{ch['id']}_{ps[0].get('kind', '')}_cloud_{Path(file).stem}", file, ps, pack, col)
                co.parent = root; parts.append(co)
                co["tk_cloud"] = file
                CLOUD_PROPS[co.name] = ps
            built[lod].append((ch, root, parts))
        if lod >= 1:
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
            if m.name in ("water", "sea"):
                continue  # the ripples are the water, keep them in the game too
            for l in list(bsdf.inputs[inp].links):
                nt.links.remove(l)
    lod1_cache = {}
    far = [it for lod in sorted(built) if lod >= 1 for it in built[lod]]
    for ch, root, parts in far:
        for o in parts:
            if o.type != "MESH" or not o.name.endswith("_mesh"):
                continue
            for i, m in enumerate(o.data.materials):
                if m is None or m.name == "bars" or m.name.startswith("facade_"):
                    continue   # far walls keep their window picture: it is what they are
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
    for ch, root, parts in far:
        for o in parts:
            if o.type == "MESH" and o.name.endswith("_mesh"):
                for i, m in enumerate(o.data.materials):
                    if m and m.name == "bars":
                        o.data.materials[i] = bpy.data.materials.get("iron")


def export_chunks(built, out: Path, jpeg_quality=80, shared=True):
    """One file per chunk and level of detail. With shared textures (the default) each chunk is a
    .gltf with its own .bin, and every texture is written once into chunks/textures/, so a game
    downloads (and caches) each picture one time instead of once per chunk. WebP keeps them small."""
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    index = []
    for lod, items in built.items():
        for ch, root, parts in items:
            bpy.ops.object.select_all(action="DESELECT")
            for o in parts:
                if o.get("tk_cloud"):
                    continue   # written as placements below (window_parts.json)
                o.hide_set(False)
                o.select_set(True)
            ext = "gltf" if shared else "glb"
            path = out / "chunks" / f"{ch['id']}_lod{lod}.{ext}"
            kw = dict(export_format="GLTF_SEPARATE", export_texture_dir="textures") if shared else \
                dict(export_format="GLB")
            bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True,
                                      export_apply=False, export_gpu_instances=True,
                                      export_vertex_color="MATERIAL", export_image_format="AUTO",
                                      export_image_quality=jpeg_quality, export_cameras=False,
                                      export_lights=False, export_yup=True, export_attributes=True, **kw)
            size = path.stat().st_size + (path.with_suffix(".bin").stat().st_size if shared and
                                          path.with_suffix(".bin").exists() else 0)
            index.append({"id": ch["id"], "lod": lod, "file": f"chunks/{path.name}", "bounds": ch["bounds"],
                          "bytes": size})
    export_window_parts(built, out)
    return index


def export_window_parts(built, out: Path):
    """The shared window parts for the web: each part once as chunks/parts/<name>.glb and, per
    chunk, where its copies stand (chunks/window_parts.json, glTF metres: x east, y up, z south,
    and the turn about y), for one instanced mesh per part per chunk in the viewer."""
    pd = out / "chunks" / "parts"
    pd.mkdir(parents=True, exist_ok=True)
    models, chunks = {}, {}
    for ch, root, parts in built.get(0, []):
        got = {}
        for o in parts:
            file = o.get("tk_cloud")
            if not file or file not in _protos or _protos[file] is None:
                continue
            name = Path(file).stem
            if name not in models:
                po = bpy.data.objects.new(name, _protos[file])
                bpy.context.scene.collection.objects.link(po)
                _gltf_export(pd / f"{name}.glb", [po])
                bpy.data.objects.remove(po, do_unlink=True)
                models[name] = f"chunks/parts/{name}.glb"
            got[name] = [[round(p["x"], 3), round(p.get("z", 0.0), 3), round(-p["y"], 3), round(p.get("heading", 0.0), 4)]
                         for p in CLOUD_PROPS.get(o.name, [])]
        if got:
            chunks[ch["id"]] = got
    (out / "chunks" / "window_parts.json").write_text(json.dumps({"models": models, "chunks": chunks}))
    log(f"window parts: {len(models)} models, {sum(len(v) for c in chunks.values() for v in c.values())} copies")



# ---------------------------------------------------------------- engine kits
# Godot, Unity and Unreal read plain glTF best: one mesh per file, textures inside, no meshopt and
# no GPU-instancing extension (Godot and Unreal drop instanced props without a word). So a kit
# export writes each chunk's ground, roads and buildings as one GLB per level of detail, each prop
# model once, and a placement list the engine turns into instances (MultiMesh, GPU instancing,
# HISM). axes.glb is a probe: its corners sit 1, 2 and 3 m along glTF X, Y and Z, so an engine
# reads back how its own importer turned and scaled them and places every prop the same way.

_BL2GL = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)   # Blender Z-up to glTF Y-up


def _gltf_export(path: Path, objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_apply=False, export_gpu_instances=False,
                              export_vertex_color="MATERIAL", export_image_format="AUTO",
                              export_image_quality=85, export_cameras=False, export_lights=False,
                              export_yup=True, export_attributes=False, export_extras=True)


def _quat_xyzw(R):
    """Unit quaternion (x, y, z, w) of a 3x3 rotation matrix."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return [round(c / n, 6) for c in q]


def _baked_paint_mesh(me, paint):
    """A copy of a building model whose materials carry its paint as a plain base colour factor
    (texture x colour), which every glTF importer reads."""
    cp = me.copy()
    r, g, b, a = (list(paint) + [1.0])[:4]
    f = [1 - a + a * min(1.0, r * 1.2), 1 - a + a * min(1.0, g * 1.2), 1 - a + a * min(1.0, b * 1.2)]
    for i, mt in enumerate(cp.materials):
        if mt is None or not mt.use_nodes:
            continue
        m2 = mt.copy()
        nt = m2.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
        if bsdf is None:
            continue
        sock = bsdf.inputs["Base Color"]
        for l in list(sock.links):
            nt.links.remove(l)
        if tex is not None:
            mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[7].default_value = (*f, 1.0)
            nt.links.new(tex.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], sock)
        else:
            c = sock.default_value
            sock.default_value = (c[0] * f[0], c[1] * f[1], c[2] * f[2], 1.0)
        cp.materials[i] = m2
    return cp


def export_kit(built, out: Path):
    kd = out / "kit"
    if kd.exists():
        import shutil
        shutil.rmtree(kd)
    (kd / "meshes").mkdir(parents=True)
    (kd / "props").mkdir()
    sc = bpy.context.scene
    tmp = bpy.data.collections.new("kit_tmp")
    sc.collection.children.link(tmp)
    # the probe
    me = bpy.data.meshes.new("axes")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 2), (0, -3, 0)], [], [(0, 1, 2), (0, 2, 3), (0, 3, 1)])
    ob = bpy.data.objects.new("axes", me)
    tmp.objects.link(ob)
    _gltf_export(kd / "axes.glb", [ob])
    bpy.data.objects.remove(ob, do_unlink=True)
    models, model_of = [], {}
    chunks, done_obs = [], []
    far_ids = {}
    for ch, root, parts in built.get(1, []):   # which props a far chunk keeps
        far_ids[ch["id"]] = {o.name.split(".")[0].split("_", 2)[-1] for o in parts if o.get("tk_prop")}
    far_parts = {lod: {ch["id"]: parts for ch, root, parts in built.get(lod, [])} for lod in built if lod >= 1}
    for ch, root, parts in built.get(0, []):
        entry = {"id": ch["id"], "bounds": ch["bounds"], "props": []}
        for lod, ps in [(0, parts)] + [(lod, far_parts[lod].get(ch["id"], [])) for lod in sorted(far_parts)]:
            mesh_obs = [o for o in ps if o.type == "MESH" and o.name.endswith("_mesh")]
            if not mesh_obs:
                continue
            o = mesh_obs[0]
            mw = o.matrix_world.copy()
            o.matrix_world = Matrix.Identity(4)   # chunk vertices already sit in area metres
            f = kd / "meshes" / f"{ch['id']}_lod{lod}.glb"
            _gltf_export(f, [o])
            o.matrix_world = mw
            entry[f"lod{lod}"] = f"meshes/{f.name}"
            entry[f"tris_lod{lod}"] = sum(len(p.vertices) - 2 for p in o.data.polygons)
        for o in parts:
            file = o.get("tk_cloud")
            if file and _protos.get(file) is not None:
                # a cloud of shared parts: its model once, every copy a placement
                key = (_protos[file].name, None)
                if key not in model_of:
                    name = "".join(ch_ if ch_.isalnum() or ch_ in "_-" else "_" for ch_ in Path(file).stem)
                    po = bpy.data.objects.new(name, _protos[file])
                    tmp.objects.link(po)
                    _gltf_export(kd / "props" / f"{name}.glb", [po])
                    po.hide_set(True)
                    done_obs.append(po)
                    model_of[key] = len(models)
                    models.append({"file": f"props/{name}.glb", "kind": CLOUD_PROPS[o.name][0].get("kind", "")
                                   if CLOUD_PROPS.get(o.name) else ""})
                for p in CLOUD_PROPS.get(o.name, []):
                    hd = float(p.get("heading", 0.0))
                    Rz = np.array([[math.cos(hd), -math.sin(hd), 0], [math.sin(hd), math.cos(hd), 0], [0, 0, 1]])
                    pg = _BL2GL @ np.array([p["x"], p["y"], p.get("z", 0.0)])
                    entry["props"].append({"m": model_of[key], "p": [round(float(v), 3) for v in pg],
                                           "q": _quat_xyzw(_BL2GL @ Rz @ _BL2GL.T), "s": [1.0, 1.0, 1.0],
                                           "far": False})
                continue
            if not o.get("tk_prop") or o.type != "MESH" or o.data is None:
                continue
            paint = tuple(round(c, 3) for c in o.color) if o.data.get("tk_painted") else None
            key = (o.data.name, paint)
            if key not in model_of:
                src = _baked_paint_mesh(o.data, paint) if paint else o.data
                name = o.data.name if not paint else f"{o.data.name}__{'%02x%02x%02x' % tuple(int(c * 255) for c in paint[:3])}"
                name = "".join(ch_ if ch_.isalnum() or ch_ in "_-" else "_" for ch_ in name)
                po = bpy.data.objects.new(name, src)
                tmp.objects.link(po)
                _gltf_export(kd / "props" / f"{name}.glb", [po])
                po.hide_set(True)
                done_obs.append(po)
                model_of[key] = len(models)
                models.append({"file": f"props/{name}.glb", "kind": o.get("tk_kind", "")})
            M = np.array(o.matrix_world, dtype=np.float64)
            loc, rot, scl = o.matrix_world.decompose()
            R = np.array(rot.to_matrix(), dtype=np.float64)
            pg = _BL2GL @ M[:3, 3]
            Rg = _BL2GL @ R @ _BL2GL.T
            pl = {"m": model_of[key], "p": [round(float(v), 3) for v in pg], "q": _quat_xyzw(Rg),
                  "s": [round(scl[0], 4), round(scl[2], 4), round(scl[1], 4)],
                  "far": o.name.split("_", 2)[-1] in far_ids.get(ch["id"], set())}
            if o.get("tk_path"):   # moving traffic: its lane ahead, in glTF metres
                fl = list(o["tk_path"])
                pl["path"] = [[round(fl[i], 2), round(fl[i + 2], 2), round(-fl[i + 1], 2)] for i in range(0, len(fl) - 2, 3)]
            entry["props"].append(pl)
        chunks.append(entry)
    bpy.data.batch_remove(done_obs)
    bpy.data.collections.remove(tmp)
    (kd / "area_meshes.json").write_text(json.dumps({"models": models, "chunks": chunks}))
    log(f"kit export: {len(chunks)} chunks, {len(models)} prop models, "
        f"{sum(len(c['props']) for c in chunks)} placements")
    return str(kd)


# ---------------------------------------------------------------- render
def export_markers(markers_path: Path, out: Path):
    """markers.glb: one empty per spawn point (named by its id, extras hold its fields) and one line
    mesh per traffic lane, in collections a game or an agent can find by name."""
    mk = json.loads(markers_path.read_text())
    sc = bpy.context.scene
    root = bpy.data.collections.new("markers")
    sc.collection.children.link(root)
    objs = []
    for kind, items in mk.items():
        col = bpy.data.collections.new(kind)
        root.children.link(col)
        if kind == "lanes":
            for ln in items:
                pts = ln["points"]
                me = bpy.data.meshes.new(ln["id"])
                me.from_pydata([tuple(p) for p in pts], [(i, i + 1) for i in range(len(pts) - 1)], [])
                ob = bpy.data.objects.new(ln["id"], me)
                for k in ("road", "class", "speed_kmh"):
                    if ln.get(k) is not None:
                        ob[k] = ln[k]
                col.objects.link(ob); objs.append(ob)
            continue
        for m in items:
            ob = bpy.data.objects.new(m["id"], None)
            ob.empty_display_type = "ARROWS"
            ob.location = (m["x"], m["y"], m.get("z", 0.0))
            ob.rotation_euler = (0, 0, m.get("heading", 0.0))
            ob["kind"] = kind
            for k, v in m.items():
                if k not in ("id", "x", "y", "z", "heading") and v is not None:
                    ob[k] = v
            col.objects.link(ob); objs.append(ob)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    path = out / "markers.glb"
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_extras=True,
                              export_cameras=False, export_lights=False, export_yup=True)
    bpy.data.batch_remove(objs)   # one by one is minutes in a big district
    log(f"exported markers.glb ({len(objs)} markers and lanes)")
    return str(path)


def setup_render(samples: int, res: tuple[int, int], sky_hdr: Path | None = None, light: dict | None = None):
    """light (from the pack's "light" or a shot): {"sky_path": a photographed sky (.hdr),
    "sun_energy", "sun_color", "sky_strength", "haze"}. With its own sky, the sun lamp is aimed
    from the brightest point of that photo, so shadows fall the way the sky shows."""
    light = light or {}
    if light.get("sky_path"):
        sky_hdr = Path(light["sky_path"])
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
        bg.inputs["Strength"].default_value = float(light.get("sky_strength", 0.9))
        sun_energy = 3.2
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = float(light.get("sun_energy", sun_energy))
    sun.data.color = tuple(light.get("sun_color", (1.0, 0.95, 0.88)))
    sun.data.angle = math.radians(1.5)
    sun.rotation_euler = (math.radians(38), 0, math.radians(-35))
    if light.get("sky_path") and sky_hdr.exists():
        sun_dir = _hdr_sun_direction(env.image, math.radians(-55))
        if sun_dir is not None:
            from mathutils import Vector
            sun.rotation_euler = Vector(sun_dir).to_track_quat("Z", "Y").to_euler()
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.clip_start = 0.3
    cam.data.clip_end = 6000
    sc.collection.objects.link(cam)
    sc.camera = cam
    add_haze(sc, strength=float(light.get("haze", 0.38)))
    return cam


def _hdr_sun_direction(img, map_rot_z: float):
    """World direction towards the sun in an equirectangular sky photo: its brightest pixel,
    turned back through the Mapping node's Z rotation."""
    try:
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        lum = px.reshape(h, w, 4)[:, :, :3].sum(2)
        row, col = np.unravel_index(int(np.argmax(lum)), lum.shape)
    except Exception:  # noqa: BLE001
        return None
    u, v = (col + 0.5) / w, (row + 0.5) / h
    phi, th = (u - 0.5) * 2 * math.pi, (v - 0.5) * math.pi
    d = np.array([-math.cos(phi) * math.cos(th), math.sin(phi) * math.cos(th), math.sin(th)])
    c, s_ = math.cos(-map_rot_z), math.sin(-map_rot_z)
    return (c * d[0] - s_ * d[1], s_ * d[0] + c * d[1], d[2])


def add_haze(sc, color=(0.80, 0.78, 0.72), strength=0.38):
    """Lagos air is rarely clear: dust and humidity wash out the distance. The mist pass (0 near,
    1 far, quadratic) blends a pale warm grey over the far city and the sky low down."""
    try:
        vl = sc.view_layers[0]
        vl.use_pass_mist = True
        ms = sc.world.mist_settings
        ms.start, ms.depth, ms.falloff = 40.0, 900.0, "QUADRATIC"
        ng = bpy.data.node_groups.new("haze", "CompositorNodeTree")
        sc.compositing_node_group = ng
        sc.render.compositor_device = "CPU"
        rl = ng.nodes.new("CompositorNodeRLayers")
        k = ng.nodes.new("ShaderNodeMath"); k.operation = "MULTIPLY"; k.inputs[1].default_value = strength
        mix = ng.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        out = ng.nodes.new("NodeGroupOutput")
        ng.links.new(rl.outputs["Mist"], k.inputs[0])
        ng.links.new(k.outputs[0], mix.inputs[0])
        ng.links.new(rl.outputs["Image"], mix.inputs[6])
        mix.inputs[7].default_value = (*color, 1)
        ng.links.new(mix.outputs[2], out.inputs[0])
    except Exception as e:  # an older Blender without node-group compositing: no haze
        log("haze skipped:", e)


def add_bloom(ng, threshold=1.0, strength=0.55, size=0.75):
    """Glow round lamps, lit signs and windows at night, as a game engine's bloom does: a glare
    node in bloom mode between the haze mix and the output."""
    try:
        out = next(n for n in ng.nodes if n.bl_idname == "NodeGroupOutput")
        src = out.inputs[0].links[0].from_socket
        g = ng.nodes.new("CompositorNodeGlare")
        g.inputs["Type"].default_value = "Bloom"
        g.inputs["Quality"].default_value = "High"
        g.inputs["Threshold"].default_value = threshold
        g.inputs["Strength"].default_value = strength
        g.inputs["Size"].default_value = size
        ng.links.new(src, g.inputs["Image"])
        ng.links.new(g.outputs[0], out.inputs[0])
    except Exception as e:
        log("bloom skipped:", e)


def _heads(ob):
    """Lamp heads of a street light: the tips of its arms at the top of the mesh, in world space."""
    me = ob.data
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    top = v[v[:, 2] > v[:, 2].max() - 0.7]
    r = np.hypot(top[:, 0], top[:, 1])
    tips = top[r > r.max() * 0.75] if r.max() > 0.4 else top
    out = []
    for sgn in (1, -1):
        side = tips[np.sign(tips[:, 0]) == sgn] if r.max() > 0.4 else tips
        if len(side):
            c = side.mean(0)
            out.append(ob.matrix_world @ Vector((float(c[0]), float(c[1]), float(side[:, 2].min()) - 0.1)))
        if r.max() <= 0.4:
            break
    return out


def setup_night(seed=7, markers: dict | None = None, night: dict | None = None):
    """Lagos at night: a dark sky with an orange glow over the city, a weak moon, street lights
    (old sodium orange and newer white LED, some not working), bulbs at stalls and kiosks run off
    generators, and the digital billboards glowing. Lit windows and shop signs come from their
    materials (see make_material)."""
    rng = np.random.default_rng(seed)
    nr = night or {}   # the pack's own night: how many lamps work, sodium or LED, the sky's city glow
    off = float(nr.get("streetlight_off", 0.22))
    sodium = float(nr.get("streetlight_sodium", 0.6))
    gates = float(nr.get("gate_bulbs", 0.65))
    sc = bpy.context.scene
    bpy.context.view_layer.update()      # new objects have no world matrix until the scene updates
    hz = bpy.data.node_groups.get("haze")
    if hz is not None:  # night haze is dark, not a pale glow over everything
        for n in hz.nodes:
            if n.bl_idname == "ShaderNodeMix":
                n.inputs[7].default_value = (0.012, 0.016, 0.026, 1)
        add_bloom(hz)
    nt = sc.world.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_WORLD":
            nt.nodes.remove(n)
    bg = nt.nodes.new("ShaderNodeBackground")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*nr.get("city_glow", (0.10, 0.055, 0.028)), 1)   # city glow at the horizon
    ramp.color_ramp.elements[1].position = 0.4
    ramp.color_ramp.elements[1].color = (0.009, 0.013, 0.034, 1)
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], nt.nodes["World Output"].inputs["Surface"])
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT" and ob.data.type == "SUN":
            ob.data.energy = 0.2     # moonlight: enough to read walls and roofs, as in a game's night
            ob.data.color = (0.62, 0.72, 1.0)
            ob.rotation_euler = (math.radians(30), 0, math.radians(60))
    sc.view_settings.exposure = 1.25
    n_l = 0

    def light(kind, loc, energy, color, size, name):
        nonlocal n_l
        ld = bpy.data.lights.new(name, kind)
        ld.energy = energy
        ld.color = color
        ld.shadow_soft_size = size
        if kind == "SPOT":
            ld.spot_size = math.radians(125)
            ld.spot_blend = 0.55
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        sc.collection.objects.link(lo)
        n_l += 1
        return lo

    glow = {}

    def lamp_glow(loc, col):
        """The lamp itself: a small bright lens under the head, so the light reads from afar."""
        key = tuple(round(c, 2) for c in col)
        if key not in glow:
            me = bpy.data.meshes.new(f"night_lamp_lens_{len(glow)}")
            r = 0.22
            me.from_pydata([(r * math.cos(a), r * math.sin(a) * 0.6, 0) for a in np.linspace(0, 2 * math.pi, 12, False)], [],
                           [list(range(12))])
            m = bpy.data.materials.new(f"night_lamp_{len(glow)}")
            m.use_nodes = True
            bs = m.node_tree.nodes["Principled BSDF"]
            bs.inputs["Base Color"].default_value = (*col, 1)
            bs.inputs["Emission Color"].default_value = (*col, 1)
            bs.inputs["Emission Strength"].default_value = 60.0
            me.materials.append(m)
            glow[key] = me
        o = bpy.data.objects.new("night_lamp_lens", glow[key])
        o.location = loc
        sc.collection.objects.link(o)

    ads = set()
    for ob in list(bpy.data.objects):
        k = ob.get("tk_kind")
        if not k or ob.type != "MESH":
            continue
        if any(c.hide_render for c in ob.users_collection):
            continue          # the LOD1 copy
        if k == "streetlight":
            r = rng.random()
            if r < off:
                continue  # not working
            col = (1.0, 0.58, 0.24) if r < off + (1 - off) * sodium else (0.9, 0.95, 1.0)
            for h in _heads(ob):
                light("SPOT", h, float(nr.get("streetlight_energy", 1400.0)), col, 0.18, f"night_streetlight_{n_l}")
                lamp_glow(h + Vector((0, 0, 0.06)), col)
        elif k == "iron_gate" and rng.random() < gates:
            # a security bulb over the compound gate, run off the generator: warm old bulb or white LED
            col = (1.0, 0.66, 0.36) if rng.random() < 0.55 else (0.9, 0.96, 1.0)
            p = ob.matrix_world.translation
            light("POINT", Vector((p.x, p.y, p.z + 3.0)), 240.0, col, 0.05, f"night_gate_{n_l}")
            lamp_glow(Vector((p.x, p.y, p.z + 2.95)), col)
        elif k in ("stall", "kiosk") and rng.random() < (0.35 if k == "stall" else 0.7):
            col = (1.0, 0.7, 0.42) if rng.random() < 0.4 else (0.92, 0.97, 1.0)
            p = ob.matrix_world.translation
            light("POINT", Vector((p.x, p.y, p.z + 2.3)), 45.0, col, 0.04, f"night_bulb_{n_l}")
        elif k == "billboard":
            for m in ob.data.materials:
                if m and m.name not in ads and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes):
                    ads.add(m.name)
    for m in (markers or {}).get("shop_light", []):
        col = (0.9, 0.96, 1.0) if m.get("tone") == "cool" else (1.0, 0.68, 0.38)
        light("POINT", Vector((m["x"], m["y"], m["z"])), 70.0, col, 0.06, f"night_{m['id']}")
    for m in (markers or {}).get("wall_light", []):   # lanterns on the house walls of old lanes
        col = (1.0, 0.62, 0.3) if rng.random() < sodium else (1.0, 0.8, 0.58)
        light("POINT", Vector((m["x"], m["y"], m["z"])), float(nr.get("wall_light_energy", 320.0)), col, 0.08,
              f"night_{m['id']}")
        lamp_glow(Vector((m["x"], m["y"], m["z"] - 0.05)), col)
    for name in ads:  # digital boards: the advert itself glows
        m = bpy.data.materials[name]
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        tx = next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image)
        if bsdf:
            m.node_tree.links.new(tx.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 2.5
    log(f"night: {n_l} lights, {len(ads)} glowing billboard faces")


def add_context_ground(man, pack: Path | None = None):
    """Render-only ground around the district so previews do not show the edge of the world."""
    x0, y0, x1, y1 = man["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    me = bpy.data.meshes.new("context_ground")
    R = 6000
    me.from_pydata([(cx - R, cy - R, -0.7), (cx + R, cy - R, -0.7), (cx + R, cy + R, -0.7), (cx - R, cy + R, -0.7)],
                   [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("context_ground")
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (0.07, 0.062, 0.05, 1)
    bs.inputs["Roughness"].default_value = 0.95
    ctx = man.get("context") or {}
    if ctx.get("image") and Path(ctx["image"]).exists():
        # the horizon ring: a wide satellite photo of the real surroundings, so the build sits in
        # its own city, coast or desert out to the haze and not on a plain floor
        rx0, ry0, rx1, ry1 = ctx["rect"]
        me = bpy.data.meshes.new("context_ground")
        me.from_pydata([(rx0, ry0, -0.7), (rx1, ry0, -0.7), (rx1, ry1, -0.7), (rx0, ry1, -0.7)], [], [(0, 1, 2, 3)])
        uv = me.uv_layers.new(name="UVMap")
        for li, (u, v) in zip(range(4), ((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.data[li].uv = (u, v)
        nt = m.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(ctx["image"])
        tex.extension = "EXTEND"
        # the photo carries its own sunlight and shadows: keep it a little under full strength so
        # it does not glow brighter than the lit ground of the build
        mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        mul.inputs["B"].default_value = (0.62, 0.62, 0.62, 1)
        # seen from a low angle a city photo is all white roofs and black shadows: take some of
        # that contrast out, as the air would at a few kilometres
        soft = nt.nodes.new("ShaderNodeMix"); soft.data_type = "RGBA"
        soft.inputs["Factor"].default_value = 0.4
        soft.inputs["B"].default_value = (0.2, 0.2, 0.18, 1)
        nt.links.new(tex.outputs["Color"], soft.inputs["A"])
        nt.links.new(soft.outputs["Result"], mul.inputs["A"])
        # towards its rim the photo fades into the haze colour, so its square edge never shows
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"], sep.inputs[0])
        rim = []
        for ax in ("X", "Y"):
            a = nt.nodes.new("ShaderNodeMath"); a.operation = "SUBTRACT"; a.inputs[1].default_value = 0.5
            nt.links.new(sep.outputs[ax], a.inputs[0])
            b = nt.nodes.new("ShaderNodeMath"); b.operation = "ABSOLUTE"
            nt.links.new(a.outputs[0], b.inputs[0])
            rim.append(b)
        mx_ = nt.nodes.new("ShaderNodeMath"); mx_.operation = "MAXIMUM"
        nt.links.new(rim[0].outputs[0], mx_.inputs[0]); nt.links.new(rim[1].outputs[0], mx_.inputs[1])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.36, 0.5
        nt.links.new(mx_.outputs[0], mr.inputs["Value"])
        fade = nt.nodes.new("ShaderNodeMix"); fade.data_type = "RGBA"
        fade.inputs["B"].default_value = (0.52, 0.51, 0.48, 1)
        nt.links.new(mr.outputs["Result"], fade.inputs["Factor"])
        nt.links.new(mul.outputs["Result"], fade.inputs["A"])
        nt.links.new(fade.outputs["Result"], bs.inputs["Base Color"])
        # no sheen of sky off a flat photo at a low angle: that reads as snow
        bs.inputs["Specular IOR Level"].default_value = 0.0
        bs.inputs["Roughness"].default_value = 1.0
    me.materials.append(m)
    ob = bpy.data.objects.new("context_ground", me)
    bpy.context.scene.collection.objects.link(ob)
    if pack is not None and ctx.get("sea_mesh") and Path(ctx["sea_mesh"]).exists():
        # the open sea runs on past the edge, over the photo's own sea, to the horizon
        so = mesh_from_npz(Path(ctx["sea_mesh"]), "context_sea", pack)
        if so:
            bpy.context.scene.collection.objects.link(so)
            zs = min(v.co.z for v in so.data.vertices)
            if zs < -0.4:  # keep the photo under the water, not over it
                ob.location.z = zs - 0.3 + 0.7
    if pack is not None and ctx.get("city_mesh") and Path(ctx["city_mesh"]).exists():
        co = mesh_from_npz(Path(ctx["city_mesh"]), "context_city", pack)
        if co:
            bpy.context.scene.collection.objects.link(co)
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
        # haze starts past what the shot is about: a street view keeps its far city soft, an
        # aerial keeps the whole district readable and only greys the horizon
        dist = d.length
        ms = sc.world.mist_settings
        ms.start, ms.depth = max(40.0, dist * 0.9), max(900.0, dist * 2.5)
        # a street camera can stand where a prop was placed: hide props right around the lens
        # (and for a building view, anything standing in the line of sight to the front)
        a2 = cam.location.xy
        b2 = Vector(v["look_at"][:2])
        ab = b2 - a2
        for ob in bpy.data.objects:
            if ob.get("tk_prop"):
                pxy = Vector(ob.matrix_world.translation[:2])
                near = (pxy - a2).length < 3.5
                if not near and v["name"].startswith(("recipe", "landmark", "front_")) and ab.length > 1:
                    t = max(0.0, min(0.8, (pxy - a2).dot(ab) / ab.length_squared))
                    near = (pxy - (a2 + ab * t)).length < 3.0
                if not near and ob.dimensions.x > 5.0:
                    # a building model: hide it when the lens stands inside or against it
                    lc = ob.matrix_world.inverted() @ Vector((cam.location.x, cam.location.y, ob.matrix_world.translation.z + 1.0))
                    bx = [c[0] for c in ob.bound_box]; by = [c[1] for c in ob.bound_box]
                    mx = 0.8 / max(ob.scale.x, 1e-3); my = 0.8 / max(ob.scale.y, 1e-3)
                    near = (min(bx) - mx < lc.x < max(bx) + mx) and (min(by) - my < lc.y < max(by) + my)
                    if not near and v["name"].startswith("front_") and ab.length > 1:
                        # or when it stands in the near part of the frame, in front of the landmark
                        oc = ob.matrix_world.translation.xy
                        dv = oc - a2
                        hf = math.atan(18.0 / max(cam.data.lens, 1.0)) + 0.08
                        if 0 < dv.length < ab.length * 0.75 and abs(dv.angle_signed(ab, 0.0)) < hf:
                            near = True
                    if not near and v["name"].startswith(("recipe", "landmark", "front_")):
                        # or when it stands in the line of sight to the landmark's front
                        bz = [c[2] for c in ob.bound_box]
                        inv = ob.matrix_world.inverted()
                        tgt = Vector(v["look_at"])
                        for k in range(1, 9):
                            q = inv @ cam.location.lerp(tgt, k * 0.08)
                            if min(bx) < q.x < max(bx) and min(by) < q.y < max(by) and min(bz) < q.z < max(bz):
                                near = True
                                break
                ob.hide_render = near
        p = out / "previews" / f"{'night_' if NIGHT else ''}{v['name']}.png"
        sc.render.filepath = str(p)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        log(f"rendered {p.name} in {time.time() - t:.0f} s")
        shots.append(str(p))
    return shots


def _catmull(pts, t):
    """A point on a Catmull-Rom curve through pts, t from 0 to 1 over the whole curve."""
    n = len(pts) - 1
    if n <= 0:
        return Vector(pts[0])
    u = min(max(t, 0.0), 1.0) * n
    i = min(int(u), n - 1)
    f = u - i
    p0, p1, p2, p3 = (Vector(pts[max(i - 1, 0)]), Vector(pts[i]), Vector(pts[i + 1]), Vector(pts[min(i + 2, n)]))
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def render_flythrough(spec, cam, out: Path, samples: int):
    """A drone shot along spec["keys"] ({loc, look_at, lens}), eased in and out, one JPEG a frame."""
    sc = bpy.context.scene
    d = out / "shots" / spec["name"] if spec.get("frames") and spec.get("name") else out / "flythrough"
    d.mkdir(parents=True, exist_ok=True)
    rng_ = spec.get("frame_range")   # [first, end): finish a shot that was cut short
    if not rng_:
        for f in d.glob("f_*.jpg"):
            f.unlink()
    sc.cycles.samples = samples
    sc.render.use_persistent_data = True   # keep the scene's BVH and textures between frames
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    frames = spec.get("frames")   # a shot from terrakiln.shots: the camera for every frame
    keys = spec.get("keys") or frames
    n = len(frames) if frames else int(spec.get("fps", 24) * spec.get("seconds", 10))
    locs = [k["loc"] for k in keys]
    looks = [k["look_at"] for k in keys]
    lens = [(k.get("lens", 28), 0, 0) for k in keys]
    # a street camera can pass where a prop stands: hide the props that stand right on the
    # camera's path for the whole shot, as the still previews do around their lens
    path_xy = [_catmull(locs, k / 40.0).xy for k in range(41)]
    for ob in bpy.data.objects:
        if ob.get("tk_prop"):
            pxy = Vector(ob.matrix_world.translation[:2])
            ob.hide_render = ob.get("tk_kind") not in ("traffic", "train", "boat") and \
                min((pxy - q).length for q in path_xy) < 4.0
    # moving life: cars, buses, trains and boats drive forward along their heading (m/s)
    speed = {"traffic": 9.0, "train": 10.0, "boat": 3.0}
    speed.update(spec.get("speeds") or {})
    fps = float(spec.get("fps", 24))
    movers = []
    for ob in bpy.data.objects:
        k = ob.get("tk_kind")
        if ob.get("tk_prop") and k in speed and speed[k] > 0:
            h = ob.rotation_euler.z
            pth = None
            if ob.get("tk_path") is not None and len(ob["tk_path"]) >= 6:
                a_ = np.asarray(list(ob["tk_path"]), dtype=np.float64).reshape(-1, 3)
                pth = (a_, np.r_[0, np.cumsum(np.hypot(*np.diff(a_[:, :2], axis=0).T))])
            movers.append((ob, ob.location.copy(), math.cos(h) * speed[k], math.sin(h) * speed[k], pth,
                           speed[k], h))
    ease = spec.get("ease", True)
    t0 = time.time()
    # each mover keeps its own distance driven; a car with another just ahead of it in its lane
    # or across a junction waits, so traffic queues instead of driving through itself
    first = spec.get("start_frame", 0) + (rng_[0] if rng_ else 0)
    vel = np.array([m[5] / fps for m in movers])
    # a car whose lane ends waits there, at the stop line before the junction
    ends = np.array([m[4][1][-1] if m[4] is not None else np.inf for m in movers])
    prog = np.minimum(vel * first, ends)

    def place(dists):
        P = np.zeros((len(movers), 2)); Hh = np.zeros(len(movers)); Z = np.zeros(len(movers))
        for k, (ob, p0, vx, vy, pth, v, h0) in enumerate(movers):
            if pth is None:
                t_ = dists[k] / max(v, 1e-6)
                P[k] = (p0.x + vx * t_, p0.y + vy * t_); Hh[k] = h0; Z[k] = p0.z
                continue
            a_, sd = pth
            dd = dists[k]
            if dd <= sd[-1]:
                P[k] = (np.interp(dd, sd, a_[:, 0]), np.interp(dd, sd, a_[:, 1]))
                Z[k] = np.interp(dd, sd, a_[:, 2])
                d2 = min(dd + 2.0, sd[-1]); d1 = max(d2 - 4.0, 0.0)
                hx = np.interp(d2, sd, a_[:, 0]) - np.interp(d1, sd, a_[:, 0])
                hy = np.interp(d2, sd, a_[:, 1]) - np.interp(d1, sd, a_[:, 1])
                Hh[k] = math.atan2(hy, hx) if (hx or hy) else h0
            else:
                hh = math.atan2(a_[-1, 1] - a_[-2, 1], a_[-1, 0] - a_[-2, 0])
                e = dd - sd[-1]
                P[k] = (a_[-1, 0] + math.cos(hh) * e, a_[-1, 1] + math.sin(hh) * e); Z[k] = a_[-1, 2]; Hh[k] = hh
        return P, Hh, Z

    # who queues, and how far ahead and to the side they keep clear (cars and buses, boats)
    clear = {"traffic": (6.0, 2.3), "boat": (90.0, 22.0)}
    road = np.array([m[0].get("tk_kind") in clear for m in movers])
    reach = np.array([clear.get(m[0].get("tk_kind"), (0, 0))[0] for m in movers])
    width = np.array([clear.get(m[0].get("tk_kind"), (0, 0))[1] for m in movers])
    kinds = np.array([m[0].get("tk_kind") or "" for m in movers])
    for i in range(*(rng_ or (0, n))):
        if i > (rng_[0] if rng_ else 0):
            want = np.minimum(prog + vel, ends)
            P, Hh, _ = place(want)
            idx = np.where(road)[0]
            if len(idx) > 1:
                Q = P[idx]; dx = Q[None, :, 0] - Q[:, None, 0]; dy = Q[None, :, 1] - Q[:, None, 1]
                c, s_ = np.cos(Hh[idx])[:, None], np.sin(Hh[idx])[:, None]
                ahead = dx * c + dy * s_; side = np.abs(-dx * s_ + dy * c)
                hit = (ahead > 0.5) & (ahead < reach[idx][:, None]) & (side < width[idx][:, None])
                # crossing a junction: another vehicle close in front, going across, also stops us
                Hc = Hh[idx]
                cross = np.abs(np.cos(Hc[:, None] - Hc[None, :])) < 0.75
                dist = np.hypot(dx, dy)
                hit |= cross & (ahead > 1.0) & (dist < 0.9 * reach[idx][:, None])
                # when two would wait for each other, one of them goes first so neither is stuck
                both = hit & hit.T
                order = np.arange(len(idx))
                hit &= ~(both & (order[:, None] < order[None, :]))
                hit &= kinds[idx][:, None] == kinds[idx][None, :]
                np.fill_diagonal(hit, False)
                blocked = np.zeros(len(movers), bool); blocked[idx] = hit.any(1)
            else:
                blocked = np.zeros(len(movers), bool)
            prog = np.where(blocked, prog, want)
        P, Hh, Z = place(prog)
        for k, m in enumerate(movers):
            m[0].location = (float(P[k, 0]), float(P[k, 1]), float(Z[k]))
            if m[4] is not None:
                m[0].rotation_euler = (0, 0, float(Hh[k]))
        if frames:
            cam.location = Vector(frames[i]["loc"])
            dv = Vector(frames[i]["look_at"]) - cam.location
            cam.data.lens = frames[i]["lens"]
        else:
            t = i / max(n - 1, 1)
            if ease:
                t = t * t * (3 - 2 * t)   # ease in and out
            cam.location = _catmull(locs, t)
            dv = _catmull(looks, t) - cam.location
            cam.data.lens = _catmull(lens, t).x
        cam.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()
        dist = dv.length
        ms = sc.world.mist_settings
        ms.start, ms.depth = max(40.0, dist * 0.9), max(900.0, dist * 2.5)
        sc.render.filepath = str(d / f"f_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if i % 20 == 0:
            log(f"flythrough frame {i + 1}/{n} ({(time.time() - t0) / (i + 1):.0f} s a frame)")
    log(f"flythrough: {n} frames in {time.time() - t0:.0f} s")
    return str(d)


def add_shot_camera(spec):
    """The shot as an animated camera in the scene (saved in the .blend): a keyframe a frame for
    position, aim and lens, the scene's frame rate and range set to the shot."""
    sc = bpy.context.scene
    cd = bpy.data.cameras.new(f"Shot {spec['name']}")
    cd.sensor_width, cd.clip_start, cd.clip_end = 36.0, 0.5, 6000.0
    ob = bpy.data.objects.new(f"Shot {spec['name']}", cd)
    sc.collection.objects.link(ob)
    prev = None
    for i, fr in enumerate(spec["frames"]):
        ob.location = Vector(fr["loc"])
        e = (Vector(fr["look_at"]) - ob.location).to_track_quat("-Z", "Y").to_euler()
        if prev is not None:
            e.make_compatible(prev)   # no flips from one frame to the next
        prev = e
        ob.rotation_euler = e
        cd.lens = fr["lens"]
        ob.keyframe_insert("location", frame=i + 1)
        ob.keyframe_insert("rotation_euler", frame=i + 1)
        cd.keyframe_insert("lens", frame=i + 1)
    sc.render.fps = int(spec.get("fps", 24))
    sc.frame_start, sc.frame_end = 1, len(spec["frames"])
    sc.camera = ob
    log(f"shot camera '{spec['name']}': {len(spec['frames'])} frames")
    return ob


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
    ap.add_argument("--night", action="store_true", help="night previews: lit windows, street lights, glowing signs")
    ap.add_argument("--markers", help="markers.json to export as markers.glb")
    ap.add_argument("--flythrough", help="flythrough.json: {fps, seconds, keys: [{loc, look_at, lens}]}")
    ap.add_argument("--fly-samples", type=int, default=10)
    ap.add_argument("--light", help="lighting as JSON: sky_path, sun_energy, sun_color, sky_strength, haze")
    ap.add_argument("--kit", action="store_true", help="also write the engine kit export (kit/: plain GLBs and placements)")
    ap.add_argument("--kit-only", action="store_true", help="only the engine kit export: no web chunks, renders or .blend")
    a = ap.parse_args(argv)
    global PHOTOS, NIGHT, TEX_SCALE
    PHOTOS = Path(a.photos)
    NIGHT = a.night
    chunks, pack, out = Path(a.chunks), Path(a.pack), Path(a.out)
    try:  # a region pack can draw a scan smaller or larger (New York brick is finer than Lagos plaster)
        TEX_SCALE = json.loads((pack / "pack.json").read_text()).get("texture_scale", {}) or {}
    except Exception:  # noqa: BLE001
        TEX_SCALE = {}
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reset()
    if a.kit_only:
        a.kit, a.no_render, a.blend = True, True, False
    man, built = build(chunks, pack, out, lods=(0,) if a.no_export and not a.kit else LODS,
                       instancing=a.no_export and not a.kit)
    log(f"scene built in {time.time() - t0:.1f} s, {len(bpy.data.objects)} objects")
    result = {"chunks": [], "previews": []}
    if not a.no_render:
        w, h = (int(x) for x in a.res.split("x"))
        cam = setup_render(a.samples, (w, h), Path(a.pack) / "sky.hdr", json.loads(a.light) if a.light else None)
        ctx = add_context_ground(man, Path(a.pack))
        if a.night:
            setup_night(markers=json.loads(Path(a.markers).read_text()) if a.markers and Path(a.markers).exists() else None,
                        night=man.get("night"))
        views = json.loads(Path(a.views).read_text()) if a.views else default_views(man)
        if a.only_views:
            views = [v for v in views if v["name"] in a.only_views]
        result["previews"] = render_views(views, cam, out)
        if a.flythrough and Path(a.flythrough).exists():
            result["flythrough"] = render_flythrough(json.loads(Path(a.flythrough).read_text()), cam, out, a.fly_samples)
        bpy.data.objects.remove(ctx, do_unlink=True)
    if a.blend:
        if a.flythrough and Path(a.flythrough).exists():
            fs = json.loads(Path(a.flythrough).read_text())
            if fs.get("frames"):
                add_shot_camera(fs)
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "district.blend"), compress=True)
        log("saved district.blend")
    if a.kit:
        game_materials(built)
        result["kit"] = export_kit(built, out)
    if not a.no_export and not a.kit_only:
        t = time.time()
        if not a.kit:
            game_materials(built)
        result["chunks"] = export_chunks(built, out)
        if a.markers and Path(a.markers).exists():
            result["markers"] = export_markers(Path(a.markers), out)
        log(f"exported {len(result['chunks'])} GLB files in {time.time() - t:.1f} s, "
            f"{sum(c['bytes'] for c in result['chunks']) / 1e6:.1f} MB")
    (out / "build_result.json").write_text(json.dumps(result, indent=1))
    log(f"done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
