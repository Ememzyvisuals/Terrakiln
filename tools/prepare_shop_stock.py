"""Real 3D stock for open shops: stocked shelf units for the back of a shop and garments hung
outside on the pillars, in place of photos of stock.

Run with Blender's Python (bpy as a module works too):
    python3 tools/prepare_shop_stock.py --objaverse DIR

DIR holds the Objaverse GLBs named <uid>.glb. Every model is cleaned in Blender: joined, cut to a
game budget, turned so its front faces +X, scaled to real size and set with its origin at the
bottom centre. The shelf units come out about 0.5 m deep so they stand against a shop's back wall.
The cloth units are an empty timber shelf filled with stacks of folded cloth, each stack in its
own colours, and the hanging garments are shirts on hangers in market colours.
"""
import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_region_props import bounds, find, load, reset, save  # noqa: E402

PACK = "lagos"   # the base pack: every other pack draws its props from it too

SHELF_JARS = "15db5f6f195c4995898af1b0ce431f80"     # convenience shelves: jars, tins, packets
SHELF_BOXES = "4aeb9d62cde942a9804172af11321d2c"    # wall shelving of boxed goods
SHELF_SWEETS = "5654857659264accabbf9d45c298b8e0"   # sweets and chocolate gondola end
SHELF_PANTRY = "0593225a916e4641b2be059968324264"   # a plank of jars and tins
BOXES = "5d3d508061e544739e37c685af235684"          # a pile of cardboard cartons
SHELF_TIMBER = "f3c394c283214605ab79d00d61017736"   # a timber shelf unit (its bottles are dropped)
FOLDED = "ca4932da28ea495db1f9969807d9c107"         # a stack of folded clothes
SHIRT = "5263eaaaed8041ef8413746306284bb8"          # a T-shirt on a hanger

# cloth as it is sold in a Lagos market: indigo, wax-print reds and yellows, lace whites, greens
CLOTH = ["#1d2f6b", "#b3261e", "#e0a422", "#1f6b3a", "#6b2a6b", "#d9d2c3", "#e56a1f", "#20646e",
         "#8c1c3a", "#f2e2b0", "#3a3a3a", "#c94f7c"]


def decimate(ob, budget):
    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    if tris <= budget:
        return
    bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("dec", "DECIMATE")
    m.ratio = budget / tris
    bpy.ops.object.modifier_apply(modifier=m.name)


def loaded(folder, uid, drop=()):
    """Import one model and join it, leaving anything already in the scene alone."""
    keep = set(bpy.data.objects)
    objs = load(find(folder, uid))
    for o in list(objs):
        names = " ".join([o.name.lower()] + [s.material.name.lower() for s in o.material_slots if s.material])
        if any(w in names for w in drop):
            bpy.data.objects.remove(o, do_unlink=True)
            objs.remove(o)
    for o in bpy.data.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    mw = ob.matrix_world.copy()
    ob.parent = None
    ob.matrix_world = mw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.data.objects):
        if o is not ob and o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    return ob


def front_to_x(ob, turn=90):
    """Imported models face -Y; the kit convention is +X out of the wall."""
    ob.data.transform(Matrix.Rotation(math.radians(turn), 4, "Z"))
    ob.data.update()


def to_size(ob, height=None, width=None):
    mn, mx = bounds(ob)
    d = mx - mn
    k = height / d.z if height else width / d.y
    ob.data.transform(Matrix.Scale(k, 4))
    mn, mx = bounds(ob)
    ob.data.transform(Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))))
    ob.data.update()


def paint(ob, cols, rng):
    """Give each cloth material of a copy its own colour."""
    for i, s in enumerate(ob.material_slots):
        if not s.material:
            continue
        m = s.material.copy()
        s.material = m
        bs = m.node_tree.nodes.get("Principled BSDF") if m.use_nodes else None
        if not bs:
            continue
        for l in list(bs.inputs["Base Color"].links):
            m.node_tree.links.remove(l)
        h = cols[int(rng.integers(len(cols)))] if hasattr(rng, "integers") else rng.choice(cols)
        r, g, b = (int(h[k:k + 2], 16) / 255 for k in (1, 3, 5))
        lin = tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in (r, g, b))
        bs.inputs["Base Color"].default_value = (*lin, 1)
        bs.inputs["Roughness"].default_value = 0.85
        bs.inputs["Metallic"].default_value = 0.0


def plank_levels(ob, zmin=0.25):
    """Heights of the shelf boards: the z values where many upward faces sit."""
    counts = {}
    for p in ob.data.polygons:
        if p.normal.z > 0.9 and p.area > 1e-4:
            z = round(p.center.z, 2)
            counts[z] = counts.get(z, 0) + p.area
    top = max(counts.values()) if counts else 0
    levels = sorted(z for z, a in counts.items() if a > 0.25 * top and z > zmin)
    out = []
    for z in levels:
        if not out or z - out[-1] > 0.2:
            out.append(z)
    return out


def single(folder, uid, name, height=None, width=None, budget=12000, drop=(), turn=90):
    reset()
    ob = loaded(folder, uid, drop)
    front_to_x(ob, turn)
    to_size(ob, height=height, width=width)
    decimate(ob, budget)
    save(ob, PACK, name)


def provisions(folder):
    """A provisions shop's back: cartons on the floor and a board of jars and tins above."""
    reset()
    box = loaded(folder, BOXES)
    front_to_x(box)
    to_size(box, width=1.6)
    shelf = loaded(folder, SHELF_PANTRY)
    front_to_x(shelf)
    to_size(shelf, width=1.9)
    shelf.data.transform(Matrix.Translation(Vector((0, 0, 0.95))))
    for o in bpy.data.objects:
        o.select_set(o in (box, shelf))
    bpy.context.view_layer.objects.active = shelf
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    to_size(ob, height=ob.dimensions.z)
    decimate(ob, 14000)
    save(ob, PACK, "stock_provisions.glb")


def cloth_unit(folder, name, seed, height=2.3, width=1.8):
    """An empty timber shelf filled with stacks of folded cloth, each stack in its own colours."""
    reset()
    rng = random.Random(seed)
    shelf = loaded(folder, SHELF_TIMBER, drop=("bottle", "cap", "glass", "standardsurface6", "standardsurface7",
                                               "standardsurface10"))
    front_to_x(shelf)
    to_size(shelf, height=height)
    mn, mx = bounds(shelf)
    k = width / (mx.y - mn.y)
    shelf.data.transform(Matrix.Diagonal((1.0, k, 1.0, 1.0)))
    shelf.data.update()
    mn, mx = bounds(shelf)
    levels = [0.02 + mn.z] + plank_levels(shelf)
    levels = sorted(set(round(z, 2) for z in levels))
    depth = mx.x - mn.x
    parts = [shelf]
    proto = loaded(folder, FOLDED)
    to_size(proto, width=0.34)
    pmn, pmx = bounds(proto)
    sh = pmx.z - pmn.z
    for li, z in enumerate(levels):
        nxt = levels[li + 1] if li + 1 < len(levels) else mx.z - 0.05
        room = nxt - z - 0.04
        if room < sh * 0.9:
            continue
        y = mn.y + 0.06
        while y + 0.36 < mx.y - 0.04:
            n_high = max(1, int(room / sh))
            n_high = rng.randint(max(1, n_high - 1), n_high)
            for s in range(n_high):
                c = proto.copy()
                c.data = proto.data.copy()
                bpy.context.collection.objects.link(c)
                paint(c, CLOTH, rng)
                c.data.transform(Matrix.Rotation(math.radians(rng.choice((0, 180)) + rng.uniform(-4, 4)), 4, "Z"))
                c.data.transform(Matrix.Translation(Vector((mn.x + depth * 0.5 + rng.uniform(-0.03, 0.03),
                                                            y + 0.17 + rng.uniform(-0.02, 0.02), z + s * sh * 0.98))))
                c.data.update()
                parts.append(c)
            y += 0.36 + rng.uniform(0.0, 0.04)
    bpy.data.objects.remove(proto, do_unlink=True)
    for o in bpy.data.objects:
        o.select_set(o in parts)
    bpy.context.view_layer.objects.active = shelf
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    to_size(ob, height=ob.dimensions.z)
    decimate(ob, 20000)
    save(ob, PACK, name)


def garments(folder, name, seed, rows=2):
    """Shirts on hangers, one above another, the way traders hang them down a shop's pillar."""
    reset()
    rng = random.Random(seed)
    proto = loaded(folder, SHIRT)
    front_to_x(proto)
    to_size(proto, height=0.78)
    decimate(proto, 3000)
    parts = []
    for r in range(rows):
        c = proto.copy()
        c.data = proto.data.copy()
        bpy.context.collection.objects.link(c)
        paint(c, CLOTH, rng)
        c.data.transform(Matrix.Translation(Vector((0.02 * r, rng.uniform(-0.03, 0.03), (rows - 1 - r) * 0.74))))
        c.data.update()
        parts.append(c)
    bpy.data.objects.remove(proto, do_unlink=True)
    for o in bpy.data.objects:
        o.select_set(o in parts)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    to_size(ob, height=ob.dimensions.z)
    save(ob, PACK, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objaverse", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    f = a.objaverse
    jobs = {
        "jars": lambda: single(f, SHELF_JARS, "stock_shelf_jars.glb", height=1.9, budget=14000),
        "boxes": lambda: single(f, SHELF_BOXES, "stock_shelf_boxes.glb", height=2.0, budget=12000),
        "sweets": lambda: single(f, SHELF_SWEETS, "stock_shelf_sweets.glb", height=1.75, budget=8000),
        "provisions": lambda: provisions(f),
        "cloth_a": lambda: cloth_unit(f, "stock_cloth_a.glb", 1),
        "cloth_b": lambda: cloth_unit(f, "stock_cloth_b.glb", 2),
        "cloth_c": lambda: cloth_unit(f, "stock_cloth_c.glb", 3, height=2.1, width=1.5),
        "hang_a": lambda: garments(f, "hang_garments_a.glb", 11),
        "hang_b": lambda: garments(f, "hang_garments_b.glb", 12),
        "hang_c": lambda: garments(f, "hang_garments_c.glb", 13, rows=1),
    }
    for k, fn in jobs.items():
        if not a.only or k in a.only.split(","):
            fn()


if __name__ == "__main__":
    main()
