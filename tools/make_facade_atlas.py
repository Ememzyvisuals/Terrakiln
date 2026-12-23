"""Make the window pictures that far walls wear (facade_* materials).

Far walls (LOD1 and beyond) are flat panels; their material draws the windows from a picture of
4 x 4 windows. That picture is not drawn by hand: this script builds a real wall with Terrakiln's
own close-up windows (openings, aluminium frames, curtains, sills, burglar bars, louvre blades,
AC units), lights it and renders it straight on, so a far wall looks like the near one.

For each window family (glass, glass_bars, louvre, louvre_bars) it writes, into
terrakiln/stylepacks/global/textures/:

  facade_<family>_color.png  daylight colour, white wall (the wall paint tints it in the game);
                             alpha 0 where there is glass, 1 on the wall, frames and bars
  facade_<family>_night.jpg  every window lit from inside, black elsewhere: a shader or the
                             night build lights a share of them

Run with Blender's Python module (pip install bpy):  python tools/make_facade_atlas.py
"""
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from terrakiln import geometry as G  # noqa: E402

import bpy  # noqa: E402

PACK = ROOT / "terrakiln" / "stylepacks" / "lagos"
OUT = ROOT / "terrakiln" / "stylepacks" / "global" / "textures"
BAY, FLOOR, N = 3.1, 3.0, 4          # one atlas cell is one window bay of one floor
PX = 1024

spec = importlib.util.spec_from_file_location("build_scene", ROOT / "terrakiln" / "blender" / "build_scene.py")
BS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BS)


def wall_buf(style: str, lit: bool, seed: int):
    """A 4 x 4 window wall along +x, facing -y, built by the same code as a close-up building."""
    mk = G.BuildingMaker({"street_rules": {}}, None, [], detail=0)
    mk.hero = False
    mk.flats = False
    mk.rules = {}
    mk.kit_spots = []
    rng = np.random.default_rng(seed)
    mk.lrng = np.random.default_rng(seed + 1)
    mk.frng = np.random.default_rng(seed + 2)
    mk.drng = np.random.default_rng(seed + 3)
    mk.krng = np.random.default_rng(seed + 4)
    mk.lit_frac = 1.0 if lit else 0.0
    mk.lit_warm = 0.6
    mk.curtains = style != "glass"
    mk.win_tint = {"glass": G.rgb(G.GLASS_TINTS[0]), "louvre": G.rgb(G.LOUVRE_TINTS[0])}
    buf = G.Buf()
    L = BAY * N
    a, c = np.array([0.0, 0.0]), np.array([L, 0.0])
    u, nrm = np.array([1.0, 0.0]), np.array([0.0, -1.0])
    white = G.rgb("#ffffff")
    trim = G.rgb("#f1ede4")
    for f in range(N):
        # each row its own frame colour, as neighbouring buildings differ
        mk.frame_col = G.rgb(G.FRAME_TINTS[(f + seed) % len(G.FRAME_TINTS)])
        fz = f * FLOOR
        mk._windows(buf, a, c, u, nrm, fz, fz, FLOOR, -1.0, N, style, white, white, trim, 0.0, 0.0, L, f + 1)
    return buf, mk.kit_spots


def build_scene(buf, spots):
    BS.reset()
    BS._protos.clear()
    BS._proto_obs.clear()
    tmp = Path(tempfile.mkdtemp())
    G.save_buf(buf, tmp / "wall.npz")
    for name, pb in G.PARTS.items():
        (tmp / "parts").mkdir(exist_ok=True)
        G.save_buf(pb, tmp / "parts" / f"{name}.npz")
    BS.CHUNKS = tmp
    sc = bpy.context.scene
    ob = BS.mesh_from_npz(tmp / "wall.npz", "wall", PACK)
    sc.collection.objects.link(ob)
    for p in spots:
        me = BS.prop_mesh(p["file"], PACK)
        if me is None:
            continue
        po = bpy.data.objects.new(p["kind"], me)
        po.location = (p["x"], p["y"], p.get("z", 0.0))
        po.rotation_euler = (0, 0, p.get("heading", 0.0))
        sc.collection.objects.link(po)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = BAY * N
    cam.location = (BAY * N / 2, -40.0, FLOOR * N / 2)
    cam.rotation_euler = (math.radians(90), 0, 0)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.resolution_x = PX
    sc.render.resolution_y = int(round(PX * FLOOR / BAY))
    return sc


def light_day(sc):
    mine = sc.camera
    extra = BS.setup_render(32, (sc.render.resolution_x, sc.render.resolution_y))
    sc.camera = mine                      # setup_render makes a camera of its own: keep ours
    bpy.data.objects.remove(extra, do_unlink=True)
    try:
        sc.compositing_node_group = None  # no distance haze on a texture
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"   # a texture, not a photo: no film curve
    sc.view_settings.look = "None"
    sun = bpy.data.objects.get("sun")
    if sun:   # high and from the upper left, so sills and reveals cast short soft shadows
        sun.rotation_euler = (math.radians(35), math.radians(-25), math.radians(15))
        sun.data.energy = 1.6
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22
    sc.cycles.samples = 96


def render(sc, path):
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0


def mask_pass(sc, path):
    """Glass (and the room behind it) black, everything else white: flat emission, no light."""
    keep_dark = ("glass",)   # the panes; curtains, blades and frames stay part of the picture
    for m in bpy.data.materials:
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        dark = m.name.split(".")[0].startswith(keep_dark)
        em.inputs["Color"].default_value = (0, 0, 0, 1) if dark else (1, 1, 1, 1)
        nt.links.new(em.outputs[0], out.inputs[0])
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        o.hide_render = True
    sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    return render(sc, path)


def night_pass(sc, path):
    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        o.hide_render = True
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    return render(sc, path)


def square(img):
    return np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((PX, PX), Image.LANCZOS),
                      dtype=np.float32) / 255.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    BS.NIGHT = False
    for fam in ("glass", "glass_bars", "louvre", "louvre_bars"):
        seed = 11 + len(fam)
        # daylight colour
        G.PARTS.clear()
        buf, spots = wall_buf(fam, lit=False, seed=seed)
        sc = build_scene(buf, spots)
        light_day(sc)
        day = render(sc, tmp / f"{fam}_day.png")
        mask = mask_pass(sc, tmp / f"{fam}_mask.png")
        # the game multiplies this picture by the wall's paint colour, as it does the plaster scan on
        # a near wall: so the wall here is brought to the scan's own average colour, and a far wall
        # is as bright as the near one (the sky would otherwise tint it blue and the sun lift it)
        wall_px = day[..., :3][mask[..., 0] > 0.5]
        scan = np.asarray(Image.open(PACK / "textures" / "plaster_color.jpg").convert("RGB"), np.float32) / 255.0
        target = scan.reshape(-1, 3).mean(0)
        k = target / np.maximum(1e-3, np.median(wall_px, axis=0)) if len(wall_px) else np.ones(3)
        rgb = np.clip(day[..., :3] * k, 0, 1)
        col = np.dstack([rgb, (mask[..., 0] > 0.5).astype(np.float32)])
        Image.fromarray((square(col) * 255).astype(np.uint8), "RGBA").save(OUT / f"facade_{fam}_color.png")
        # night: the same wall with every window lit, in the dark
        G.PARTS.clear()
        BS.NIGHT = True
        buf, spots = wall_buf(fam, lit=True, seed=seed)
        sc = build_scene(buf, spots)
        light_day(sc)
        night = night_pass(sc, tmp / f"{fam}_night.png")
        BS.NIGHT = False
        # only the panes give light: the wall round a lit window caught some of its glow in the
        # render, which would make a whole far wall shine
        glass = (square(np.dstack([mask[..., :3], mask[..., 3:4]]))[..., 0] < 0.5).astype(np.float32)
        glass = np.maximum.reduce([np.roll(np.roll(glass, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        lit = square(night[..., :3]) * glass[..., None]
        Image.fromarray((lit * 255).astype(np.uint8)).save(OUT / f"facade_{fam}_night.jpg", quality=90)
        print(f"facade_{fam}: wall balance {np.round(k, 2)}")


if __name__ == "__main__":
    main()
