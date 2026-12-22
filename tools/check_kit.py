"""Check an engine kit export: load it the way an engine does (measure the importer's axes from
axes.glb, load the chunk GLBs, place every prop from area.json) with Blender's own glTF importer,
and render one view. Render the same view from district.blend and the two pictures should match.

    python3 tools/check_kit.py ~/.terrakiln/areas/<slug>/build/kit out.png '{"loc": [x, y, z], "look_at": [x, y, z], "lens": 24}'

(loc and look_at in the area's metres, X east, Y north, Z up, as in build/views.json)

With CHECK_TRAFFIC=<traffic.json> (and CHECK_SECONDS, default 40) it also drives the traffic with
terrakiln/traffic_sim.py for that long and places every vehicle where a player would draw it.
"""
import json, os, sys, math
from pathlib import Path
import bpy
from mathutils import Matrix, Vector
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terrakiln/kits/unreal/Content/Python"))
import terrakiln_math as tm

kit, out = Path(sys.argv[-3]), Path(sys.argv[-2])
cam_spec = json.loads(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
meta = json.loads((kit / "area.json").read_text())

def imp(p):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(p))
    return [o for o in bpy.data.objects if o not in before]

# probe
obs = imp(kit / "axes.glb")
me = [o for o in obs if o.type == "MESH"][0]
pts = [list(me.matrix_world @ v.co) for v in me.data.vertices]
M = tm.axes_from_probe(pts)
print("axes", M)
bpy.data.batch_remove(obs)
protos = []
for m in meta["models"]:
    obs = imp(kit / m["file"])
    mesh = [o for o in obs if o.type == "MESH"]
    protos.append(mesh[0].data if mesh else None)
    bpy.data.batch_remove(obs)
poses = []
if os.environ.get("CHECK_TRAFFIC"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from terrakiln.kits import link_traffic
    from terrakiln.traffic_sim import Traffic
    doc = link_traffic(meta, json.loads(Path(os.environ["CHECK_TRAFFIC"]).read_text()))
    t = Traffic(doc)
    for _ in range(int(float(os.environ.get("CHECK_SECONDS", 40)) * 10)):
        t.step(0.1)
    ms = [v["m"] for v in doc["vehicles"]] + [tr["m"] for tr in doc["trains"] for _ in tr["cars"]]
    for m, (_, p, h) in zip(ms, t.poses()):
        poses.append({"m": m, "p": [p[0], p[1] + 0.05, p[2]], "q": [0.0, math.sin(h / 2), 0.0, math.cos(h / 2)]})
    print("traffic placed:", len(poses))
for ch in meta["chunks"] + [{"props": poses}]:
    if ch.get("lod0"):
        imp(kit / ch["lod0"])
    for pl in ch["props"]:
        if protos[pl["m"]] is None or pl.get("moving"):
            continue
        loc, xa, za, sc = tm.place(M, pl)
        xa, za = Vector(xa), Vector(za)
        ya = za.cross(xa)
        R = Matrix((xa, ya, za)).transposed()
        o = bpy.data.objects.new("p", protos[pl["m"]])
        bpy.context.scene.collection.objects.link(o)
        o.matrix_world = Matrix.LocRotScale(Vector(loc), R.to_quaternion(), Vector(sc))
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = 16; sc.cycles.device = "CPU"
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
w = bpy.data.worlds.new("w"); sc.world = w; w.color = (0.6, 0.7, 0.85)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.rotation_euler = (math.radians(40), 0, math.radians(30)); sun.data.energy = 4
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.location = cam_spec["loc"]; cam.data.lens = cam_spec.get("lens", 28)
d = Vector(cam_spec["look_at"]) - Vector(cam_spec["loc"])
cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
cam.data.clip_end = 5000
sc.render.filepath = str(out)
bpy.ops.render.render(write_still=True)
print("rendered", out)
