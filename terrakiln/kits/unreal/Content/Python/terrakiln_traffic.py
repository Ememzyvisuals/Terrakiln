"""Moving traffic for the Unreal kit: Terrakiln > Rebuild traffic (also run by Import place).

Unreal has no Python at game time, so the kit runs the traffic rules here in the editor
(terrakiln_traffic_sim.py, the same rules as every other kit) and bakes a loop into a Level
Sequence: one movable static mesh actor per car, bus and train car, keyed ten times a second.
A Level Sequence Actor plays it on loop from the start of play. Rebuild it any time for a new
loop; change SECONDS for a longer one.
"""
from __future__ import annotations

import json
import math
import os

import terrakiln_math as tm
import terrakiln_traffic_sim as sim

SECONDS = 60.0     # length of the loop
RATE = 10          # keys per second
WARM = 30.0        # seconds driven before recording, so traffic has spread out


def heading_quat(h):
    """glTF rotation (x, y, z, w) turning +X by h radians about up (+Y), toward -Z (north)."""
    return [0.0, math.sin(h / 2), 0.0, math.cos(h / 2)]


def bake_poses(doc, seconds=SECONDS, rate=RATE, warm=WARM, seed=7):
    """[(model index, [(position, heading) per key])] for every vehicle and train car, in glTF
    metres. Plain Python, so it runs (and is tested) outside Unreal."""
    t = sim.Traffic(doc, seed)
    models = [v.get("m", 0) for v in doc.get("vehicles", []) if v["lane"] in t.lanes]
    tm_ = [tr.get("m", 0) for tr in doc.get("trains", [])]
    dt = 1.0 / rate
    for _ in range(int(warm * rate)):
        t.step(dt)
    tracks = [(m, []) for m in models]
    for tr, m in zip(t.trains, tm_):
        tracks += [(m, []) for _ in tr.cars]
    for _ in range(int(seconds * rate) + 1):
        poses = t.poses()
        for (m, keys), (_, p, h) in zip(tracks, poses):
            keys.append((p, h))
        t.step(dt)
    return tracks


def _unwrap(vals):
    out, last = [], None
    for v in vals:
        if last is not None:
            while v - last > 180:
                v -= 360
            while v - last < -180:
                v += 360
        out.append(v)
        last = v
    return out


def build(meta, area_dir, dest, m):
    import unreal
    doc = json.load(open(os.path.join(area_dir, meta["traffic"])))
    slug = os.path.basename(area_dir)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for a in actors.get_all_level_actors():   # a new loop replaces the old one
        if a.get_folder_path() and str(a.get_folder_path()).startswith(f"Terrakiln/{slug}/traffic"):
            actors.destroy_actor(a)
    meshes = {}

    def mesh(mi):
        if mi not in meshes:
            stem = os.path.splitext(os.path.basename(meta["models"][mi]["file"]))[0]
            found = None
            for p in unreal.EditorAssetLibrary.list_assets(f"{dest}/props/{stem}", recursive=True):
                a = unreal.load_asset(p)
                if isinstance(a, unreal.StaticMesh):
                    found = a
                    break
            meshes[mi] = found
        return meshes[mi]

    tracks = bake_poses(doc)
    n_frames = int(SECONDS * RATE)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    path = f"{dest}/traffic"
    if unreal.EditorAssetLibrary.does_asset_exist(f"{path}/TerrakilnTraffic"):
        unreal.EditorAssetLibrary.delete_asset(f"{path}/TerrakilnTraffic")
    seq = tools.create_asset("TerrakilnTraffic", path, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
    seq.set_display_rate(unreal.FrameRate(RATE, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(n_frames)
    lin = unreal.MovieSceneKeyInterpolation.LINEAR
    made = 0
    with unreal.ScopedSlowTask(len(tracks), "Terrakiln: baking traffic") as task:
        task.make_dialog(True)
        for i, (mi, keys) in enumerate(tracks):
            if task.should_cancel():
                break
            task.enter_progress_frame(1)
            sm = mesh(mi)
            if sm is None:
                continue
            locs, rots = [], []
            for p, h in keys:
                loc, xa, za, _ = tm.place(m, {"p": [p[0], p[1] + 0.05, p[2]], "q": heading_quat(h)})
                r = unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*xa), unreal.Vector(*za))
                locs.append(loc)
                rots.append((r.roll, r.pitch, r.yaw))
            a = actors.spawn_actor_from_object(sm, unreal.Vector(*locs[0]))
            a.set_actor_label(f"traffic_{i}")
            a.set_folder_path(f"Terrakiln/{slug}/traffic")
            a.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            binding = seq.add_possessable(a)
            sec = binding.add_track(unreal.MovieScene3DTransformTrack).add_section()
            sec.set_range(0, n_frames)
            ch = sec.get_all_channels()
            cols = [[l_[0] for l_ in locs], [l_[1] for l_ in locs], [l_[2] for l_ in locs],
                    _unwrap([r_[0] for r_ in rots]), _unwrap([r_[1] for r_ in rots]), _unwrap([r_[2] for r_ in rots])]
            # a vehicle that leaves at the edge and comes back in elsewhere jumps: hold its last
            # pose up to the jump instead of sliding it across the place
            jump = [math.dist(locs[f], locs[f + 1]) > 3000.0 for f in range(len(locs) - 1)] + [False]
            const = unreal.MovieSceneKeyInterpolation.CONSTANT
            for c, vals in zip(ch[:6], cols):
                for f, val in enumerate(vals):
                    c.add_key(unreal.FrameNumber(f), float(val), 0.0, unreal.SequenceTimeUnit.DISPLAY_RATE,
                              const if jump[f] else lin)
            for c in ch[6:9]:
                c.add_key(unreal.FrameNumber(0), 1.0, 0.0, unreal.SequenceTimeUnit.DISPLAY_RATE, lin)
            made += 1
    unreal.EditorAssetLibrary.save_loaded_asset(seq)
    lsa = actors.spawn_actor_from_class(unreal.LevelSequenceActor, unreal.Vector(0, 0, 0))
    lsa.set_actor_label("Terrakiln traffic")
    lsa.set_folder_path(f"Terrakiln/{slug}/traffic")
    lsa.set_sequence(seq)
    ps = lsa.get_editor_property("playback_settings")
    loop = unreal.MovieSceneSequenceLoopCount()
    loop.set_editor_property("value", -1)
    ps.set_editor_property("loop_count", loop)
    ps.set_editor_property("auto_play", True)
    lsa.set_editor_property("playback_settings", ps)
    unreal.log(f"Terrakiln: traffic loop of {SECONDS:.0f} s baked for {made} vehicles and train cars")
