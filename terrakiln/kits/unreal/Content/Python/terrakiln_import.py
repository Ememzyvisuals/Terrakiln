"""Import a Terrakiln place into the open level: Terrakiln > Import place.

What it does:
  1. imports axes.glb and works out how Unreal's glTF importer turns glTF axes (see terrakiln_math)
  2. imports each chunk's four levels of detail (lod0 full, lod1 simple, lod2 plain, lod3 blocks),
     sets lod1 to lod3 as the far LODs of lod0, and uses the mesh itself for collision, so a
     character or a car can stand on the roads and hit the walls
  3. imports each prop model once and places every prop as an instance (one Hierarchical
     Instanced Static Mesh per model per chunk), so tens of thousands of props stay cheap
  4. builds the moving traffic (see terrakiln_traffic) when the place has traffic.json
Assets go to /Game/Terrakiln/<place>/. Running it again replaces the place.
"""
from __future__ import annotations

import json
import os

import unreal

import terrakiln_math as tm

DATA = os.path.join(unreal.Paths.project_dir(), "TerrakilnData")


def _log(msg):
    unreal.log("Terrakiln: " + msg)


def _import(path, dest):
    """Import one GLB into its own folder (names inside different GLBs can repeat). Returns its static meshes."""
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", path)
    task.set_editor_property("destination_path", dest)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    out = []
    for p in task.get_editor_property("imported_object_paths") or []:
        a = unreal.load_asset(p)
        if isinstance(a, unreal.StaticMesh):
            out.append(a)
    if not out:   # some importers report no paths: look in the folder
        for p in unreal.EditorAssetLibrary.list_assets(dest, recursive=True):
            a = unreal.load_asset(p)
            if isinstance(a, unreal.StaticMesh):
                out.append(a)
    return out


def _axes(area_dir, dest):
    meshes = _import(os.path.join(area_dir, "axes.glb"), dest + "/_axes")
    if meshes:
        try:
            got = unreal.ProceduralMeshLibrary.get_section_from_static_mesh(meshes[0], 0, 0)
            verts = got[0]
            m = tm.axes_from_probe([[v.x, v.y, v.z] for v in verts])
            if m:
                _log("importer axes measured from axes.glb")
                return m
        except Exception as ex:   # noqa: BLE001
            _log(f"could not read axes.glb back ({ex}): using the standard glTF rule")
    return tm.FALLBACK


def _vec(v):
    return unreal.Vector(v[0], v[1], v[2])


def _transform(m, pl):
    loc, xa, za, sc = tm.place(m, pl)
    rot = unreal.MathLibrary.make_rot_from_xz(_vec(xa), _vec(za))
    return unreal.Transform(_vec(loc), rot, _vec(sc))


def _add_hism(actor, mesh, transforms, cull):
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    root = sds.k2_gather_subobject_data_for_instance(actor)[0]
    handle, _ = sds.add_new_subobject(unreal.AddNewSubobjectParams(
        parent_handle=root, new_class=unreal.HierarchicalInstancedStaticMeshComponent))
    data = unreal.SubobjectDataBlueprintFunctionLibrary.get_data(handle)
    comp = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(data)
    comp.set_editor_property("static_mesh", mesh)
    comp.set_editor_property("instance_end_cull_distance", int(cull))
    comp.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
    comp.add_instances(transforms, False, True)
    return comp


def run(only_traffic=False):
    idx = os.path.join(DATA, "areas.json")
    if not os.path.exists(idx):
        unreal.log_error("Terrakiln: no place in TerrakilnData. Run `terrakiln kit <slug> unreal --out <this project>`.")
        return
    slug = json.load(open(idx))["areas"][0]
    area_dir = os.path.join(DATA, slug)
    meta = json.load(open(os.path.join(area_dir, "area.json")))
    dest = f"/Game/Terrakiln/{slug}"
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    m = _axes(area_dir, dest)
    if only_traffic:
        import terrakiln_traffic
        terrakiln_traffic.build(meta, area_dir, dest, m)
        return
    for a in actors.get_all_level_actors():   # running it again replaces the place
        if a.get_folder_path() and str(a.get_folder_path()).startswith(f"Terrakiln/{slug}"):
            actors.destroy_actor(a)
    sms = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    models = []
    with unreal.ScopedSlowTask(len(meta["models"]) + len(meta["chunks"]), "Terrakiln: importing " + slug) as task:
        task.make_dialog(True)
        for mdl in meta["models"]:
            task.enter_progress_frame(1, "prop " + mdl["file"])
            stem = os.path.splitext(os.path.basename(mdl["file"]))[0]
            got = _import(os.path.join(area_dir, mdl["file"]), f"{dest}/props/{stem}")
            models.append(got[0] if got else None)
        for ch in meta["chunks"]:
            if task.should_cancel():
                break
            task.enter_progress_frame(1, "chunk " + ch["id"])
            near = _import(os.path.join(area_dir, ch["lod0"]), f"{dest}/chunks/{ch['id']}_lod0") if ch.get("lod0") else []
            if not near:
                continue
            sm = near[0]
            n_lods = 1
            for k in (1, 2, 3):
                if not ch.get(f"lod{k}"):
                    break
                far = _import(os.path.join(area_dir, ch[f"lod{k}"]), f"{dest}/chunks/{ch['id']}_lod{k}")
                if not far:
                    break
                sms.set_lod_from_static_mesh(sm, k, far[0], 0, True)
                n_lods += 1
            if n_lods > 1:
                # a chunk is 200 m across: full detail while it fills much of the screen, blocks
                # only far off (screen size = the chunk's share of the screen height)
                sizes = [1.0, 0.45, 0.18, 0.07][:n_lods]
                try:
                    sm.set_editor_property("auto_compute_lod_screen_size", False)
                    sms.set_lod_screen_sizes(sm, sizes)
                except Exception as ex:   # noqa: BLE001  (an engine without this call keeps auto sizes)
                    _log(f"LOD screen sizes left automatic ({ex})")
            body = sm.get_editor_property("body_setup")
            if body:
                body.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
            unreal.EditorAssetLibrary.save_loaded_asset(sm)
            a = actors.spawn_actor_from_object(sm, unreal.Vector(0, 0, 0))
            a.set_actor_label(f"{ch['id']}")
            a.set_folder_path(f"Terrakiln/{slug}/chunks")
            groups = {}
            for pl in ch["props"]:
                if pl.get("moving"):
                    continue   # cars, buses and trains: the traffic sequence drives them
                groups.setdefault((pl["m"], bool(pl.get("far"))), []).append(_transform(m, pl))
            if not groups:
                continue
            pa = actors.spawn_actor_from_class(unreal.Actor, unreal.Vector(0, 0, 0))
            pa.set_actor_label(f"{ch['id']}_props")
            pa.set_folder_path(f"Terrakiln/{slug}/props")
            for (mi, far), ts in groups.items():
                mesh = models[mi] if mi < len(models) else None
                if mesh is None:
                    continue
                try:
                    _add_hism(pa, mesh, ts, 140000 if far else 32000)
                except Exception as ex:   # noqa: BLE001  (older engines: one actor per prop)
                    _log(f"instanced props not available ({ex}): placing separate actors")
                    for t in ts:
                        o = actors.spawn_actor_from_object(mesh, t.translation)
                        o.set_actor_transform(t, False, False)
                        o.set_folder_path(f"Terrakiln/{slug}/props")
    if meta.get("traffic"):
        import terrakiln_traffic
        terrakiln_traffic.build(meta, area_dir, dest, m)
    _log(f"{slug}: {len(meta['chunks'])} chunks and {sum(len(c['props']) for c in meta['chunks'])} props placed")
