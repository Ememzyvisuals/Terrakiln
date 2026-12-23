# Engine starter kits: Godot, Unity and Unreal

One command turns a built place into a project you open and play:

```bash
terrakiln build lagos-surulere --no-render     # once, as usual
terrakiln kit lagos-surulere godot             # or unity, unreal, all
```

The project lands in `~/.terrakiln/areas/<slug>/build/kits/<engine>/`. Pass `--out` to put it somewhere else, or to add a place to a project you already have: the kit copies its scripts and the place's files and leaves everything else alone. The newest place you add is the one that opens first.

## What every kit gets

| | |
|---|---|
| Chunks | each 200 m chunk as four plain GLBs: full detail (`lod0`), then simple (`lod1`), plain (`lod2`) and blocks (`lod3`) for the distance |
| Fades | the levels cross-fade: visibility ranges with a dithered fade in Godot, a LODGroup with cross-fade in Unity, LOD screen sizes in Unreal |
| Windows | close up, window frames, bars and louvres are shared parts placed as instances; far walls draw their windows from a window picture, and in Godot with `facade.gdshader`, which gives each window its own look, a room behind the glass and lights at night (set `night` on the world node) |
| Props | each prop model once, then every tree, pole, stall, car and sign placed as an instance |
| Streaming | the three far levels everywhere, full detail loads near the camera and unloads behind it |
| Collision | full-detail chunks collide, so a character or car can stand on the roads and hit walls |
| Traffic | cars, buses, danfos and kekes drive the road network in their lanes, queue and give way at junctions, trains run their lines |
| Free camera | right mouse to look, W A S D to move, Q and E for down and up, Shift for speed |

Engine files are plain glTF: textures inside each GLB, no meshopt compression and no GPU-instancing extension, because Godot and Unreal do not read those. Instancing happens in the engine instead (MultiMesh in Godot, GPU instancing in Unity, Hierarchical Instanced Static Meshes in Unreal). The shared window parts are props of kind `win_part`; Unity draws them straight from matrices with `Graphics.RenderMeshInstanced`, since there are tens of thousands.

## Godot 4.3 or newer

1. `terrakiln kit <slug> godot`
2. Open the folder in Godot (Import, pick `project.godot`). The first open imports the GLBs, which takes a minute for a big district.
3. Press Play.

The `Terrakiln` node in `main.tscn` has the settings: which place, the near and prop distances, collisions on or off. `terrakiln_kit/world.gd` is the streamer, `terrakiln_kit/traffic.gd` the traffic.

## Unity 2022.3 or Unity 6

1. `terrakiln kit <slug> unity`
2. Open the folder in Unity Hub (Add, pick the folder). Unity fetches glTFast, the glTF loader, from its package registry.
3. Press Play in any scene. If the scene has no `TerrakilnWorld`, one is added with a camera, a sun and the traffic.

The place sits in `Assets/StreamingAssets/Terrakiln/<slug>/` and loads at run time, so a build carries it as it is. To set things up by hand, add `TerrakilnWorld` and `TerrakilnTraffic` to an object in your own scene. Works with the built-in pipeline, URP and HDRP (glTFast picks the right shaders).

## Unreal Engine 5.4 or newer

1. `terrakiln kit <slug> unreal`
2. Open `TerrakilnUnreal.uproject`. It needs no C++ compiler: the import is a Python editor script.
3. In the editor menu bar: Terrakiln > Import place. A progress bar shows each prop model and chunk.
4. Press Play.

Assets go to `/Game/Terrakiln/<slug>/`, actors to the `Terrakiln/<slug>` folder in the Outliner. The three far levels become LODs 1 to 3 of each chunk mesh, so Unreal switches them by itself (no dithered fade: that needs a material with Dithered LOD Transition on). Traffic is baked into a looping Level Sequence (one minute by default, `SECONDS` in `terrakiln_traffic.py`), so it plays in any project without code. Terrakiln > Rebuild traffic makes it again.

## Using your own project

The kits only need their scripts and the place folder, so drop them into an existing game:

| Engine | Scripts | Place |
|---|---|---|
| Godot | `terrakiln_kit/` | `terrakiln/<slug>/` and `terrakiln/areas.json` |
| Unity | `Packages/com.terrakiln.world/` | `Assets/StreamingAssets/Terrakiln/<slug>/` |
| Unreal | `Content/Python/terrakiln_*.py` | `TerrakilnData/<slug>/` |

## The files, for your own engine

`area.json` describes the place. Every position is in glTF metres (X east, Y up, Z south) around the area's centre, which is `origin_lonlat`.

```json
{ "format": "terrakiln-kit/1", "slug": "lagos-surulere", "origin_lonlat": [3.3587, 6.4985],
  "axes": "axes.glb",
  "models": [{ "file": "props/palm_a.glb", "kind": "tree" }],
  "chunks": [{ "id": "c0_0", "bounds": [-275, -280, -75, -80], "centre": [-175, 0, 180],
               "lod0": "meshes/c0_0_lod0.glb", "lod1": "meshes/c0_0_lod1.glb",
               "lod2": "meshes/c0_0_lod2.glb", "lod3": "meshes/c0_0_lod3.glb",
               "props": [{ "m": 0, "p": [-171.2, 3.1, 152.6], "q": [0, 0.38, 0, 0.92], "s": [1, 1, 1], "far": true }] }],
  "traffic": "traffic.json" }
```

`axes.glb` is a probe: its corners sit 1, 2 and 3 m along glTF X, Y and Z. Import it with your engine's glTF importer and read where they landed: that is the map from glTF space to your engine's space, scale included. Apply it to every position, and as `M R M^-1` to every rotation, and props will line up with the chunk meshes whatever your importer's axis rule. `traffic.json` is described in [traffic.md](traffic.md).
