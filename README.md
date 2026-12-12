# PlaceForge

Build a real place as a game-ready 3D level. Give it a place name or a bounding box, and PlaceForge pulls open map data and terrain, builds every street and building in Blender, dresses the streets with local props, and exports compressed GLB chunks with levels of detail for three.js, Godot and Unity. Street photos make chosen buildings look like the real ones. An AI agent drives it all through MCP and cleans up the result in Blender.

![Balogun Market, Lagos Island](docs/screenshots/balogun_overview.jpg)

| | |
|---|---|
| ![](docs/screenshots/balogun_street_1.jpg) | ![](docs/screenshots/balogun_market_aerial.jpg) |
| ![](docs/screenshots/balogun_street_2.jpg) | ![](docs/screenshots/balogun_recipe_1.jpg) |

The whole Balogun Market district (about 940 x 830 m, 1,269 buildings) builds in about 7 minutes on a 4-core CPU, with no GPU and no generative model.

## What makes it different

- **Real places, not random cities.** Footprints, roads, bridges, the light rail line, water and terrain come from Overture Maps, OpenStreetMap and Copernicus elevation for anywhere in the world.
- **Real heights, no account.** Building heights come from Google Open Buildings 2.5D (0.5 m satellite height maps) where it covers the area, and JRC GHS-BUILT-H everywhere else. PlaceForge downloads both itself; nobody needs an Earth Engine or other account.
- **Procedural where it can be, assets where it should be.** Buildings are generated from their real footprints (floors, shops, awnings, burglar bars, balconies, parapets, zinc roofs) and covered in scanned PBR textures. A kit of scanned models is fitted into them: roll-up shutter doors sized to each shop bay, iron gates, wall AC units. Vehicles, stalls, tables, generators, chairs, jerrycans, drums, poles and trees are refined ready-made models, placed by rules.
- **Photos become recipes, not meshes.** The agent looks at a street photo and writes a short recipe (floors, shop bays, colours, roof, window style). PlaceForge builds that on the building's real footprint, and can paste the straightened photo on the front wall.
- **Style packs make it local.** A pack is a folder of colours, rules and props. The Lagos pack ships danfos, taxis, market stalls and tables, parasols, container kiosks, black water tanks, generators, plastic chairs, palms, rusty and galvanised zinc and roll-up shutters in four colours. A new city is a new folder.
- **Game-ready output.** 200 m chunks, two levels of detail, GPU-instanced props, meshopt compression, plus a `.blend` of the whole district for clean-up.

## Install (Windows, macOS, Linux)

1. Install Python 3.10 or newer, Blender 4.2 or newer, and Node.js (Node is only for GLB compression).
2. In a terminal:

```
git clone <this repo> placeforge
cd placeforge
pip install -e ".[mcp]"
```

3. Tell PlaceForge where Blender is.

Windows (PowerShell):
```
setx PLACEFORGE_BLENDER "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```
macOS:
```
export PLACEFORGE_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
```
If `pip install bpy` works for your Python, you can skip this step.

## Build a place from the command line

```
placeforge fetch lagos-balogun
placeforge build lagos-balogun
```

Any place works: `placeforge fetch "Yaba, Lagos"` or `placeforge fetch --bbox 3.3840,6.4505,3.3925,6.4580 --slug my-area`. Areas are limited to about 9 km2 per build.

Everything is written to `~/.placeforge/areas/<slug>/` (set `PLACEFORGE_HOME` to move it):

| Path | What it is |
|---|---|
| `build/chunks/c<x>_<y>_lod0.glb` | full detail chunk, 200 x 200 m |
| `build/chunks/c<x>_<y>_lod1.glb` | far chunk: simple blocks, no textures, fewer props |
| `build/chunks.json` | chunk bounds, files and sizes, plus the map origin and projection |
| `build/district.blend` | the whole district in Blender for clean-up |
| `build/previews/*.png` | overview, aerial, street level and recipe building renders |
| `raw/` | cached map data, so rebuilds do not download again |

All chunks share one origin (the centre of the area, metres, X east, Y up in glTF), so they line up when loaded together.

### Loading the chunks

- **three.js:** use `GLTFLoader` with `setMeshoptDecoder(MeshoptDecoder)` from `three/examples/jsm/libs/meshopt_decoder.module.js`. Load lod1 everywhere and swap in lod0 near the player.
- **Unity:** glTFast reads meshopt and GPU instancing.
- **Godot:** if your Godot version cannot read meshopt compression, build with `--no-compress`.

## Use it from an AI agent (MCP)

Add this to your MCP client config (Claude Desktop, Claude Code, Cursor and others):

```json
{
  "mcpServers": {
    "placeforge": {
      "command": "placeforge",
      "args": ["serve"],
      "env": { "PLACEFORGE_BLENDER": "C:\\Program Files\\Blender Foundation\\Blender 4.5\\blender.exe" }
    }
  }
}
```

Tools:

| Tool | What it does |
|---|---|
| `fetch_area` | download and cache map data and terrain for a place, preset or bbox |
| `build_area` | build the place: GLB chunks, `.blend` and previews |
| `preview` | return the preview renders so the agent can check the result |
| `find_buildings` | real buildings near a point or along a street, to match a photo |
| `recipe_fields` | what a facade recipe can say |
| `apply_photo` | save a recipe (and optional photo) for one building |

A typical session: "Build Balogun Market. Here are 6 photos of buildings on Martins Street, make those match." The agent fetches the area, finds each photographed building, writes a recipe for each, builds, looks at the previews, and then opens `district.blend` to fix anything that looks wrong.

### Facade recipes

```json
{
  "floors": 5,
  "ground_floor": "shops",
  "shop_bays": 5,
  "awning": "fabric",
  "awning_color": "#f39c12",
  "window_style": "glass_bars",
  "balconies": "every_floor",
  "roof": "flat_parapet",
  "wall_color": "#f5e6c8",
  "trim_color": "#c0392b",
  "water_tanks": 2
}
```

Every field is optional; the style pack fills the rest. Add `photo_facade.corners` (four pixel corners of the facade in the photo) to paste the straightened photo on the front wall. See `examples/balogun_recipes/`.

## How it works

1. **Fetch** (`placeforge/fetch.py`): Overture Maps buildings, roads, land use, water and places, read straight from Overture's public cloud storage; Copernicus GLO-30 terrain; extra OpenStreetMap tags where available.
2. **Layout** (`placeforge/layout.py`): projects to metres, reads each building's height from the height maps (`placeforge/heights.py`) and estimates floors only where nothing covers it (footprint size and shop density), finds which walls face a street, cuts road, sidewalk and bridge shapes, and places props with the style pack's rules.
3. **Geometry** (`placeforge/geometry.py`): pure NumPy. Builds walls with real window openings, shops, awnings, balconies, roofs, roads, kerbs, ground and elevated decks into per-chunk buffers.
4. **Blender** (`placeforge/blender/build_scene.py`): runs as its own process. Makes meshes and materials, instances props, renders previews, saves the `.blend` and exports GLB.
5. **Compress**: gltf-transform meshopt.

Blender runs as a separate process and the rest of PlaceForge never imports it, so PlaceForge itself stays MIT licensed.

### Style packs

`placeforge/stylepacks/lagos/pack.json` holds floor heights, colour lists, roof rules and prop rules (how many danfos per 100 m of road, stall spacing near shops, pole spacing, palms in parks). `props/` holds the refined GLB props and `textures/` the tiling textures. `tools/prepare_lagos_pack.py` rebuilds the props from their sources: it joins parts, turns each prop to face +X, scales it to real size, puts the origin at the bottom centre (or the back face at the wall for kit pieces), cuts the polygon count, repaints it and exports it. `tools/prepare_textures.py` turns scanned PBR sets into the pack's textures: corrugated sheets are turned to run down the roof slope and walls are made near neutral so each building's colour shows through. `tools/get_sources.sh` downloads both kinds of source.

## Status

Version 0.2. Works end to end on Balogun Market, Lagos Island. Next:

- a keke (tricycle) and better market umbrellas
- more street furniture (gutters, signs, overhead wires)
- road markings at junctions and bus stops
- a three.js viewer that streams the chunks

## Map data

Map data from Overture Maps Foundation and OpenStreetMap contributors (ODbL). Elevation from Copernicus GLO-30. Building heights from Google Open Buildings 2.5D Temporal (CC BY 4.0) and JRC GHS-BUILT-H (CC BY 4.0).
