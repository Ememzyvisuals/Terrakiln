# Terrakiln

Build a real place as a game-ready 3D level. Give it a place name or a bounding box, and Terrakiln pulls open map data and terrain, builds every street and building in Blender, dresses the streets with local props, and exports compressed GLB chunks with levels of detail for three.js, Godot and Unity. Street photos make chosen buildings look like the real ones. An AI agent drives it all through MCP and cleans up the result in Blender.

![Balogun Market, Lagos Island](docs/screenshots/balogun_overview.jpg)

| | |
|---|---|
| ![](docs/screenshots/balogun_street_1.jpg) | ![](docs/screenshots/balogun_market_aerial.jpg) |
| ![](docs/screenshots/balogun_street_2.jpg) | ![](docs/screenshots/balogun_recipe_1.jpg) |

The whole Balogun Market district (about 940 x 830 m, 1,269 buildings) builds in about 7 minutes on a 4-core CPU, with no GPU and no generative model.

## What makes it different

- **Real places, not random cities.** Footprints, roads, bridges, the light rail line, water and terrain come from Overture Maps, OpenStreetMap and Copernicus elevation for anywhere in the world.
- **Real heights, no account.** Building heights come from Google Open Buildings 2.5D (0.5 m satellite height maps) where it covers the area, and JRC GHS-BUILT-H everywhere else. Terrakiln downloads both itself; nobody needs an Earth Engine or other account.
- **Procedural where it can be, assets where it should be.** Buildings are generated from their real footprints (floors, shops, awnings, burglar bars, balconies, parapets, zinc roofs) and covered in scanned PBR textures. A kit of scanned models is fitted into them: roll-up shutter doors sized to each shop bay, iron gates, wall AC units. Vehicles, stalls, tables, generators, chairs, jerrycans, drums, poles and trees are refined ready-made models, placed by rules.
- **Photos become recipes, not meshes.** The agent looks at a street photo and writes a short recipe (floors, shop bays, colours, roof, window style). Terrakiln builds that on the building's real footprint, and can paste the straightened photo on the front wall.
- **Style packs make it local.** A pack is a folder of colours, rules and props. The Lagos pack ships danfos, white Crafter buses, okadas and cargo kekes, Camrys, Corollas and a Lexus in common Lagos colours, market stalls with tables, goods and chairs, parasols, container kiosks, two-sided roadside billboards, black water tanks, generators, scanned shade trees, plantain, bushes, potted plants, palms, rusty and galvanised zinc and roll-up shutters in four colours. A new city is a new folder.
- **Game-ready output.** 200 m chunks, two levels of detail, GPU-instanced props, meshopt compression, plus a `.blend` of the whole district for clean-up.

## Install (Windows, macOS, Linux)

1. Install Python 3.10 or newer, Blender 4.2 or newer, and Node.js (Node is only for GLB compression).
2. In a terminal:

```
git clone <this repo> terrakiln
cd terrakiln
pip install -e ".[mcp]"
```

3. Tell Terrakiln where Blender is.

Windows (PowerShell):
```
setx TERRAKILN_BLENDER "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```
macOS:
```
export TERRAKILN_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
```
If `pip install bpy` works for your Python, you can skip this step.

## Build a place from the command line

```
terrakiln fetch lagos-balogun
terrakiln build lagos-balogun
```

Any place works: `terrakiln fetch "Yaba, Lagos"` or `terrakiln fetch --bbox 3.3840,6.4505,3.3925,6.4580 --slug my-area`. Areas are limited to about 9 km2 per build.

Everything is written to `~/.terrakiln/areas/<slug>/` (set `TERRAKILN_HOME` to move it):

| Path | What it is |
|---|---|
| `build/chunks/c<x>_<y>_lod0.glb` | full detail chunk, 200 x 200 m |
| `build/chunks/c<x>_<y>_lod1.glb` | far chunk: simple blocks, no textures, fewer props |
| `build/chunks.json` | chunk bounds, files and sizes, plus the map origin and projection |
| `build/district.blend` | the whole district in Blender for clean-up |
| `build/previews/*.png` | overview, aerial, street level and recipe building renders |
| `raw/` | cached map data, so rebuilds do not download again |

### Real models, people, signs and a fly-through

- **Building models**: put modelled buildings in `~/.terrakiln/buildings/` with a `library.json` (`{name: {file, w, d, h, kinds, paint}}`, kinds such as `shops`, `flats`, `house`, `bungalow`, `warehouse`, `office`, `tower`, `campus`). Each ordinary footprint that one fits gets the closest model, turned so its front faces the street, scaled to the footprint and painted in the area's wall colours. Landmarks, pinned photo buildings and odd shapes keep their own geometry.
- **People**: walking and standing people from `~/.terrakiln/people/person_*.glb`, busier where the stalls are, traders by their stalls.
- **Ground**: scanned lawn on open land in campuses, estates and government grounds, with shade trees and palms; 3D grass clumps and weeds along the verges where a street camera sees them; bare earth in dense markets.
- **Landmark signs**: names and logos on landmark buildings (bank names on their crowns and doors, ministry names over the entrance, name walls at stadiums and the theatre), drawn into the build. Put a logo picture at `~/.terrakiln/logos/<key>.png` to set it beside the lettering (`terrakiln/signage.py` lists the keys).
- **Fly-through**: `terrakiln build lagos-balogun --flythrough 8` renders an 8 second drone shot that swings in from high over the district and lands on the first landmark's front (`--fly-target <view name>` picks another), saved as `build/<slug>_flythrough.mp4` (needs ffmpeg).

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
    "terrakiln": {
      "command": "terrakiln",
      "args": ["serve"],
      "env": { "TERRAKILN_BLENDER": "C:\\Program Files\\Blender Foundation\\Blender 4.5\\blender.exe" }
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
| `landmark_fields` | what a landmark template can say, and the shape kits |
| `landmark_templates` | the landmark templates an area would use |
| `save_landmark` | save a landmark template, with people's photos of the place |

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

### Landmarks

Some places are known by one building: the National Theatre in Iganmu, the Central Mosque on Lagos Island, a bank tower on the Marina, the airport terminal. The street rules can't make those shapes, so each one gets a landmark template, a small JSON file in `terrakiln/landmarks/<city>/` (or in an area's own `landmarks/` folder, which wins):

```json
{
  "name": "Lagos Central Mosque",
  "city": "Lagos",
  "match": {"names": ["lagos central mosque"], "min_area": 800},
  "mode": "shape",
  "recipe": {"floors": 2, "floor_height": 5.0, "wall_color": "#f1efe8", "roof": "flat_parapet"},
  "shape": {"kit": "mosque", "domes": 1, "dome_size": 0.5, "minarets": 4, "minaret_height": 38, "accent": "#c9a74c"},
  "photos": ["photo_1.jpg", "photo_2.jpg"]
}
```

The builder finds the building by its Overture name (or exact building id) and keeps its real footprint. In `shape` mode it builds the body from the recipe and adds a shape kit sized from that footprint:

| Kit | Adds |
|---|---|
| `mosque` | main dome and side domes (round, onion or low) on drums, crescent finials, up to four minarets with balconies |
| `church` | front bell tower with louvres, spire, cross and pinnacles |
| `tower` | wider podium, plant room or stepped crown, mast |
| `rotunda` | round body with a pleated cap and a ring of columns (the National Theatre) |
| `terminal` | long curved roof canopy on columns |
| `civic` | colonnade, entablature and pediment on the main front |

**Photos shape the template.** Anyone can add their own pictures of a place: `terrakiln landmark add <area> template.json --photos a.jpg b.jpg`, or the agent calls `save_landmark` with the photo paths. The agent looks at the photos and sets the kit's numbers from them (how many domes, how tall the minarets, which crown); any colour the template leaves out is read from the photos (wall colour from the main colour, domes and roofs from the strongest one). Photos stay in the area's own folder and are never shipped with the tool.

`mode: "recipe"` forces only a facade recipe. `mode: "model"` puts a refined GLB on the footprint instead (one mesh, real size in metres, front facing +X, origin at the bottom centre), for anyone who has a model of the building.

Built-in templates: Lagos Central Mosque, Cathedral Church of Christ (Marina), Union Bank, First Bank and NECOM House on the Marina, the National Theatre, the UNILAG Senate building and the Murtala Muhammed airport terminal in Lagos; the National Mosque and the National Christian Centre in Abuja; Cocoa House in Ibadan. The numbers are first guesses from what each building is known for; photos make them right. `terrakiln landmark list` shows them all.

## How it works

1. **Fetch** (`terrakiln/fetch.py`): Overture Maps buildings, roads, land use, water and places, read straight from Overture's public cloud storage; Copernicus GLO-30 terrain; extra OpenStreetMap tags where available.
2. **Layout** (`terrakiln/layout.py`): projects to metres, reads each building's height from the height maps (`terrakiln/heights.py`) and estimates floors only where nothing covers it (footprint size and shop density), finds which walls face a street, cuts road, sidewalk and bridge shapes, and places props with the style pack's rules.
3. **Geometry** (`terrakiln/geometry.py`): pure NumPy. Builds walls with real window openings, shops, awnings, balconies, roofs, roads, kerbs, ground and elevated decks into per-chunk buffers.
4. **Blender** (`terrakiln/blender/build_scene.py`): runs as its own process. Makes meshes and materials, instances props, renders previews, saves the `.blend` and exports GLB.
5. **Compress**: gltf-transform meshopt.

Blender runs as a separate process and the rest of Terrakiln never imports it, so Terrakiln itself stays MIT licensed.

### Style packs

`terrakiln/stylepacks/lagos/pack.json` holds floor heights, colour lists, roof rules and prop rules (how many danfos per 100 m of road, pole spacing, palms in parks). Street trade follows rules by street type, taken from Lagos street photos: most selling happens in the shop fronts, with goods tables, crates and baskets set out against the wall of some shops; kerbside stalls come in small clusters at junctions, market entrances and bus stops, with gaps between them, and each cluster mixes umbrella stalls, bare tables and traders with goods on the ground; main roads get fewer, smaller clusters and residential streets none, only everyday life such as a car on a house apron, a chair and crate where someone sits, potted plants or a water drum; a stall is only placed where a walking line is still left behind it. The numbers sit under `props.trade` in `pack.json`, so another city can tune them. `props/` holds the refined GLB props and `textures/` the tiling textures. `tools/prepare_lagos_pack.py` rebuilds the props from their sources: it joins parts, turns each prop to face +X, scales it to real size, puts the origin at the bottom centre (or the back face at the wall for kit pieces), cuts the polygon count, repaints it and exports it. `tools/prepare_textures.py` turns scanned PBR sets into the pack's textures: corrugated sheets are turned to run down the roof slope and walls are made near neutral so each building's colour shows through. `tools/get_sources.sh` downloads both kinds of source.

## Status

Version 0.6. Works end to end on Balogun Market, Lagos Island. New in 0.6: landmark shape kits with photo-guided templates for places across Nigeria, and street trade placed by street type instead of a line of umbrellas. New in 0.5: buses, okadas parked in lines, more car models, scanned shade trees, plantain, bushes and potted plants, market stalls laid out as umbrella, table, goods and chair, two-sided roadside billboards with lights, painted adverts on side walls, shop signs over shop bays, clean scanned plaster with dirt at the base and rain streaks from roof edges and sills, deeper window openings with concrete sills and surrounds, compound walls with iron gates, grass verges and patches, open concrete drains with cover slabs, potholes, litter in the gutters, and water with ripples and reflections. Next:

- road markings at junctions and bus stops
- a three.js viewer that streams the chunks

## Map data

Map data from Overture Maps Foundation and OpenStreetMap contributors (ODbL). Elevation from Copernicus GLO-30. Building heights from Google Open Buildings 2.5D Temporal (CC BY 4.0) and JRC GHS-BUILT-H (CC BY 4.0).
