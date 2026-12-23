<div align="center">

# Terrakiln

**Turn any real place on Earth into a game-ready 3D world.**

Give it a place name or a map box. Terrakiln reads open map and elevation data, builds every street, building, bridge, river and dune in Blender, dresses it in the style of that part of the world, fills it with traffic, trains, boats and people, and exports streaming GLB chunks for three.js, Godot, Unity and Unreal. An AI agent can drive the whole thing over MCP.

[![License: MIT](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Blender 4.2+](https://img.shields.io/badge/blender-4.2%2B-orange.svg)](https://www.blender.org)
[![MCP](https://img.shields.io/badge/MCP-ready-black.svg)](#drive-it-from-an-ai-agent-mcp)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[Gallery](#gallery) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Style packs](#style-packs-every-place-looks-like-itself) · [MCP](#drive-it-from-an-ai-agent-mcp) · [Contributing](#contributing)

![Shanghai, Lujiazui and the Bund](docs/screenshots/shanghai_bund_day.jpg)

</div>

## Why Terrakiln

Most city generators make a believable city. Terrakiln makes **your** city: the real street plan, the real footprints and heights, the real landmarks, and the look of the place, so Lagos does not feel like Los Angeles and Shanghai does not feel like Manchester.

- **Any place on Earth.** Footprints, roads, rail, bridges, water and land use from Overture Maps and OpenStreetMap; terrain from Copernicus GLO-30; building heights from Google Open Buildings 2.5D and JRC GHS-BUILT-H. No API keys, no accounts.
- **Every place looks like itself.** 22 style packs (Lagos, Accra, Nairobi, Johannesburg, Cairo, Shanghai and East Asia, New York, Dubai and the Gulf, Japan, South Asia, Latin America, the Mediterranean, the Sahel and more) pick the walls, roofs, windows, signs, shops, cars and street life. The right pack is chosen from where the place is.
- **Real 3D, never painted on.** Shop goods are real 3D stock on real shelves, signs fit what each shop sells, burglar bars and louvres are real geometry, landmarks get their true shapes. Scanned PBR materials from Poly Haven, refined props from open model libraries.
- **A living world.** Cars and buses drive in their lanes (left or right by country), divided roads run one way per side, metro trains ride the viaducts and the lines at grade, boats work the rivers, people walk the pavements and trade at their stalls. Streets in dense blocks are busier than roads past a park. In a game the traffic moves: every build writes the road network with its junctions, and the engine kits drive it.
- **Bridges, flyovers and railways.** Decks on piers with cap beams, lane lines and lamps; tracks with rails, sleepers and ballast; level crossings where a road meets the line. Each deck's height comes from what it really crosses, so a river bridge meets its banks and a flyover clears the road below; tunnels and underground lines stay out of sight.
- **Street detail as mapped.** Real one-way streets, speed limits and road widths; street lamps, traffic signals, benches, bins, bollards, bus shelters, bike racks, single trees and tree rows where people have mapped them; walls, fences, hedges and guard rails along their lines.
- **Camera shots.** Rise from the street, cross the city and dive onto a landmark, circle a building, follow a road: a few lines of JSON become a rendered video and an animated camera for Blender and game engines.
- **Real roof shapes.** Hipped, gabled, half-hipped, gambrel, mansard, barrel, shed, pyramid, cone, dome and onion roofs, read from the map's roof tags, with tiles and slate where the map says so.
- **Any land, not just cities.** Open land keeps its real shape from elevation data: the dunes of the Sahara, hills and valleys, coasts with beaches and open sea.
- **Day, sunset and night.** Photographed skies with the sun aimed from the sky itself, and night scenes with lit windows, street lights and glowing signs that differ by place.
- **Built for games.** 200 m chunks with four levels of detail that fade into each other, instanced props, meshopt compression, a shared origin, a `.blend` of the whole district, a drone fly-through renderer for trailers, and ready Godot, Unity and Unreal projects with the place already in them.
- **Shared window parts.** Every distinct window frame, set of burglar bars and louvre is built once and placed as a copy, the way one AC unit model stands on a thousand walls. A Lagos street block drops from 3.1 million to 1.4 million triangles with the same look.
- **Windows drawn by the shader far off.** Past 250 m a wall becomes one panel per storey, and its windows come from a picture of Terrakiln's own close-up windows. In the viewer and in Godot each window picks its own frame and curtain, shows a room in depth behind the glass, and lights up at night in a share of rooms per building. Close up, every window is still real geometry.
- **Agent-native.** An MCP server lets Claude, Cursor or any MCP client fetch, build, look at the renders, match buildings to street photos and fix what looks wrong.

## Gallery

| | |
|---|---|
| ![Shanghai at night](docs/screenshots/shanghai_bund_night.jpg) **Shanghai, night.** Lit offices with dark floors between them, the Pearl and the river. | ![Shanghai traffic](docs/screenshots/shanghai_traffic.jpg) **Shanghai streets.** Cars and buses in their lanes on a divided road. |
| ![Metro viaduct](docs/screenshots/shanghai_metro.jpg) **Shanghai Metro Lines 3 and 4** on their real viaduct, trains on the deck. | ![Sahara dunes](docs/screenshots/sahara_dunes.jpg) **Erg Chebbi, Sahara.** Real dune shapes from elevation data, sand coloured from the satellite photo. |
| ![Balogun Market](docs/screenshots/balogun_overview.jpg) **Balogun Market, Lagos.** 1,269 buildings, market stalls, danfos and kekes. | ![Lagos shops](docs/screenshots/lagos_shops.jpg) **Lagos shop fronts.** Real 3D stock, signs that match each trade. |
| ![National Theatre](docs/screenshots/national_theatre.jpg) **National Theatre, Lagos.** A landmark built from its own template. | ![Night market](docs/screenshots/night_balogun_overview.jpg) **Lagos at night.** Shops and street lights after dark. |

## Quick start

**You need** Python 3.10+, [Blender 4.2+](https://www.blender.org/download/) and, for GLB compression only, Node.js. A 4-core CPU is enough: no GPU and no generative model.

```bash
git clone https://github.com/Ememzyvisuals/terrakiln.git
cd terrakiln
pip install -e ".[mcp]"
```

Tell Terrakiln where Blender is (skip this if `pip install bpy` works for your Python):

```bash
# macOS
export TERRAKILN_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
# Linux
export TERRAKILN_BLENDER=/usr/bin/blender
# Windows (PowerShell)
setx TERRAKILN_BLENDER "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```

Build your first place:

```bash
terrakiln fetch lagos-balogun          # a preset
terrakiln build lagos-balogun

terrakiln fetch "Yaba, Lagos"          # any place name
terrakiln fetch --bbox=121.4925,31.2335,121.507,31.243 --slug shanghai-core
terrakiln build shanghai-core --night  # night renders too
```

A district of about 1 km by 1 km builds in 5 to 10 minutes on a laptop. Everything lands in `~/.terrakiln/areas/<slug>/` (set `TERRAKILN_HOME` to move it):

| Path | What it is |
|---|---|
| `build/chunks/c<x>_<y>_lod0.glb` | full detail chunk, 200 x 200 m |
| `build/chunks/c<x>_<y>_lod1.glb` | from about 250 m: simple walls with window panels, fewer props |
| `build/chunks/c<x>_<y>_lod2.glb` | from about 600 m: plain buildings and roads, trees and landmarks only |
| `build/chunks/c<x>_<y>_lod3.glb` | from about 1.3 km: buildings as blocks, ground in big cells |
| `build/chunks/parts/`, `window_parts.json` | the shared window parts, and where every copy stands |
| `build/chunks.json` | chunk bounds, files and sizes, map origin and projection |
| `build/district.blend` | the whole district in Blender, ready to edit |
| `build/previews/*.png` | overview, aerial, street and landmark renders |
| `build/viewer/` | a three.js page that streams the chunks with their levels of detail |
| `raw/` | cached map data, so rebuilds never download again |

## What you can do

| Command | What it does |
|---|---|
| `terrakiln fetch <place>` | download and cache map data, heights, elevation and the satellite photo |
| `terrakiln build <slug>` | build chunks, the `.blend`, previews and the viewer |
| `terrakiln build <slug> --night` | night renders: lit windows, street lights, glowing signs |
| `terrakiln build <slug> --flythrough 8` | an 8 second drone shot as MP4 (needs ffmpeg) |
| `terrakiln build <slug> --pack japan` | force a style pack instead of the one picked by location |
| `terrakiln find <slug> --lat .. --lon ..` | real buildings near a point, to match a photo |
| `terrakiln recipe <slug> <building> recipe.json` | make one building match a street photo |
| `terrakiln landmark list` | the landmark templates Terrakiln knows |
| `terrakiln kit <slug> godot` | a ready Godot, Unity or Unreal project (`unity`, `unreal`, `all`) with the place and its traffic |
| `terrakiln shot <slug> rise_and_dive` | a camera move for films and explainers: video, animated camera GLB, `.blend` ([docs/shots.md](docs/shots.md)) |
| `terrakiln serve` | run the MCP server |

## How it works

```
 place name or bbox
        |
   1. FETCH       Overture Maps, OpenStreetMap, Copernicus DEM, building height maps, satellite photo
        |
   2. LAYOUT      project to metres, heights and floors, street-facing walls, roads and lanes,
        |         landmarks, style pack rules: shops, props, traffic, trains, boats, people
   3. GEOMETRY    pure NumPy: walls with real window openings, shops, roofs, roads, kerbs,
        |         terrain and dunes, elevated decks, cut into 200 m chunks
   4. BLENDER     meshes, scanned materials, instanced props, sky and sun, previews,
        |         .blend, fly-through
   5. EXPORT      glTF chunks with four levels of detail, meshopt compressed, three.js viewer
```

| Module | Job |
|---|---|
| `terrakiln/fetch.py` | Overture, OSM extras, elevation (joins tiles across edges), heights, imagery |
| `terrakiln/layout.py` | the whole plan of the place in metres, written to `layout.json` |
| `terrakiln/geometry.py` | buildings, streets, ground and terrain as per-chunk buffers |
| `terrakiln/traffic.py` | lanes, cars, buses, trains on viaducts and at grade, boats on water |
| `terrakiln/network.py`, `traffic_sim.py` | the drivable road network (`traffic.json`) and the traffic rules every engine follows |
| `terrakiln/kits.py`, `kits/` | the Godot, Unity and Unreal starter projects |
| `terrakiln/landmarks.py`, `landmark_shapes.py` | templates and shape kits for famous buildings |
| `terrakiln/stylepack.py`, `regions.py` | style packs and which one a place gets |
| `terrakiln/blender/build_scene.py` | Blender side: scene, materials, lighting, renders, export |
| `terrakiln/mcp_server.py` | the MCP tools |
| `tools/prepare_*.py` | turn downloaded models and scans into refined pack assets |

Blender runs as its own process and the rest of Terrakiln never imports it.

## Style packs: every place looks like itself

A style pack is a folder with a `pack.json` (colours, materials, window and roof styles, shop and street rules, traffic and night lighting), refined props and scanned textures. Packs extend each other, so a new region only writes what is different. `terrakiln/stylepacks/regions.json` picks the pack from the place: a city box first, then the country, then its part of the world.

| Pack | Covers |
|---|---|
| `lagos` | Lagos Island and the mainland: louvres with burglar bars, danfos, kekes, market stalls |
| `accra` | Greater Accra: bright painted compounds, long-span roofs, trotros, taxis with yellow corners |
| `sahel` | northern Nigeria to Sudan: mud plaster, compound walls, sandy streets |
| `east_africa` | Kenya to Zimbabwe: painted block houses, corrugated roofs |
| `nairobi` | Nairobi: stone and block, matatus, jacaranda and acacia, left-hand traffic |
| `johannesburg` | Johannesburg and Pretoria: brick houses, high walls with electric fence or palisade, minibus taxis |
| `north_africa` | Morocco to Egypt: whitewash and ochre, roof terraces, desert |
| `cairo` | Cairo and Giza: red brick and sand plaster blocks, rebar for the next floor, dishes on every roof, tuk-tuks |
| `gulf` | Dubai and the Gulf: stucco villas, boundary walls, date palms |
| `east_asia` | China, Korea, Taiwan, Hong Kong: tiled towers and estates, AC units on every wall |
| `japan` | narrow lanes, tile roofs, left-hand traffic |
| `southeast_asia` | shophouses from Bangkok to Manila |
| `south_asia` | walk-ups of India, Pakistan, Bangladesh, Sri Lanka |
| `nyc` | brick and brownstone rows, yellow cabs |
| `north_america` | clapboard and brick suburbs |
| `latin_america` | painted block houses, water tanks on flat roofs |
| `mediterranean` | rendered walls, clay tiles, shutters |
| `north_europe`, `east_europe` | brick terraces, panel estates |
| `uk_oldtown` | sandstone tenements, slate, left-hand traffic |
| `oceania` | brick and weatherboard, tin roofs |
| `global` | a neutral fallback for anywhere else |

### Landmarks

Places are known by their landmarks, so famous buildings get a small JSON template in `terrakiln/landmarks/<city>/`. The builder finds the building by name or id, keeps its real footprint and adds a shape kit (`mosque`, `church`, `tower`, `rotunda`, `terminal`, `civic`, `stadium`, `gate`, `pagoda`) or places a refined model with the true shape, such as the Shanghai Tower and the Shanghai World Financial Center. People's own photos of a place can tune a template.

### Street photos to buildings

Point the agent at a street photo and it writes a short facade recipe for that building (floors, shop bays, colours, roof, windows), which Terrakiln builds on the real footprint. See `examples/balogun_recipes/`.

```json
{ "floors": 5, "ground_floor": "shops", "shop_bays": 5, "awning": "fabric",
  "window_style": "glass_bars", "balconies": "every_floor", "roof": "flat_parapet",
  "wall_color": "#f5e6c8", "trim_color": "#c0392b", "water_tanks": 2 }
```

## Drive it from an AI agent (MCP)

```json
{
  "mcpServers": {
    "terrakiln": { "command": "terrakiln", "args": ["serve"],
                   "env": { "TERRAKILN_BLENDER": "/path/to/blender" } }
  }
}
```

| Tool | What it does |
|---|---|
| `fetch_area`, `build_area` | get a place and build it |
| `preview`, `scene_summary` | look at the renders and what is in the scene |
| `find_buildings`, `apply_photo`, `recipe_fields` | match buildings to street photos |
| `edit_building`, `remove_buildings` | change one building's style or take buildings out |
| `add_prop`, `remove_props`, `swap_prop_model` | dress the streets by hand |
| `landmark_fields`, `landmark_templates`, `save_landmark`, `landmark_photo_sheet` | add and tune landmarks |
| `edit_markers` | spawn points, checkpoints and other game markers |

A typical session: *"Build the Bund in Shanghai at night. Make the Jin Mao Tower match these photos and put a spawn point on Nanjing Road."* The agent fetches, builds, looks at the previews, fixes what is off and rebuilds.

## Using the output in a game

- **Godot, Unity, Unreal:** `terrakiln kit <slug> godot` (or `unity`, `unreal`, `all`) makes a project you open and press Play: streaming chunks, instanced props, collisions, a free camera and moving traffic. See [docs/engines.md](docs/engines.md).
- **three.js:** `GLTFLoader` with `setMeshoptDecoder(MeshoptDecoder)`. Pick a level by distance and cross-fade between them, draw the shared window parts as `InstancedMesh`, and give `facade_*` materials the window shader. `build/viewer/` does all of this. `viewer/traffic.js` drives the traffic.
- **Your own engine:** the kit files are plain glTF plus two JSON files, `area.json` (chunks and prop placements) and `traffic.json` (the road network). See [docs/traffic.md](docs/traffic.md).

All chunks share one origin (the centre of the area, metres, X east, Y up in glTF), so they line up when loaded together. Traffic lanes and markers also come out as named collections a game can read.

## Roadmap

- [x] Any place on Earth, regional style packs, landmarks
- [x] Real 3D shops and signs, traffic, metro trains, boats, people
- [x] Night lighting per place, photographed skies, 3D dunes and open land
- [x] Godot, Unity and Unreal starter kits, moving traffic in every engine
- [x] Accra, Nairobi, Johannesburg and Cairo packs, roof shapes from the map, bridges and railways
- [ ] A web app: pick a place in the browser and download it
- [ ] More cities with their own packs and landmark sets (help wanted, see [docs/adding-a-city.md](docs/adding-a-city.md))
- [ ] Moving pedestrians exported for game engines
- [ ] Larger areas streamed tile by tile

## Contributing

Terrakiln gets better one place at a time, and nobody knows a place like the people who live there. **Pull requests are welcome**, especially:

- **Refine a place or a country** so it matches reality: wall colours, window styles, shops, street life, cars, night lights.
- **Add a landmark template** for a building your city is known for.
- **Add or refine props and materials** for a region.
- Bug fixes, speed-ups, engine importers and docs.

Read [CONTRIBUTING.md](CONTRIBUTING.md) to get set up, and open an issue with photos of the place if you want to talk it through first.

## Acknowledgements

Map data from the Overture Maps Foundation and OpenStreetMap contributors. Elevation from Copernicus GLO-30. Building heights from Google Open Buildings 2.5D Temporal and JRC GHS-BUILT-H. Scanned materials and skies from Poly Haven. Satellite imagery from Esri World Imagery. Built on Blender, Shapely, NumPy, rasterio and pyproj.

Terrakiln is released under the [MIT License](LICENSE).
