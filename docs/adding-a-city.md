# Add a city

A city gets its own look by getting its own style pack: a small folder that says what differs from the pack above it. Accra, Nairobi, Johannesburg and Cairo were added exactly this way, and each is a good example to copy.

## 1. Pick the pack to extend

Packs inherit. A new pack names a parent with `extends` and only writes what is different; everything else (materials, props, rules) comes from up the chain.

| City | Extends | Why |
|---|---|---|
| `accra` | `lagos` | West African compound houses, kiosks and street trade, so only colours, roofs and vehicles change |
| `nairobi` | `east_africa` | East African stone and block, left-hand traffic, matatus |
| `johannesburg` | `east_africa` | brick houses, high walls with electric fence or steel palisade on top, minibus taxis |
| `cairo` | `north_africa` | red brick and sand plaster blocks, rebar waiting for the next floor, dishes on every roof |

Look in `terrakiln/stylepacks/` for the pack your city already uses (`regions.json` says which) and extend that one.

## 2. Make the folder

```
terrakiln/stylepacks/<city>/
  pack.json
  props/       vehicles and street things only this city has
  textures/    signs_color.jpg and ads_color.jpg (shop signs and billboards), any wall or roof scans
```

The smallest useful `pack.json`:

```json
{
  "extends": "east_africa",
  "name": "nairobi",
  "title": "Nairobi",
  "description": "One or two sentences on what the streets look like.",
  "wall_colors": ["#d8cbb0", "#c9b89a", "#e4dccb"],
  "street_rules": { "traffic": { "side": "left" } }
}
```

Keys you will most often set:

| Key | What it changes |
|---|---|
| `wall_colors`, `base_colors` | painted walls and the darker band along their foot |
| `floors_by_area` | how many floors a building gets for its footprint, when the map has no height |
| `style_options.roof_colors` | roof sheet colours, plus `galvanised` and `rusty` for bare zinc |
| `street_rules.traffic` | `side` (left or right), how busy (`busy`), and the city's own vehicles in `others` as `[file, share]` |
| `street_rules.wall_tops` | what sits on compound walls: `electric` strands or a steel `palisade` |
| `street_rules.rebar_stubs` | columns and rebar on flat roofs, the next floor waiting to be built |
| `street_rules.roof_dishes` | satellite dishes on roofs (`file`, `count`, `min_area`) |
| `props.<kind>` | which models a kind of prop uses and how many per 100 m of street; `null` removes the kind |

Set a key to `null` to switch off something the parent has (Accra has no city buses, so `"bus": null`).

## 3. Props: real models, refined

Download free models of the city's real vehicles and street furniture, then refine each one in Blender before it goes in: remove junk, recolour to the real livery, scale to real length, face the front to +X, wheels on the ground. `tools/prepare_africa_cities.py` does this for every model the four African packs use (trotros, matatus, minibus taxis, Cairo taxis and service taxis, tuk-tuks, jacaranda and acacia trees, satellite dishes), so it is the template for a new script. Add the vehicle's length to `VEHICLE_LEN` in `terrakiln/traffic.py` so traffic spaces it properly.

## 4. Signs and billboards in the local language

`tools/make_artwork.py --set <city>` paints `signs_color.jpg` and `ads_color.jpg` from lists of real-looking shop names and adverts. Add your city's lists to `CITY_SIGNS` and `CITY_ADS`. Arabic text works too: the tool switches to an Arabic font for it, as the Cairo signs do.

## 5. Point the map at it

Add the city's box to `cities` in `terrakiln/stylepacks/regions.json` (west, south, east, north) and, if the whole country should use it, the country code to `countries`:

```json
{ "name": "Nairobi", "bbox": [36.65, -1.45, 37.10, -1.15], "pack": "nairobi" }
```

## 6. Build, look, fix, repeat

```bash
terrakiln fetch --bbox=36.8255,-1.2850,36.8295,-1.2810 --slug nairobi-river-road
terrakiln build nairobi-river-road --views overview street_1 street_2 rooftops
```

Compare the renders with street photos of the same place. Change the rules, never the output, and build again until a local would recognise it. Open the pull request with before and after renders side by side.
