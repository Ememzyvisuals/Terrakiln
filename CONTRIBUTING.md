# Contributing to Terrakiln

Thank you for helping. Terrakiln's goal is that any place on Earth, built from open data, looks like itself. That only happens with people who know those places, so contributions of every size are welcome: a colour fix for one city, a landmark, a whole new regional style pack, a bug fix or a faster build.

## Ways to help

| You know... | You can... |
|---|---|
| a city or a country well | refine its style pack so streets, shops, cars and night lights match reality |
| a famous building | add a landmark template so it gets its true shape |
| Blender | refine props and materials, or fix shape kits |
| Python or graphics | speed up builds, fix bugs, improve terrain, traffic or lighting |
| a game engine | improve importers and the three.js viewer, add Godot, Unity or Unreal examples |
| how to explain things | improve the docs and examples |

Not sure where to start? Look for issues labelled `good first issue` or `help wanted`, or open a **Place request** issue with photos of a street you want to see built.

## Set up

```bash
git clone https://github.com/Ememzyvisuals/terrakiln.git
cd terrakiln
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[mcp]"
pip install pytest
export TERRAKILN_BLENDER=/path/to/blender            # Blender 4.2 or newer
pytest -q
```

Build a small test area to check everything works:

```bash
terrakiln fetch lagos-balogun
terrakiln build lagos-balogun --no-export --no-blend
```

## Refine a place or a country

Most contributions change a style pack. A pack lives in `terrakiln/stylepacks/<name>/`:

```
stylepacks/<name>/
  pack.json      colours, materials, windows, roofs, shops, street rules, traffic, night lights
  props/         refined GLB props (front facing +X, metres, origin at the bottom centre)
  textures/      tiling PBR sets: <name>_color.jpg, <name>_normal.jpg, <name>_rough.jpg
  sky.hdr        optional photographed sky for the region
```

To give a city its own pack from scratch, follow [docs/adding-a-city.md](docs/adding-a-city.md).

1. **Find the pack your place uses.** `terrakiln/stylepacks/regions.json` maps city boxes, countries and world regions to packs. A city with a look of its own (like `nyc` inside `north_america`) can get its own pack that `extends` the regional one and only overrides what differs.
2. **Collect references.** Street-level photos of ordinary streets, not just landmarks: wall colours, window and door styles, roofs, shop fronts and signs, what people sell, which cars and buses are common, what the street looks like at night.
3. **Change the rules, not the output.** Edit `pack.json` (for example `wall_colors`, `style_options`, `street_rules.traffic`, `street_rules.night`, `props`), or add props and textures. Never hand-edit a generated area.
4. **Build before and after** the same area with the same views and compare.
5. **Open a pull request** with the before and after renders side by side and a sentence on what makes the place look like itself.

### Rules for assets

- **Real 3D, not pictures on planes.** Goods, signs, bars, louvres and plants should be geometry or proper materials, not a photo pasted on a flat card.
- **Refine every model before it goes in.** Downloaded models are cleaned in Blender first: junk removed, missing parts added, recoloured, scaled to real size in metres, turned to face +X, origin at the bottom centre, polygon count cut for games. Put the steps in a script under `tools/prepare_*.py` so anyone can rebuild the asset from its source.
- **Only assets you are allowed to share.** Use openly licensed sources (Poly Haven, open model libraries, your own work) and note the source in the prepare script.
- **No private photos.** Do not commit personal photos, photos of people, raw downloaded datasets or renders that contain them. Photos that tune a landmark stay in the area's own folder and are never shipped.
- **Keep it light.** Textures at 1k or 2k, props under about 20k triangles unless they are a landmark.

## Add a landmark

Landmark templates live in `terrakiln/landmarks/<city>/<name>.json`:

```json
{
  "name": "Lagos Central Mosque",
  "city": "Lagos",
  "match": {"names": ["lagos central mosque"], "min_area": 800},
  "mode": "shape",
  "recipe": {"floors": 2, "floor_height": 5.0, "wall_color": "#f1efe8"},
  "shape": {"kit": "mosque", "domes": 1, "dome_size": 0.5, "minarets": 4, "minaret_height": 38}
}
```

- `mode: "shape"` builds the body from the recipe plus a shape kit (`terrakiln landmark list` and `landmark_fields` in the MCP server show every field).
- `mode: "model"` places a refined GLB with the building's true shape on its real footprint. Add the model's preparation steps to `tools/prepare_landmark_models.py`.
- Match by the building's map name where you can, so the template works for everyone who builds that place.

## Code

- Python 3.10+, standard library style, small functions with a docstring that says what and why.
- `terrakiln/geometry.py` and `terrakiln/layout.py` stay pure Python and NumPy. Only `terrakiln/blender/` imports `bpy`.
- New behaviour should be driven by pack rules where it differs by place, with a sensible default in `global`.
- Add or update a test in `tests/` for logic that can be tested without Blender, and run `pytest -q`.
- Keep builds deterministic: use the seeded random generators already passed around, never the global one.

## Pull requests

1. Fork, then create a branch: `git checkout -b refine-cairo-streets`.
2. Keep each pull request to one place, one feature or one fix.
3. Fill in the pull request template, with before and after renders for anything visual.
4. Make sure `pytest -q` passes and a small build runs.
5. A maintainer reviews, may ask for changes, and merges.

By contributing you agree that your work is released under the project's [MIT License](LICENSE).

## Reporting bugs

Open a **Bug report** issue with the command you ran, the place or bbox, your OS, Python and Blender versions, the log, and a render showing the problem if it is visual.

## Be kind

Be respectful and patient with each other. Places matter to the people who live in them, so describe what looks wrong about a place in plain, friendly words. Harassment or abuse of any kind is not accepted.
