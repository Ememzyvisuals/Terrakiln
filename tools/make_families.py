"""World families: one style pack per architecture family, so any place on earth looks like itself.

A pack per city never reaches every country. Instead the world is split into a few families of
building (Mediterranean plaster and clay tile, North European brick, Latin American painted
concrete, South Asian walk-ups, Sahel earth houses...). Every country belongs to one family, and
the detailed city packs (Lagos, Dubai, New York, Edinburgh) stay the close-up versions inside
theirs. On top of the family, a building takes what the map says about it (facade material, roof
shape and colour) and its real roof colour from the satellite photo.

Run once to write the packs, fetch their scanned surfaces and rewrite stylepacks/regions.json:
    python tools/make_families.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from fetch_region_textures import fetch  # noqa: E402

PACKS = Path(__file__).resolve().parent.parent / "terrakiln" / "stylepacks"

TEMPERATE_TREE = {"files": ["tree_linden.glb"], "share": 1.0, "park_spacing": 11, "open_ground_chance": 0.04}
TROPICAL_TREE = {"files": ["tree_a.glb", "tree_b.glb", "tree_c.glb", "tree_young.glb"], "share": 0.6}
PALMS = {"files": ["palm_a.glb", "palm_b.glb", "palm_c.glb"], "park_spacing": 9, "open_ground_chance": 0.05}
LINDEN_STREET = {"files": ["tree_linden.glb"], "spacing": 11, "kerb_offset": 1.1,
                 "classes": ["residential", "tertiary", "secondary"], "chance": 0.45, "radius": 1.0,
                 "jitter": 2.0, "scale": [0.85, 1.1]}
PALM_STREET = {"as": "palm", "files": ["palm_a.glb", "palm_b.glb", "palm_c.glb"], "spacing": 13,
               "kerb_offset": 1.3, "classes": ["primary", "secondary", "tertiary"], "chance": 0.6,
               "radius": 1.2, "jitter": 1.5}
LOW = [[40, [1, 1, 2]], [120, [1, 2, 2]], [300, [2, 2, 3]], [1200, [3, 4, 5]], [100000, [4, 6, 8]]]
MID = [[40, [1, 2]], [120, [2, 3, 3]], [300, [3, 4, 4, 5]], [1200, [4, 5, 6]], [100000, [6, 8, 10]]]
DENSE = [[40, [2, 3]], [120, [3, 4, 5]], [300, [4, 5, 6, 7]], [1200, [6, 8, 10]], [100000, [10, 14, 20]]]
FLAT = {"kiosk_area": 12, "flat_from_floors": 1, "hipped_min_rectangularity": 2.0, "compound_min_rectangularity": 2.0}
PITCHED = {"kiosk_area": 12, "flat_from_floors": 7, "hipped_min_rectangularity": 0.8, "compound_min_rectangularity": 0.55}
LOW_PITCHED = {"kiosk_area": 20, "flat_from_floors": 3, "hipped_min_rectangularity": 0.82}

# family -> what it builds with. "textures" swap a material slot for a Poly Haven scan; plaster is
# the wall, zinc_galv and zinc_rust are the two pitched-roof finishes the satellite colour picks from.
FAMILIES = {
    "mediterranean": {
        "title": "Mediterranean towns", "base": "global",
        "description": "Southern Europe and the Mediterranean coast: rendered walls in white, cream, ochre and faded pink, clay tile roofs, shuttered windows with small balconies, three to five storeys in old quarters, plane trees and palms.",
        "floors_by_area": MID, "roof_rules": PITCHED, "floor_height": 3.1, "ground_height": 3.5,
        "wall_colors": ["#f4efe8", "#efe6d2", "#ecd28a", "#e9bf6a", "#eab9ad", "#dc9c8f", "#b9cbd6", "#e3b98c", "#f2f0ea", "#c9d6b8"],
        "style_options": {"window_styles": ["glass"], "balconies": ["none", "top_floor", "every_floor"], "roof_colors": ["galvanised", "galvanised", "rusty"], "pitched_roofs": ["hipped_zinc", "gable_zinc"], "grime": [0.08, 0.3]},
        "textures": {"plaster": "white_plaster_rough_02", "zinc_galv": "clay_roof_tiles_02", "zinc_rust": "ceramic_roof_01", "paving": "cobblestone_04"},
        "street": {"wall_textures": [["plaster", 0.7], ["wall2", 0.3]], "sidewalk_width": 2.2},
        "extra_textures": {"wall2": "yellow_plaster"},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
    "north_europe": {
        "title": "Northern European brick towns", "base": "global",
        "description": "The Low Countries, Germany, Scandinavia and the Baltic: red and brown brick terraces and blocks, steep tiled or slate roofs, big windows, four to six storeys in town, linden and plane street trees, wide brick pavements.",
        "floors_by_area": MID, "roof_rules": PITCHED, "floor_height": 3.2, "ground_height": 3.6,
        "wall_colors": ["#ffffff", "#f2ece4", "#e7ddd0", "#d8cfc4"],
        "style_options": {"window_styles": ["glass"], "balconies": ["none", "none", "every_floor"], "roof_colors": ["galvanised", "rusty"], "pitched_roofs": ["gable_zinc", "gable_zinc", "hipped_zinc"], "grime": [0.05, 0.2]},
        "textures": {"plaster": "red_brick_03", "zinc_galv": "red_slate_roof_tiles_01", "zinc_rust": "roof_slates_02", "paving": "brick_pavement_02"},
        "street": {"wall_textures": [["plaster", 0.5], ["wall2", 0.3], ["wall3", 0.2]], "sidewalk_width": 3.0},
        "extra_textures": {"wall2": "brown_brick_02", "wall3": "white_plaster_02"},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
    "east_europe": {
        "title": "Eastern European estates", "base": "global",
        "description": "From Poland to Russia and the Balkans: prefabricated concrete panel blocks of five to nine storeys between older rendered houses with metal roofs, wide grassy yards, birch and linden trees.",
        "floors_by_area": [[60, [1, 2]], [200, [2, 3, 5]], [600, [5, 5, 9]], [100000, [9, 9, 12, 16]]], "roof_rules": LOW_PITCHED, "floor_height": 2.8, "ground_height": 3.2,
        "wall_colors": ["#e8e4dc", "#d9d4c8", "#e5dcc4", "#cfd3d1", "#e6d0c2", "#d6dccd"],
        "style_options": {"window_styles": ["glass"], "balconies": ["every_floor", "every_floor", "none"], "roof_colors": ["galvanised", "rusty"], "grime": [0.15, 0.45]},
        "textures": {"plaster": "concrete_panels", "zinc_galv": "box_profile_metal_sheet", "zinc_rust": "rusty_metal_sheet"},
        "street": {"wall_textures": [["plaster", 0.6], ["wall2", 0.4]]},
        "extra_textures": {"wall2": "grey_plaster_02"},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
    "north_america": {
        "title": "North American towns", "base": "global",
        "description": "US and Canadian towns and suburbs outside the big-city cores: detached houses in painted clapboard siding and brick under grey and brown shingle roofs, low commercial strips with flat roofs, lawns, broad-leaf street trees, wide roads.",
        "floors_by_area": [[60, [1]], [250, [1, 2, 2]], [800, [2, 2, 3]], [3000, [3, 4, 6]], [100000, [6, 10, 20]]], "roof_rules": PITCHED, "floor_height": 3.0, "ground_height": 3.6,
        "wall_colors": ["#f4f2ec", "#e3e1da", "#d7dcd8", "#c8d2d8", "#e8dcc6", "#d6cfc2", "#b9c4b8"],
        "style_options": {"window_styles": ["glass"], "balconies": ["none"], "roof_colors": ["galvanised", "rusty"], "pitched_roofs": ["gable_zinc", "hipped_zinc"], "grime": [0.02, 0.12], "awnings": ["fabric", "none"]},
        "textures": {"plaster": "white_planks_clean", "zinc_galv": "bitumen", "zinc_rust": "roof_slates_03"},
        "street": {"wall_textures": [["plaster", 0.6], ["wall2", 0.4]], "sidewalk_width": 1.8},
        "extra_textures": {"wall2": "red_brick"},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
    "latin_america": {
        "title": "Latin American barrios", "base": "global",
        "description": "Mexico, Central and South America and the Caribbean: two and three storey concrete and block houses painted in strong colours, flat roofs with black water tanks and rebar left for the next floor, clay tiles on older houses, overhead wires, palms and jacarandas.",
        "floors_by_area": LOW, "roof_rules": {"kiosk_area": 15, "flat_from_floors": 2, "hipped_min_rectangularity": 0.9}, "floor_height": 3.0, "ground_height": 3.4,
        "wall_colors": ["#e8c0c4", "#f0d27a", "#9cc7c2", "#e48f6a", "#b7d39b", "#f2ede2", "#d9a5cf", "#8fb3d9", "#f3b04e", "#e9e2d2"],
        "style_options": {"window_styles": ["glass_bars", "glass", "glass_bars"], "balconies": ["none", "top_floor"], "roof_colors": ["galvanised"], "water_tank_chance": 0.7, "grime": [0.15, 0.45], "awnings": ["fabric", "none", "none"], "sign_chance": 0.4},
        "textures": {"plaster": "painted_plaster_wall", "zinc_galv": "clay_roof_tiles", "roofdeck": "concrete_floor_worn_001"},
        "street": {"roof_deck": True, "roof_deck_tints": ["#c9c4bb", "#b8b2a8", "#d4cfc6"], "compound_walls": True, "wall_lines": 0, "wall_bases": [None, "#7a6a5a"]},
        "props": {"tree": TROPICAL_TREE, "palm": PALMS, "street_tree": PALM_STREET},
    },
    "south_asia": {
        "title": "South Asian cities", "base": "global",
        "description": "India, Pakistan, Bangladesh, Sri Lanka and Nepal: dense three to six storey concrete walk-ups, rain-stained paint in pastel and bright colours, flat roofs crowded with water tanks, balconies and window grilles, shops on the ground floor with awnings and signs.",
        "floors_by_area": [[40, [2, 3]], [120, [3, 4, 4]], [300, [4, 5, 6]], [1200, [5, 7, 9]], [100000, [8, 12, 16]]], "roof_rules": FLAT, "floor_height": 3.0, "ground_height": 3.5,
        "wall_colors": ["#efe7d6", "#e6d7a8", "#cfe0d4", "#e9c9b6", "#c9d6e3", "#f1ede4", "#e3cf8f", "#d8b7c4"],
        "style_options": {"window_styles": ["glass_bars", "louvre_bars", "glass_bars"], "balconies": ["every_floor", "every_floor", "top_floor"], "roof_colors": ["galvanised"], "water_tank_chance": 1.0, "grime": [0.3, 0.65], "awnings": ["fabric", "zinc", "none"], "sign_chance": 0.75},
        "textures": {"plaster": "worn_plaster_wall"},
        "street": {"sidewalk_width": 1.8},
        "props": {"tree": TROPICAL_TREE, "palm": PALMS},
    },
    "southeast_asia": {
        "title": "Southeast Asian shophouses", "base": "global",
        "description": "Thailand, Vietnam, Malaysia, Indonesia, the Philippines: narrow three and four storey shophouses with shops below, painted concrete fronts, metal and tile roofs, balconies, signs, scooters, tropical trees.",
        "floors_by_area": [[40, [1, 2]], [120, [3, 3, 4]], [300, [3, 4, 5]], [1200, [4, 6, 8]], [100000, [10, 16, 24]]], "roof_rules": {"kiosk_area": 15, "flat_from_floors": 3, "hipped_min_rectangularity": 0.85}, "floor_height": 3.2, "ground_height": 3.8,
        "wall_colors": ["#f0ece2", "#e9dca8", "#d4e0d8", "#efc9a8", "#c8d8e8", "#e6e1d6", "#f2d0d0"],
        "style_options": {"window_styles": ["glass", "glass_bars"], "balconies": ["every_floor", "top_floor", "none"], "roof_colors": ["galvanised", "rusty"], "water_tank_chance": 0.5, "grime": [0.2, 0.5], "awnings": ["fabric", "zinc"], "sign_chance": 0.8},
        "textures": {"plaster": "plastered_wall_04", "zinc_galv": "clay_roof_tiles_03"},
        "props": {"tree": TROPICAL_TREE, "palm": PALMS, "street_tree": PALM_STREET},
    },
    "east_asia": {
        "title": "East Asian cities", "base": "global",
        "description": "China, Korea, Taiwan and Hong Kong: tiled and rendered concrete blocks, residential towers in estates, flat roofs, air conditioners on every wall, lower old lanes with grey tile roofs.",
        "floors_by_area": DENSE, "roof_rules": FLAT, "floor_height": 3.0, "ground_height": 3.6,
        "wall_colors": ["#ece9e2", "#dcd7cc", "#e6dfd0", "#cfd2cf", "#e2d6c8", "#d8d0c4"],
        "style_options": {"window_styles": ["glass", "glass_bars"], "balconies": ["every_floor", "none"], "roof_colors": ["galvanised"], "water_tank_chance": 0.2, "grime": [0.1, 0.35], "awnings": ["fabric", "none"], "sign_chance": 0.6},
        "textures": {"plaster": "concrete_tile_facade"},
        "street": {"roof_deck": True, "roof_deck_tints": ["#c8c6c0", "#b9b7b0", "#d2cfc8"]},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
    "japan": {
        "title": "Japanese neighbourhoods", "base": "global",
        "description": "Japan: two and three storey houses in light siding and render under grey tile and metal roofs, packed tight on narrow lanes with no pavement, low walls and gates, small apartment blocks, utility poles.",
        "floors_by_area": [[40, [1, 2]], [150, [2, 2, 3]], [400, [3, 4, 5]], [1500, [5, 8, 10]], [100000, [10, 15, 20]]], "roof_rules": PITCHED, "floor_height": 2.9, "ground_height": 3.2,
        "wall_colors": ["#efede8", "#e2ded4", "#d6d3cc", "#e8e1d2", "#cfcac0", "#f4f2ee"],
        "style_options": {"window_styles": ["glass"], "balconies": ["top_floor", "every_floor", "none"], "roof_colors": ["galvanised", "rusty"], "pitched_roofs": ["gable_zinc", "hipped_zinc"], "grime": [0.03, 0.15], "awnings": ["none"]},
        "textures": {"plaster": "white_plaster_02", "zinc_galv": "patterned_slate_tiles", "zinc_rust": "box_profile_metal_sheet"},
        "street": {"sidewalk_width": 1.2},
        "props": {"tree": TEMPERATE_TREE},
    },
    "north_africa": {
        "title": "North African towns", "base": "global",
        "description": "Morocco to Egypt: whitewashed and ochre rendered houses of two to four storeys with flat roof terraces, small windows, plain walls to the street, palms, dusty streets.",
        "floors_by_area": LOW, "roof_rules": FLAT, "floor_height": 3.0, "ground_height": 3.4,
        "wall_colors": ["#f3efe6", "#e8d8b8", "#dcb98a", "#d79c78", "#efe4cf", "#c98f6a"],
        "style_options": {"window_styles": ["glass_bars", "louvre_bars"], "balconies": ["none", "top_floor"], "roof_colors": ["galvanised"], "water_tank_chance": 0.3, "grime": [0.15, 0.4], "awnings": ["fabric", "none"], "sign_chance": 0.4},
        "textures": {"plaster": "white_rough_plaster", "roofdeck": "clay_floor_001"},
        "street": {"roof_deck": True, "roof_deck_tints": ["#d9cbb2", "#cdbd9f", "#e4d8c4"], "road_dust": True, "sidewalk_dust": True},
        "props": {"tree": TROPICAL_TREE, "palm": PALMS, "street_tree": PALM_STREET},
    },
    "sahel": {
        "title": "Sahel earth towns", "base": "lagos",
        "description": "From northern Nigeria and Niger to Mali, Chad and Sudan: one and two storey houses of mud plaster and painted block behind compound walls, flat earth roofs, sandy streets, neem trees.",
        "floors_by_area": [[60, [1]], [200, [1, 1, 2]], [600, [1, 2, 2]], [100000, [2, 3, 4]]], "roof_rules": {"kiosk_area": 20, "flat_from_floors": 1, "hipped_min_rectangularity": 2.0, "compound_min_rectangularity": 2.0},
        "wall_colors": ["#c99a6a", "#b98a5c", "#d6b089", "#e1c7a2", "#a8754e", "#e9dcc4"],
        "style_options": {"window_styles": ["louvre_bars", "glass_bars"], "balconies": ["none"], "roof_colors": ["rusty"], "water_tank_chance": 0.2, "grime": [0.2, 0.5], "flats": False},
        "textures": {"plaster": "clay_plaster", "roofdeck": "brown_mud_dry"},
        "street": {"roof_deck": True, "roof_deck_tints": ["#b48a62", "#a37a55", "#c29a72"], "compound_walls": True, "wall_tints": ["#c99a6a", "#b98a5c", "#d6b089"]},
        "props": {"palm": {"files": ["palm_a.glb"], "park_spacing": 14, "open_ground_chance": 0.02}},
        "photo_regions": [],
    },
    "east_africa": {
        "title": "East and Southern African towns", "base": "global",
        "description": "Kenya, Tanzania, Uganda, Ethiopia, Rwanda and down to Zambia and Zimbabwe: rendered block houses with red, green and blue painted or rusted corrugated roofs, two to five storey blocks in town, compound walls with steel gates, jacarandas and eucalyptus.",
        "floors_by_area": [[40, [1]], [120, [1, 1, 2]], [300, [2, 3, 4]], [1200, [4, 5, 6]], [100000, [6, 8, 12]]], "roof_rules": LOW_PITCHED, "floor_height": 3.0, "ground_height": 3.5,
        "wall_colors": ["#efe8da", "#e6d8b8", "#d9cdb5", "#e9d0b6", "#c9d3c3", "#f2efe8"],
        "style_options": {"window_styles": ["glass_bars", "glass"], "balconies": ["none", "top_floor"], "roof_colors": ["rusty", "galvanised"], "water_tank_chance": 0.4, "grime": [0.1, 0.4], "awnings": ["zinc", "none"], "sign_chance": 0.5},
        "textures": {"plaster": "plastered_wall_02", "zinc_galv": "corrugated_iron_02", "zinc_rust": "rusty_corrugated_iron"},
        "street": {"compound_walls": True, "wall_lines": 1},
        "props": {"tree": TROPICAL_TREE},
    },
    "oceania": {
        "title": "Australian and New Zealand suburbs", "base": "global",
        "description": "Australia and New Zealand: single storey brick and weatherboard houses under red tile and painted corrugated iron roofs, lawns, gum trees, low commercial strips with flat roofs and verandas.",
        "floors_by_area": [[60, [1]], [400, [1, 1, 2]], [1500, [2, 3]], [100000, [4, 8, 15]]], "roof_rules": PITCHED, "floor_height": 3.0, "ground_height": 3.6,
        "wall_colors": ["#f3f1ea", "#e6dfd0", "#d8d2c4", "#c9cfc9"],
        "style_options": {"window_styles": ["glass"], "balconies": ["none"], "roof_colors": ["galvanised", "rusty"], "pitched_roofs": ["hipped_zinc", "hipped_zinc", "gable_zinc"], "grime": [0.02, 0.12], "awnings": ["zinc", "none"]},
        "textures": {"plaster": "red_bricks_04", "zinc_galv": "clay_roof_tiles_02", "zinc_rust": "corrugated_iron"},
        "street": {"wall_textures": [["plaster", 0.6], ["wall2", 0.4]]},
        "extra_textures": {"wall2": "white_planks_clean"},
        "props": {"tree": TEMPERATE_TREE, "street_tree": LINDEN_STREET},
    },
}

# ISO country -> family. Country packs with their own detail (Lagos, Gulf, UK) keep their rules.
COUNTRY = {}
for fam, isos in {
    "mediterranean": "PT ES IT GR MT CY HR SI ME AL MC SM VA AD IL LB TR",
    "north_europe": "NL BE LU DE DK SE NO FI IS AT CH FR LI EE LV LT",
    "east_europe": "PL CZ SK HU RO BG RS BA MK MD UA BY RU GE AM AZ KZ UZ KG TJ TM MN",
    "north_america": "US CA",
    "latin_america": "MX GT BZ SV HN NI CR PA CU DO HT JM PR TT BS BB CO VE EC PE BO CL AR UY PY BR GY SR",
    "south_asia": "IN PK BD LK NP BT MV AF",
    "southeast_asia": "TH VN MY ID PH KH MM LA SG BN TL",
    "east_asia": "CN KR KP TW HK MO",
    "japan": "JP",
    "north_africa": "MA DZ TN LY EG EH",
    "sahel": "NE ML BF TD SD MR ER",
    "east_africa": "KE TZ UG ET RW BI SS SO DJ ZM ZW MW MZ AO NA BW ZA LS SZ MG CD CG CF CM GA GQ",
    "oceania": "AU NZ FJ PG",
}.items():
    for iso in isos.split():
        COUNTRY[iso] = fam
SUBREGION = {"Southern Europe": "mediterranean", "Western Europe": "north_europe", "Northern Europe": "north_europe",
             "Eastern Europe": "east_europe", "Central Asia": "east_europe", "Northern America": "north_america",
             "Central America": "latin_america", "South America": "latin_america", "Caribbean": "latin_america",
             "Southern Asia": "south_asia", "South-Eastern Asia": "southeast_asia", "Eastern Asia": "east_asia",
             "Northern Africa": "north_africa", "Eastern Africa": "east_africa", "Middle Africa": "east_africa",
             "Southern Africa": "east_africa", "Australia and New Zealand": "oceania", "Melanesia": "oceania",
             "Polynesia": "oceania", "Micronesia": "oceania"}


def mean_hex(path: Path) -> str:
    a = np.asarray(Image.open(path).convert("RGB").resize((64, 64)), dtype=np.float32)
    m = a.reshape(-1, 3).mean(0)
    return "#" + "".join(f"{int(round(v)):02x}" for v in m)


PAVED = "concrete_floor_02"
GROUND = {"south_asia": "gravel_concrete_03", "southeast_asia": "concrete_floor_worn_001",
          "latin_america": "concrete_floor_worn_001", "mediterranean": PAVED, "north_europe": PAVED,
          "east_europe": PAVED, "north_america": PAVED, "east_asia": PAVED, "japan": PAVED, "oceania": PAVED}
NIGHT_MID = {"latin_america", "south_asia", "southeast_asia", "north_africa", "east_africa"}
NIGHT_LAGOS = {"sahel"}   # the rest inherit the global pack's well-lit night


def neutral_wall(path: Path, target=(206, 200, 192)):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    g = a.mean(2, keepdims=True)                     # keep the grain, drop the scan's own colour
    g = g / max(float(g.mean()), 1.0)
    g = 1.0 + (g - 1.0) * 0.8                         # a touch softer so the paint reads evenly
    out = np.clip(g * np.array(target, dtype=np.float32), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(path, quality=92)


def write(name: str, f: dict):
    d = PACKS / name
    (d / "textures").mkdir(parents=True, exist_ok=True)
    tex = dict(f.get("textures", {}))
    tex.update(f.get("extra_textures", {}))
    # open ground between buildings: Lagos' red laterite only fits West Africa
    if name in GROUND and "ground" not in tex:
        tex["ground"] = GROUND[name]
    for slot, pid in tex.items():
        fetch(pid, slot, d / "textures")
    pack = {"extends": f["base"], "name": name, "title": f["title"], "description": f["description"],
            "family": name, "satellite_roofs": True}
    for k in ("floors_by_area", "roof_rules", "floor_height", "ground_height", "wall_colors", "style_options", "photo_regions"):
        if k in f:
            pack[k] = f[k]
    pack["market_floor_bonus"] = 0
    # open and glazed shops show packed shelves of stock; Sahel markets also use the Lagos cloth photos
    pack["photo_regions"] = ["lagos", "shelves"] if name in NIGHT_LAGOS else ["shelves"]
    # shopfronts: Lagos' zinc canopies over every shop belong to West Africa; elsewhere it is a
    # fabric awning over some shops and a plain fascia over the rest
    so = pack.setdefault("style_options", {})
    if "awnings" not in so and name not in NIGHT_LAGOS:
        so["awnings"] = ["zinc", "fabric", "none", "none"] if name in NIGHT_MID else ["fabric", "none", "none"]
    if "awning_colors" in f:
        pack["awning_colors"] = f["awning_colors"]
    elif name not in NIGHT_MID | NIGHT_LAGOS:
        pack["awning_colors"] = ["#2f4a3a", "#6b2328", "#e8e0cf", "#1f2f45", "#3b3b3b"]
    # the stock building models are Lagos and Gulf blocks: a family builds every house from its rules
    pack["building_models"] = f.get("building_models", [])
    rules = dict(f.get("street", {}))
    # the colour each pitched-roof finish shows from above, so a satellite roof colour can pick
    # the finish it is nearest to and tint it the rest of the way
    means = {}
    for slot in ("zinc_galv", "zinc_rust", "roofdeck"):
        p = d / "textures" / f"{slot}_color.jpg"
        if p.exists():
            means[slot] = mean_hex(p)
    rules["roof_finish_means"] = means
    # what each wall slot is made of, so a building the map tags as brick or stone gets that wall
    kinds = {}
    for slot in ("plaster", "wall2", "wall3", "wall4"):
        pid = tex.get(slot, "")
        for word, kind in (("brick", "brick"), ("stone", "stone"), ("sandstone", "stone"), ("plank", "wood"),
                           ("concrete", "concrete"), ("plaster", "plaster"), ("stucco", "plaster")):
            if word in pid:
                kinds.setdefault(kind, slot)
                break
    rules["facade_materials"] = kinds
    # painted walls: the scan only gives the grain, the pack's wall colours give the paint. Scans
    # come in all shades (mossy, sooty, ochre), so bring each to the same light neutral base.
    natural = {s for k, s in kinds.items() if k in ("brick", "stone", "wood")}
    for slot in ("plaster", "wall2", "wall3", "wall4"):
        p = d / "textures" / f"{slot}_color.jpg"
        if p.exists() and slot not in natural:
            neutral_wall(p)
    # how the place lights up at night: rich cities keep every lamp and most windows on, others
    # have outages and fewer lit rooms (the Lagos mix is the code's default)
    if name in NIGHT_MID:
        rules["night"] = {"lit_fracs": [0.1, 0.25, 0.4, 0.55, 0.7], "lit_warm": [0.4, 0.85], "streetlight_off": 0.08,
                          "streetlight_sodium": 0.6, "gate_bulbs": 0.45, "city_glow": [0.1, 0.06, 0.03]}
    elif name in NIGHT_LAGOS:
        rules["night"] = {"lit_fracs": [0.0, 0.15, 0.25, 0.35, 0.5, 0.65], "lit_warm": [0.35, 0.8],
                          "streetlight_off": 0.22, "streetlight_sodium": 0.6, "gate_bulbs": 0.65,
                          "city_glow": [0.1, 0.055, 0.028]}
    # skylines that light their towers' crowns at night (Shanghai, Shenzhen, Seoul, Tokyo)
    if name in ("east_asia", "japan"):
        rules.setdefault("night", {})["tower_crowns"] = {
            "min_height": 80, "colors": ["cool", "blue", "gold", "violet"] if name == "east_asia" else ["cool", "gold"]}
    # modern towers are glass curtain walls; East Asian business districts almost all of them
    if name in ("east_asia", "japan"):
        rules["sphere_tint"] = "rose"     # TV tower pearls (Shanghai's Oriental Pearl)
        rules["curtain_wall"] = {"min_height": 45, "chance": 0.9, "always_above": 80,
                                 "tints": ["blue", "silver", "green", "dark", "blue", "silver"]}
    else:
        rules.setdefault("curtain_wall", {"min_height": 70, "chance": 0.65,
                                          "tints": ["blue", "silver", "dark", "green"]})
    # shops by day: rich towns have glazed shopfronts; elsewhere rolling shutters, mostly up in
    # the daytime, with no generator or plastic chairs out front outside West Africa
    if name in NIGHT_MID:
        rules.setdefault("shop_open_chance", 0.85)
        rules.setdefault("shop_kit", False)
    elif name not in NIGHT_LAGOS:
        rules.setdefault("shopfronts", "glazed")
        rules.setdefault("shop_kit", False)
    pack["street_rules"] = rules
    pack["props"] = dict(f.get("props", {}))
    if name in NIGHT_MID:   # lamps on the main and side streets, further apart than in rich cities
        pack["props"].setdefault("streetlight", {"file": "streetlight.glb", "spacing": 45,
                                                 "classes": ["primary", "secondary", "tertiary", "residential"]})
    if name not in NIGHT_MID | NIGHT_LAGOS:
        # plastic chairs and crates out on the kerb are a West African street; leave them out
        for k in ("chair", "clutter"):
            pack["props"].setdefault(k, None)
    (d / "pack.json").write_text(json.dumps(pack, indent=1))
    print("wrote", name, means, flush=True)


def regions():
    p = PACKS / "regions.json"
    r = json.loads(p.read_text())
    keep = {k: v for k, v in r["countries"].items() if v in ("lagos", "gulf", "uk_oldtown")}
    r["countries"] = {**COUNTRY, **keep}
    sub = {k: v for k, v in r["subregions"].items() if v in ("lagos", "gulf")}
    r["subregions"] = {**SUBREGION, **sub}
    r["note"] = ("How a place picks its style pack. Rules are tried in order: the first city box that holds "
                 "the place, then its country, then its part of the world, then the fallback. Countries map to "
                 "a world family (tools/make_families.py); detailed city packs sit inside their family.")
    p.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    only = sys.argv[1:]
    for n, f in FAMILIES.items():
        if not only or n in only:
            write(n, f)
    regions()
