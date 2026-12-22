"""Download the scanned (Poly Haven, CC0) surfaces each region pack swaps in for the Lagos ones.

A pack only holds what differs from the pack it extends: New York swaps the painted plaster for
red brick, Dubai for smooth sand-coloured stucco, the Scottish old town for sandstone blocks and
slate roofs. Run once: python tools/fetch_region_textures.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import requests
from PIL import Image

UA = {"User-Agent": "TerrakilnBot/0.7 (open-source map-to-3D builder)"}
PACKS = Path(__file__).resolve().parent.parent / "terrakiln" / "stylepacks"
# pack -> material slot -> Poly Haven texture id
REGION_TEXTURES = {
    "nyc": {"plaster": "red_brick_03", "paving": "concrete_pavement_03", "asphalt": "asphalt_02",
            "roofdeck": "tarred_gravel", "wall2": "sandstone_blocks_08", "wall3": "brick_wall_10",
            "wall4": "brown_brick_02"},
    "gulf": {"plaster": "white_stucco_02", "paving": "hexagonal_concrete_paving", "asphalt": "clean_asphalt",
             "blockwall": "beige_wall_001", "roofdeck": "concrete_pavement"},
    "uk_oldtown": {"plaster": "large_sandstone_blocks", "zinc_galv": "roof_slates_02",
                   "zinc_rust": "roof_slates_03", "paving": "precast_stone_paving",
                   "asphalt": "asphalt_02", "blockwall": "old_stone_wall_02", "roofdeck": "tarred_gravel",
                   "ground": "square_cobblestone"},
    # Johannesburg: red face brick and painted plaster, charcoal concrete roof tiles and terracotta
    "johannesburg": {"wall2": "brick_wall_09", "zinc_galv": "grey_roof_01", "zinc_rust": "clay_roof_tiles_02",
                     "blockwall": "concrete_wall_004", "paving": "concrete_pavement_02"},
    # Cairo: red brick infill in a concrete frame, dusty sand-coloured plaster, broken concrete roofs
    "cairo": {"wall2": "brick_wall_006", "wall3": "concrete_wall_008", "roofdeck": "concrete_floor_damaged_01",
              "paving": "concrete_tiles"},
    # roofs the map says are tiled or slated, and railway ballast, for every pack (the Lagos pack is
    # the root every other pack extends; roof pictures turned so the courses run across the slope)
    "lagos": {"roof_tiles": "clay_roof_tiles_02", "roof_slate": "grey_roof_tiles_02", "ballast": "gravel_stones"},
    # Nairobi: the grey dressed stone of the city's older blocks
    "nairobi": {"wall2": "medieval_blocks_02"},
}
MAPS = {"Diffuse": "color", "nor_gl": "normal", "Rough": "rough"}


# colour maps that need changing: New York pavement slabs are light cool grey (the scan is warm
# and dark), and its brownstone is dressed sandstone stained chocolate brown
# tiles: the scan is an n by n grid of pavers in two tones, which reads as a checkerboard on a
# New York sidewalk; give every paver the same mean and spread, keeping the grain and the joints
POST = {("nyc", "paving"): {"sat": 0.12, "tiles": 7, "bright": 2.2},
        ("nyc", "wall2"): {"sat": 0.5, "mult": "#8c6452", "bright": 0.75},
        ("nyc", "wall4"): {"sat": 0.55, "bright": 0.8},
        ("uk_oldtown", "zinc_galv"): {"sat": 0.5, "bright": 0.55},
        ("uk_oldtown", "zinc_rust"): {"sat": 0.5, "bright": 0.5},
        ("uk_oldtown", "ground"): {"sat": 0.25, "bright": 1.1},
        ("johannesburg", "zinc_galv"): {"sat": 0.4, "bright": 0.7},
        ("cairo", "wall3"): {"sat": 0.7, "mult": "#d8c4a0", "bright": 0.95},
        ("nairobi", "wall2"): {"sat": 0.35, "bright": 1.05}}  # grey granite setts, not brown


def fetch(pid: str, slot: str, dest: Path, size: int = 1024, post: dict | None = None):
    files = requests.get(f"https://api.polyhaven.com/files/{pid}", headers=UA, timeout=60).json()
    for key, suffix in MAPS.items():
        out = dest / f"{slot}_{suffix}.jpg"
        if out.exists() or key not in files:
            continue
        url = files[key]["1k"]["jpg"]["url"]
        img = Image.open(io.BytesIO(requests.get(url, headers=UA, timeout=120).content)).convert("RGB")
        img = img.resize((size, size), Image.LANCZOS)
        if slot.startswith("roof_"):
            # roofs map the slope along the picture's width, so the tile rows must run up and down it
            img = img.transpose(Image.ROTATE_90)
            if suffix == "normal":   # turn the normals with the picture: (x, y) becomes (-y, x)
                import numpy as np
                a = np.asarray(img, dtype=np.float32)
                r_, g_ = a[..., 0].copy(), a[..., 1].copy()
                a[..., 0], a[..., 1] = 255 - g_, r_
                img = Image.fromarray(a.astype(np.uint8))
        if post and suffix == "color":
            from PIL import ImageEnhance, ImageChops
            if "sat" in post:
                img = ImageEnhance.Color(img).enhance(post["sat"])
            if "mult" in post:
                h = post["mult"]
                img = ImageChops.multiply(img, Image.new("RGB", img.size, tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))))
                img = ImageEnhance.Brightness(img).enhance(1.6)
            if "tiles" in post:
                import numpy as np
                a = np.asarray(img, dtype=np.float32)
                n = post["tiles"]
                lum = a.mean(2)
                gm, gs = a.reshape(-1, 3).mean(0), lum.std()
                e = np.linspace(0, size, n + 1).round().astype(int)
                for i in range(n):
                    for j in range(n):
                        sl = (slice(e[i] + 3, e[i + 1] - 3), slice(e[j] + 3, e[j + 1] - 3))
                        t = lum[sl]
                        k = gs / max(t.std(), 1e-3)
                        full = (slice(e[i], e[i + 1]), slice(e[j], e[j + 1]))
                        tm = a[sl].reshape(-1, 3).mean(0)
                        a[full] = (a[full] - tm) * min(k, 1.6) + gm
                img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
            if "flatten" in post:
                import numpy as np
                from PIL import ImageFilter
                a = np.asarray(img, dtype=np.float32)
                big = Image.fromarray(np.tile(a, (3, 3, 1)).astype(np.uint8))  # wrap, so it still tiles
                low = np.asarray(big.filter(ImageFilter.GaussianBlur(post["flatten"])), dtype=np.float32)
                low = low[size:2 * size, size:2 * size]
                a = a - low + a.reshape(-1, 3).mean(0)
                img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
            if "bright" in post:
                img = ImageEnhance.Brightness(img).enhance(post["bright"])
        img.save(out, quality=90)
        print(" ", out.relative_to(PACKS))


def main(only=None):
    for pack, slots in REGION_TEXTURES.items():
        if only and pack not in only:
            continue
        dest = PACKS / pack / "textures"
        dest.mkdir(parents=True, exist_ok=True)
        for slot, pid in slots.items():
            fetch(pid, slot, dest, post=POST.get((pack, slot)))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
