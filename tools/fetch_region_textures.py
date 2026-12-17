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
    "nyc": {"plaster": "red_brick_03", "concrete": "concrete_pavement", "asphalt": "asphalt_02"},
    "gulf": {"plaster": "white_stucco_02", "concrete": "concrete_tiles", "asphalt": "asphalt_02",
             "blockwall": "beige_wall_001"},
    "uk_oldtown": {"plaster": "large_sandstone_blocks", "zinc_galv": "roof_slates_02",
                   "zinc_rust": "roof_slates_03", "concrete": "precast_stone_paving",
                   "asphalt": "worn_asphalt", "blockwall": "old_stone_wall_02"},
}
MAPS = {"Diffuse": "color", "nor_gl": "normal", "Rough": "rough"}


def fetch(pid: str, slot: str, dest: Path, size: int = 1024):
    files = requests.get(f"https://api.polyhaven.com/files/{pid}", headers=UA, timeout=60).json()
    for key, suffix in MAPS.items():
        out = dest / f"{slot}_{suffix}.jpg"
        if out.exists() or key not in files:
            continue
        url = files[key]["1k"]["jpg"]["url"]
        img = Image.open(io.BytesIO(requests.get(url, headers=UA, timeout=120).content)).convert("RGB")
        img.resize((size, size), Image.LANCZOS).save(out, quality=90)
        print(" ", out.relative_to(PACKS))


def main(only=None):
    for pack, slots in REGION_TEXTURES.items():
        if only and pack not in only:
            continue
        dest = PACKS / pack / "textures"
        dest.mkdir(parents=True, exist_ok=True)
        for slot, pid in slots.items():
            fetch(pid, slot, dest)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
