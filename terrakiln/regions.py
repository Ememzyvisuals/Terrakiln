"""Which style pack a place gets, from where it is on earth.

A typed place name becomes a box on the map; its centre is looked up here in a bundled table of
country outlines (Natural Earth, simplified), then matched against stylepacks/regions.json:
a city box first, then the country, then the part of the world, then a plain global pack. So a
street in Dubai is built from the Gulf pack and a New York block from the New York pack, and
neither ever falls back on Lagos parts unless it is in West Africa.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .stylepack import PACKS_DIR

DATA = Path(__file__).parent / "data" / "countries.json"
RULES = PACKS_DIR / "regions.json"


def _in_ring(x: float, y: float, ring) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _in_polygon(x, y, rings) -> bool:
    return _in_ring(x, y, rings[0]) and not any(_in_ring(x, y, h) for h in rings[1:])


@lru_cache(maxsize=1)
def _countries():
    out = []
    for c in json.loads(DATA.read_text()):
        polys = [c["coordinates"]] if c["type"] == "Polygon" else c["coordinates"]
        xs = [p[0] for poly in polys for p in poly[0]]
        ys = [p[1] for poly in polys for p in poly[0]]
        out.append((c, polys, (min(xs), min(ys), max(xs), max(ys))))
    return out


def country_at(lon: float, lat: float) -> dict | None:
    """The country under a point, or the nearest one within about 20 km (a coastal point can sit
    just off a simplified outline)."""
    for c, polys, (x0, y0, x1, y1) in _countries():
        if x0 <= lon <= x1 and y0 <= lat <= y1 and any(_in_polygon(lon, lat, p) for p in polys):
            return c
    best, bd = None, 0.2 ** 2
    for c, polys, (x0, y0, x1, y1) in _countries():
        if not (x0 - 0.2 <= lon <= x1 + 0.2 and y0 - 0.2 <= lat <= y1 + 0.2):
            continue
        for poly in polys:
            for px, py in poly[0]:
                d = (px - lon) ** 2 + (py - lat) ** 2
                if d < bd:
                    best, bd = c, d
    return best


def _have(pack: str) -> bool:
    return (PACKS_DIR / pack / "pack.json").exists()


def pack_for_point(lon: float, lat: float) -> dict:
    """{"pack", "why", "country", "region"} for a point: the first rule whose pack exists."""
    rules = json.loads(RULES.read_text())
    c = country_at(lon, lat)
    tried = []
    for city in rules["cities"]:
        x0, y0, x1, y1 = city["bbox"]
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            tried.append((city["pack"], f"inside {city['name']}"))
    if c:
        if c["iso"] in rules["countries"]:
            tried.append((rules["countries"][c["iso"]], f"in {c['name']}"))
        if c["region"] in rules["subregions"]:
            tried.append((rules["subregions"][c["region"]], f"in {c['region']}"))
    tried.append((rules["fallback"], "no closer pack yet"))
    for pack, why in tried:
        if _have(pack):
            return {"pack": pack, "why": why, "country": c["name"] if c else None,
                    "region": c["region"] if c else None}
    return {"pack": "lagos", "why": "no packs found", "country": None, "region": None}


def pack_for_bbox(bbox) -> dict:
    w, s, e, n = bbox
    return pack_for_point((w + e) / 2, (s + n) / 2)
