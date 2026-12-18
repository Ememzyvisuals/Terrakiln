"""The city past the build's edge, for skyline shots (render only).

A flat satellite photo of a dense city, seen from a low camera, reads as a grey sea. So a ring of
plain blocks is raised around the build from the map's own footprints and heights: glass towers
where they are tall, windowed blocks where they are not. No props, no detail; it only has to hold
the horizon the way the real city does, by day and with lit windows at night.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

RING_M = 1500.0


def context_buildings(folder: Path, bbox, ring_m: float = RING_M, log=print) -> list[dict]:
    """Map buildings in a ring around the area (cached in raw/context_buildings.json)."""
    from .fetch import fetch_overture_layer, latest_overture_release
    cache = folder / "raw" / "context_buildings.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        w, s, e, n = bbox
        lat = (s + n) / 2
        dlat = ring_m / 111320.0
        dlon = ring_m / (111320.0 * math.cos(math.radians(lat)))
        big = (w - dlon, s - dlat, e + dlon, n + dlat)
        got = fetch_overture_layer("buildings", big, latest_overture_release())
        rows = []
        for r in got:
            g = r["geometry"]
            if g is None or g.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            c = g.centroid
            if w <= c.x <= e and s <= c.y <= n:
                continue                    # inside the build: it has its own
            g = g.simplify(0.000015)
            if g.area * 111320.0 ** 2 * math.cos(math.radians(lat)) < 60:
                continue                    # sheds and kiosks do not show from a kilometre away
            rows.append({"geometry": shapely.to_wkt(g, rounding_precision=7), "height": r.get("height"),
                         "num_floors": r.get("num_floors")})
        cache.write_text(json.dumps(rows))
        log(f"  context city: {len(rows)} buildings around the area")
    for r in rows:
        r["geometry"] = shapely.from_wkt(r["geometry"])
    return rows


def context_city_mesh(layout, rows, path: Path, ground_z: float = -0.7):
    """Extrude the ring's footprints into a render-only mesh (geometry.Buf npz)."""
    from .geometry import Buf, cap_polygon, flat, rgb
    from .layout import Projector
    pj = Projector(layout["bbox"])
    fx0, fy0, fx1, fy1 = layout["frame"]
    fbox = shapely.box(fx0 - 5, fy0 - 5, fx1 + 5, fy1 + 5)
    cw = (layout.get("street_rules") or {}).get("curtain_wall") or {}
    tall_at = float(cw.get("min_height", 70))
    tints = cw.get("tints", ["blue", "silver", "dark", "green"])
    buf = Buf()
    roof = rgb("#8e8f8f")
    n = 0
    for k, r in enumerate(rows):
        g = pj.geom(r["geometry"])
        for poly in getattr(g, "geoms", [g]):
            if poly.is_empty or poly.geom_type != "Polygon" or fbox.intersects(poly):
                continue
            h = r.get("height") or ((r.get("num_floors") or 0) * 3.3) or 12.0
            h = float(max(4.0, min(h, 700.0)))
            ext = np.asarray(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords)[:-1]
            if h >= tall_at and cw:
                mat = f"curtain_{tints[k % len(tints)]}_{k % 4}"
            else:
                mat = f"curtain_block_{k % 4}"
            z0, z1 = ground_z, ground_z + h
            run = 0.0
            for i in range(len(ext)):
                a, c = ext[i], ext[(i + 1) % len(ext)]
                L = float(np.hypot(*(c - a)))
                if L < 0.5:
                    continue
                buf.quad(mat, (*a, z0), (*c, z0), (*c, z1), (*a, z1),
                         [[run / 1.5, 0.0], [(run + L) / 1.5, 0.0], [(run + L) / 1.5, h / 3.6], [run / 1.5, h / 3.6]],
                         rgb("#ffffff"))
                run += L
            cap_polygon(buf, "concrete", poly, flat(z1), roof)
            n += 1
    if not n:
        return None
    flat_arr = {f"{m}|{kk}": val for m, d in buf.arrays().items() for kk, val in d.items()}
    np.savez_compressed(path, **flat_arr)
    return path
