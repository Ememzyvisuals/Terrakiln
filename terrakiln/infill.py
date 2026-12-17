"""Fill in the buildings the map is missing.

Mapped footprints in Lagos cover only part of what is really built. Google's Open Buildings 2.5D
raster (saved as raw/heights_obt.tif: band 1 height, band 2 building presence, 0.5 m pixels) shows
where buildings stand from satellite images. Every built patch that no mapped footprint covers
becomes one or more buildings here, cut into plot-sized blocks the way Lagos streets are built:
a row of houses wall to wall, a compound split into its blocks. The result is a list of building
records in the same shape as the fetched ones, so the rest of the build treats them the same.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import Polygon, box
from shapely import affinity


def _cells(poly: Polygon, rng) -> list[Polygon]:
    """Cut a built patch into plot-sized buildings along its own axes."""
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return []
    c = np.asarray(mrr.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    L1, L2 = np.hypot(*e1), np.hypot(*e2)
    if L1 < L2:
        e1, e2, L1, L2 = e2, e1, L2, L1
    ang = np.degrees(np.arctan2(e1[1], e1[0]))
    cen = mrr.centroid
    p = affinity.rotate(poly, -ang, origin=cen)
    x0, y0, x1, y1 = p.bounds
    xs = [x0]
    while xs[-1] < x1 - 1e-6:
        xs.append(min(x1, xs[-1] + rng.uniform(9.0, 16.0)))
    if x1 - xs[-2] < 6.0 and len(xs) > 2:   # no sliver at the end
        xs.pop(-2)
    ys = [y0]
    while ys[-1] < y1 - 1e-6:
        ys.append(min(y1, ys[-1] + rng.uniform(14.0, 22.0)))
    if y1 - ys[-2] < 7.0 and len(ys) > 2:
        ys.pop(-2)
    out = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cell = box(xs[i] + 0.35, ys[j] + 0.35, xs[i + 1] - 0.35, ys[j + 1] - 0.35)
            q = cell.intersection(p)
            for g in getattr(q, "geoms", [q]):
                if g.geom_type == "Polygon" and g.area >= 22:
                    # square it up: a house is a box, not the blob the satellite saw
                    r = g.minimum_rotated_rectangle
                    if r.geom_type == "Polygon" and g.area / max(r.area, 1) > 0.72:
                        g = r
                    out.append(affinity.rotate(g, ang, origin=cen))
    return out


def missing_buildings(raw: Path, mapped: list, keep_out, log=print) -> list[dict]:
    """Records (WGS84 shapely geometry, id, no tags) for built ground no mapped footprint covers.

    mapped: the fetched building rows (shapely geometry in lon/lat).
    keep_out: a lon/lat shapely geometry (roads, water) that no new building may touch.
    """
    rows = []
    # first Google's own building outlines (Open Buildings v3), where saved: real shapes
    gp = raw / "google_open_buildings.json"
    if gp.exists():
        import json
        from shapely.strtree import STRtree
        have_ll = [r["geometry"] for r in mapped if r.get("geometry") is not None]
        tree = STRtree(have_ll) if have_ll else None
        ko_p = shapely.prepared.prep(keep_out) if keep_out is not None and not keep_out.is_empty else None
        for g in json.loads(gp.read_text()):
            if g.get("confidence", 0) < 0.7:
                continue
            poly = shapely.from_wkt(g["geometry"])
            if tree is not None and any(poly.intersection(have_ll[int(i)]).area > 0.25 * poly.area
                                        for i in tree.query(poly)):
                continue
            if ko_p is not None and ko_p.intersects(poly):
                continue
            rows.append({"id": "gob-" + hashlib.md5(g["geometry"].encode()).hexdigest()[:16],
                         "geometry": poly, "source": "google_open_buildings_v3", "is_underground": False})
        log(f"  buildings added from Google's outlines: {len(rows)}")
        mapped = list(mapped) + rows
    p = raw / "heights_obt.tif"
    if not p.exists():
        return rows
    import rasterio
    from rasterio.features import rasterize, shapes
    from pyproj import Transformer
    from scipy import ndimage

    with rasterio.open(p) as ds:
        h, pres, tr, crs = ds.read(1), ds.read(2), ds.transform, ds.crs.to_epsg()
    fwd = Transformer.from_crs(4326, crs, always_xy=True)
    inv = Transformer.from_crs(crs, 4326, always_xy=True)

    def to_m(g):
        return shapely.transform(g, lambda a: np.column_stack(fwd.transform(a[:, 0], a[:, 1])))

    def to_ll(g):
        return shapely.transform(g, lambda a: np.column_stack(inv.transform(a[:, 0], a[:, 1])))

    built = (pres > 0.5) & (h > 2.5)
    have = [to_m(r["geometry"]).buffer(2.0) for r in mapped if r.get("geometry") is not None]
    if have:
        built &= rasterize([(g, 1) for g in have], out_shape=h.shape, transform=tr) == 0
    if keep_out is not None and not keep_out.is_empty:
        ko = to_m(keep_out)
        built &= rasterize([(ko, 1)], out_shape=h.shape, transform=tr, all_touched=True) == 0
    # drop specks and thin edges left round mapped buildings
    built = ndimage.binary_opening(built, structure=np.ones((5, 5)))
    n_outline = len(rows)
    ko_m = to_m(keep_out) if keep_out is not None and not keep_out.is_empty else None
    for geom, v in shapes(built.astype(np.uint8), mask=built, transform=tr):
        if not v:
            continue
        poly = shapely.geometry.shape(geom).simplify(0.6)
        if poly.geom_type != "Polygon" or poly.area < 30:
            continue
        key = f"{poly.centroid.x:.0f},{poly.centroid.y:.0f}"
        rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
        cells = _cells(poly, rng) if poly.area > 140 else [poly.minimum_rotated_rectangle]
        for k, c in enumerate(cells):
            if ko_m is not None and c.intersects(ko_m):
                c = c.difference(ko_m.buffer(0.5))
                if c.geom_type != "Polygon" or c.area < 22:
                    continue
            rows.append({"id": f"gob-{hashlib.md5(f'{key}/{k}'.encode()).hexdigest()[:16]}",
                         "geometry": to_ll(c), "source": "google_open_buildings_2.5d",
                         "is_underground": False})
    log(f"  missing buildings filled from Google 2.5D: {len(rows) - n_outline}")
    return rows
