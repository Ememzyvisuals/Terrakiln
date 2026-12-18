"""What the ground really is, from a satellite photo.

Esri's World Imagery tiles are a free satellite and aerial photo of the whole world. Stitched over
the area they show where the ground is green (grass, bush) and where it is bare earth, sand or
concrete. Green patches become grass in the build and everything else stays bare, so a place gets
the lawns it really has: none in a packed market, plenty on a leafy campus, anywhere on earth.
"""
from __future__ import annotations

import io
import math
import time
from pathlib import Path

import numpy as np

TILE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
UA = "TerrakilnBot/0.7 (open-source map-to-3D builder)"


def _tile_xy(lon, lat, z):
    s = math.sin(math.radians(lat))
    n = 2 ** z
    return (lon + 180) / 360 * n, (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n


def fetch_imagery(raw: Path, bbox: tuple, z: int = 17, log=print) -> Path | None:
    """Stitch the satellite tiles over bbox into raw/imagery.tif (EPSG:3857, RGB)."""
    out = raw / "imagery.tif"
    if out.exists():
        return out
    import requests
    import rasterio
    from rasterio.transform import from_bounds
    from PIL import Image
    w, s, e, n = bbox
    fx0, fy0 = _tile_xy(w, n, z)
    fx1, fy1 = _tile_xy(e, s, z)
    tx0, ty0, tx1, ty1 = int(fx0), int(fy0), int(fx1), int(fy1)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 400:
        log("  satellite photo: area too big for one fetch, skipped")
        return None
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    try:
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                r = sess.get(TILE.format(z=z, y=ty, x=tx), timeout=30)
                r.raise_for_status()
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = np.asarray(im)
                time.sleep(0.05)
    except Exception as ex:
        log(f"  satellite photo not available ({type(ex).__name__}); ground stays estimated")
        return None
    R = 6378137.0
    size = 2 * math.pi * R / 2 ** z

    def mx(t):
        return -math.pi * R + t * size

    def my(t):
        return math.pi * R - t * size
    tr = from_bounds(mx(tx0), my(ty1 + 1), mx(tx1 + 1), my(ty0), mosaic.shape[1], mosaic.shape[0])
    with rasterio.open(out, "w", driver="GTiff", width=mosaic.shape[1], height=mosaic.shape[0], count=3,
                       dtype="uint8", crs="EPSG:3857", transform=tr, compress="jpeg") as dst:
        dst.write(mosaic.transpose(2, 0, 1))
    log(f"  satellite photo saved: {mosaic.shape[1]}x{mosaic.shape[0]} px")
    return out


def _classes(raw: Path):
    """Vegetation and tree masks from the satellite photo, with its transform."""
    import rasterio
    from scipy import ndimage
    with rasterio.open(raw / "imagery.tif") as ds:
        a, tr = ds.read().astype(np.float32) / 255.0, ds.transform
    r, g, b = a
    mx, mn = a.max(0), a.min(0)
    sat = (mx - mn) / (mx + 1e-6)
    veg = (g > r * 1.06) & (g > b * 1.04) & (sat > 0.12)
    lv = ndimage.uniform_filter(g, 7)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(g * g, 7) - lv * lv, 0))
    tree = veg & ((mx < 0.33) | (sd > 0.045))     # crowns: dark and rough; grass: lighter and smooth
    veg = ndimage.binary_closing(ndimage.binary_opening(veg, np.ones((3, 3))), np.ones((5, 5)))
    tree = ndimage.binary_opening(ndimage.binary_closing(tree, np.ones((3, 3))), np.ones((5, 5)))
    return veg, tree, tr


def _to_local(proj):
    from pyproj import Transformer
    t = Transformer.from_crs(3857, proj.epsg, always_xy=True)

    def f(c):
        x, y = t.transform(c[:, 0], c[:, 1])
        return np.column_stack([np.asarray(x) - proj.x0, np.asarray(y) - proj.y0])
    return f


def green_ground(raw: Path, proj, frame, log=print) -> list:
    """Polygons (local metres) where the satellite photo shows green ground cover."""
    if not (raw / "imagery.tif").exists():
        return []
    import shapely
    from rasterio.features import shapes
    veg, _, tr = _classes(raw)
    f = _to_local(proj)
    out = []
    for geom, v in shapes(veg.astype(np.uint8), mask=veg, transform=tr):
        poly = shapely.geometry.shape(geom)
        if poly.area < 35:
            continue
        poly = shapely.transform(poly, f).simplify(1.2).buffer(0).intersection(frame)
        for q in getattr(poly, "geoms", [poly]):
            if q.geom_type == "Polygon" and q.area >= 20:
                out.append(q)
    log(f"  green ground from the satellite photo: {sum(q.area for q in out) / max(frame.area, 1):.0%} of the area")
    return out


def tree_points(raw: Path, proj, frame, blocked, per_m2=1 / 65.0, cap=6000, log=print) -> list:
    """Trunk positions (local metres) spread through the crowns the satellite photo shows."""
    if not (raw / "imagery.tif").exists():
        return []
    import shapely
    from shapely.geometry import Point
    from rasterio.features import shapes
    _, tree, tr = _classes(raw)
    f = _to_local(proj)
    polys = []
    for geom, v in shapes(tree.astype(np.uint8), mask=tree, transform=tr):
        p = shapely.transform(shapely.geometry.shape(geom), f).buffer(0)
        if p.area >= 18:
            polys.append(p)
    if not polys:
        return []
    area = shapely.union_all(polys).intersection(frame)
    if blocked is not None and not blocked.is_empty:
        area = area.difference(blocked)
    if area.is_empty:
        return []
    n = min(cap, int(area.area * per_m2))
    rng = np.random.default_rng(11)
    prep = shapely.prepared.prep(area)
    x0, y0, x1, y1 = area.bounds
    pts, cells = [], set()
    tries = 0
    while len(pts) < n and tries < n * 30:
        k = 4096
        xs, ys = rng.uniform(x0, x1, k), rng.uniform(y0, y1, k)
        tries += k
        for x, y in zip(xs, ys):
            c = (int(x // 5.5), int(y // 5.5))
            if c in cells or not prep.contains(Point(x, y)):
                continue
            cells.add(c)
            pts.append((float(x), float(y)))
            if len(pts) >= n:
                break
    log(f"  trees from the satellite photo: {len(pts)} (crowns cover {area.area / max(frame.area, 1):.0%})")
    return pts


def context_image(raw: Path, bbox: tuple, epsg: int, origin_lonlat, radius_m: float = 3000.0,
                  z: int = 15, max_px: int = 4096, log=print) -> dict | None:
    """A wide, coarse satellite photo around the area, for the ground past the edge of the build.

    Renders and fly-throughs look out over kilometres; without this the district stands on a
    plain dark floor. The photo is cut to a square in the build's own metres (centred on the
    area, radius_m past its widest side) and saved as raw/context_sat.jpg with that square in
    raw/context_sat.json. Like World Explorer's horizon, it is only seen from far off, so a
    15th-zoom photo (about 5 m a pixel) is enough."""
    import json
    out, meta = raw / "context_sat.jpg", raw / "context_sat.json"
    if out.exists() and meta.exists():
        return {"image": str(out), **json.loads(meta.read_text())}
    import requests
    from PIL import Image
    from pyproj import Transformer
    w, s, e, n = bbox
    lon0, lat0 = origin_lonlat
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    x0, y0 = fwd.transform(lon0, lat0)
    xs, ys = fwd.transform([w, e, e, w], [s, s, n, n])
    half = max(max(abs(v - x0) for v in xs), max(abs(v - y0) for v in ys)) + radius_m
    lons, lats = inv.transform([x0 - half, x0 + half, x0 + half, x0 - half], [y0 - half, y0 - half, y0 + half, y0 + half])
    fx0, fy0 = _tile_xy(min(lons), max(lats), z)
    fx1, fy1 = _tile_xy(max(lons), min(lats), z)
    tx0, ty0, tx1, ty1 = int(fx0), int(fy0), int(fx1), int(fy1)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 196:
        log("  horizon photo: too many tiles, skipped")
        return None
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    try:
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                r = sess.get(TILE.format(z=z, y=ty, x=tx), timeout=30)
                r.raise_for_status()
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = np.asarray(im)
                time.sleep(0.03)
    except Exception as ex:
        log(f"  horizon photo not available ({type(ex).__name__})")
        return None
    # resample the Mercator mosaic onto a square grid in the build's metres
    N = min(max_px, mosaic.shape[1], mosaic.shape[0])
    g = (np.arange(N) + 0.5) / N
    gx = x0 - half + g * 2 * half
    gy = y0 + half - g * 2 * half          # image rows run north to south
    GX, GY = np.meshgrid(gx, gy)
    lon, lat = inv.transform(GX.ravel(), GY.ravel())
    s_ = np.sin(np.radians(np.asarray(lat)))
    nt = 2 ** z
    px = ((np.asarray(lon) + 180) / 360 * nt - tx0) * 256
    py = ((0.5 - np.log((1 + s_) / (1 - s_)) / (4 * math.pi)) * nt - ty0) * 256
    px = np.clip(px.astype(int), 0, mosaic.shape[1] - 1)
    py = np.clip(py.astype(int), 0, mosaic.shape[0] - 1)
    img = mosaic[py, px].reshape(N, N, 3)
    Image.fromarray(img).save(out, quality=85)
    rect = [-half, -half, half, half]
    meta.write_text(json.dumps({"rect": rect}))
    log(f"  horizon photo saved: {N}x{N} px over {2 * half / 1000:.1f} km")
    return {"image": str(out), "rect": rect}


def roof_colours(raw: Path, proj, polys, log=print) -> list:
    """The colour each roof shows in the satellite photo, as hex (None where it cannot tell).

    The footprint is pulled in by a metre so walls, eaves shadows and the street do not bleed in,
    and the median of the pixels left is taken, so a water tank or a solar panel does not decide
    it. Microsoft Flight Simulator's world builds its roofs the same way: the shape from the map,
    the colour from the photo."""
    if not (raw / "imagery.tif").exists() or not polys:
        return [None] * len(polys)
    import rasterio
    import shapely
    with rasterio.open(raw / "imagery.tif") as ds:
        a, tr = ds.read()[:3].astype(np.float32), ds.transform
    h, w = a.shape[1:]
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    mx = tr.c + cols * tr.a + rows * tr.b
    my = tr.f + cols * tr.d + rows * tr.e
    loc = _to_local(proj)(np.column_stack([mx.ravel(), my.ravel()]))
    lx, ly = loc[:, 0].reshape(h, w), loc[:, 1].reshape(h, w)
    out, n_ok = [], 0
    for poly in polys:
        q = poly.buffer(-1.0)
        if q.is_empty or q.area < 6:
            q = poly.buffer(-0.4)
        if q.is_empty:
            out.append(None)
            continue
        x0, y0, x1, y1 = q.bounds
        sel = (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1)
        if sel.sum() < 4:
            out.append(None)
            continue
        inside = shapely.contains_xy(q, lx[sel], ly[sel])
        px = a[:, sel][:, inside]
        if px.shape[1] < 4:
            out.append(None)
            continue
        m = np.median(px, axis=1)
        out.append("#" + "".join(f"{int(round(v)):02x}" for v in np.clip(m, 0, 255)))
        n_ok += 1
    log(f"  roof colours from the satellite photo: {n_ok} of {len(polys)} buildings")
    return out
