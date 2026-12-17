"""Real trees where real trees stand.

Meta and WRI's global canopy height map (1 m pixels, from satellite images, free on AWS) shows the
height of the tree cover everywhere on land. Each crown shows up as a local peak in that map, so a
tree prop goes on each peak, sized to the crown's height. This replaces guessing where trees go,
anywhere in the world.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

BASE = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/"
UA = "TerrakilnBot/0.7 (open-source map-to-3D builder)"


def _quadkey(lon: float, lat: float, z: int = 9) -> str:
    s = math.sin(math.radians(lat))
    x, y = (lon + 180) / 360, 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    n = 2 ** z
    tx, ty = int(x * n), int(y * n)
    k = ""
    for i in range(z, 0, -1):
        m = 1 << (i - 1)
        k += str((1 if tx & m else 0) + (2 if ty & m else 0))
    return k


def fetch_canopy(raw: Path, bbox: tuple, log=print) -> Path | None:
    """Save the canopy height map for bbox (w, s, e, n) as raw/canopy.tif (EPSG:3857, metres)."""
    out = raw / "canopy.tif"
    if out.exists():
        return out
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.merge import merge
    from pyproj import Transformer
    os.environ.setdefault("GDAL_HTTP_USERAGENT", UA)
    w, s, e, n = bbox
    keys = sorted({_quadkey(x, y) for x in (w, e) for y in (s, n)})
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    x0, y0 = t.transform(w, s)
    x1, y1 = t.transform(e, n)
    srcs = []
    try:
        for k in keys:
            srcs.append(rasterio.open(f"/vsicurl/{BASE}{k}.tif"))
        arr, tr = merge(srcs, bounds=(x0, y0, x1, y1))
        prof = srcs[0].profile
        prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr, count=1, driver="GTiff",
                    compress="deflate", tiled=False, blockxsize=None, blockysize=None)
        with rasterio.open(out, "w", **{k: v for k, v in prof.items() if v is not None}) as dst:
            dst.write(arr[:1])
    except Exception as ex:  # no network or no tile: the build carries on with guessed trees
        log(f"  canopy map not available ({type(ex).__name__}); trees stay estimated")
        return None
    finally:
        for s_ in srcs:
            s_.close()
    log(f"  canopy map saved: {out.name} {arr.shape[2]}x{arr.shape[1]} px")
    return out


def canopy_trees(raw: Path, proj, frame, blocked, zf, tree_files, palm_files, min_h=4.0, log=print) -> list:
    """Tree props on each crown peak of the canopy map, clear of buildings, roads and water."""
    p = raw / "canopy.tif"
    if not p.exists():
        return []
    import rasterio
    import shapely
    from shapely.geometry import Point
    from pyproj import Transformer
    from scipy import ndimage
    with rasterio.open(p) as ds:
        h, tr = ds.read(1).astype(np.float32), ds.transform
    # a crown is the highest pixel within ~3.5 m
    hs = ndimage.gaussian_filter(h, 1.2)          # one peak per crown, not per flat-topped pixel
    peaks = (h >= min_h) & (hs == ndimage.maximum_filter(hs, size=9))
    lab, nlab = ndimage.label(peaks)
    if not nlab:
        return []
    cm = np.asarray(ndimage.center_of_mass(peaks, lab, range(1, nlab + 1)))
    rows, cols = np.round(cm[:, 0]).astype(int), np.round(cm[:, 1]).astype(int)
    # no two trunks closer than 6 m
    sel, taken = [], set()
    for i in np.argsort(-h[rows, cols]):
        key = (rows[i] // 5, cols[i] // 5)
        if any((key[0] + a, key[1] + b) in taken for a in (-1, 0, 1) for b in (-1, 0, 1)):
            continue
        taken.add(key)
        sel.append(i)
    rows, cols = rows[sel], cols[sel]
    xs, ys = rasterio.transform.xy(tr, rows, cols)
    t = Transformer.from_crs(3857, proj.epsg, always_xy=True)
    X, Y = t.transform(np.asarray(xs), np.asarray(ys))
    X, Y = np.asarray(X) - proj.x0, np.asarray(Y) - proj.y0
    H = h[rows, cols]
    prep_b = shapely.prepared.prep(blocked) if blocked is not None and not blocked.is_empty else None
    prep_f = shapely.prepared.prep(frame)
    rng = np.random.default_rng(7)
    out = []
    keep = [k for k in range(len(X)) if prep_f.contains(Point(X[k], Y[k]))
            and not (prep_b and prep_b.contains(Point(X[k], Y[k])))]
    if not keep:
        return []
    Z = zf(X[keep], Y[keep])
    for j, k in enumerate(keep):
        palm = palm_files and rng.random() < 0.25
        files = palm_files if palm else tree_files
        out.append({"kind": "palm" if palm else "tree", "file": str(files[int(rng.integers(len(files)))]),
                    "x": round(float(X[k]), 2), "y": round(float(Y[k]), 2), "z": round(float(Z[j]), 3),
                    "heading": round(float(rng.uniform(0, 6.283)), 3),
                    "scale": round(float(np.clip(H[k] / 9.0, 0.6, 1.7)), 2), "source": "canopy_map"})
    log(f"  trees from the canopy map: {len(out)}")
    return out


def heights_at(raw: Path, proj, pts: np.ndarray) -> list:
    """Canopy height (m) at local points, or None where there is no map."""
    p = raw / "canopy.tif"
    if not p.exists() or not len(pts):
        return [None] * len(pts)
    import rasterio
    from pyproj import Transformer
    t = Transformer.from_crs(proj.epsg, 3857, always_xy=True)
    X, Y = t.transform(pts[:, 0] + proj.x0, pts[:, 1] + proj.y0)
    with rasterio.open(p) as ds:
        return [float(v[0]) for v in ds.sample(zip(X, Y))]
