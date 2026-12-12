"""Building heights from open rasters that download with no account.

1. Google Open Buildings 2.5D Temporal (public bucket, 0.5 m Cloud Optimized
   GeoTIFFs with a building_height band). Covers Africa, South and South-East
   Asia and Latin America. Tiles live in folders named after the S2 level 7
   cell that holds them, one folder per year.
2. JRC GHS-BUILT-H 2018 (public bucket, 3 arc second, about 90 m). Global
   average building height per cell, used to fill buildings that source 1
   leaves out.

Both are read as small windows over HTTP, so a district costs a few MB.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OBT_BUCKET = "open-buildings-temporal-data"
OBT_LIST = "https://storage.googleapis.com/storage/v1/b/{b}/o"
OBT_HTTP = "https://storage.googleapis.com/{b}/{name}"
GHSL_URL = ("https://jrc-ghsl.s3.amazonaws.com/ghs-built-h-anbh/r2023a/4326/3asec/2018/"
            "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_4326_3ss_V1_0.tif")


def _env():
    import rasterio
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    opts = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1")
    if ca:
        opts["CURL_CA_BUNDLE"] = ca
    return rasterio.Env(**opts)


def _cache_dir() -> Path:
    from .fetch import workspace_dir
    d = workspace_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _s2_tokens(bbox: tuple) -> list[str]:
    import s2sphere as s2
    w, s, e, n = bbox
    rect = s2.LatLngRect(s2.LatLng.from_degrees(s, w), s2.LatLng.from_degrees(n, e))
    cov = s2.RegionCoverer()
    cov.min_level = cov.max_level = 7
    return sorted({c.to_token() for c in cov.get_covering(rect)})


def _list(prefix: str, delimiter: str | None = None) -> dict:
    import requests
    params = {"prefix": prefix, "fields": "items(name,size),prefixes,nextPageToken"}
    if delimiter:
        params["delimiter"] = delimiter
    out = {"items": [], "prefixes": []}
    while True:
        r = requests.get(OBT_LIST.format(b=OBT_BUCKET), params=params, timeout=30)
        r.raise_for_status()
        j = r.json()
        out["items"] += j.get("items", [])
        out["prefixes"] += j.get("prefixes", [])
        if not j.get("nextPageToken"):
            return out
        params["pageToken"] = j["nextPageToken"]


def _obt_index(token: str, log=print) -> dict | None:
    """Latest year folder for an S2 cell and the bounds of each tile in it."""
    cache = _cache_dir() / f"obt_{token}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    years = sorted(p for p in _list(f"v1/geotiffs/{token}_", "/")["prefixes"])
    if not years:
        cache.write_text("null")
        return None
    folder = years[-1]
    names = [it["name"] for it in _list(folder)["items"] if it["name"].endswith(".tif")]
    log(f"    indexing {len(names)} height tiles in {folder.split('/')[-2]}")

    import rasterio

    def bounds(name):
        with _env(), rasterio.open("/vsicurl/" + OBT_HTTP.format(b=OBT_BUCKET, name=name)) as ds:
            b = ds.bounds
            return {"name": name, "crs": ds.crs.to_epsg(),
                    "bounds": [b.left, b.bottom, b.right, b.top]}

    with ThreadPoolExecutor(16) as ex:
        tiles = list(ex.map(bounds, names))
    idx = {"folder": folder, "tiles": tiles}
    cache.write_text(json.dumps(idx))
    return idx


def fetch_obt(bbox: tuple, out_path: Path, log=print) -> dict | None:
    """Save building_height and building_presence over bbox as a 2 band GeoTIFF."""
    import rasterio
    from rasterio.merge import merge
    from pyproj import Transformer

    tiles = []
    for tok in _s2_tokens(bbox):
        idx = _obt_index(tok, log)
        if idx:
            tiles += idx["tiles"]
    if not tiles:
        return None
    epsg = tiles[0]["crs"]
    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    w, s, e, n = bbox
    xs, ys = tf.transform([w, e, w, e], [s, s, n, n])
    box_ = (min(xs) - 20, min(ys) - 20, max(xs) + 20, max(ys) + 20)
    hit = [t for t in tiles if t["crs"] == epsg and t["bounds"][0] < box_[2]
           and t["bounds"][2] > box_[0] and t["bounds"][1] < box_[3] and t["bounds"][3] > box_[1]]
    if not hit:
        return None
    with _env():
        srcs = [rasterio.open("/vsicurl/" + OBT_HTTP.format(b=OBT_BUCKET, name=t["name"])) for t in hit]
        try:
            arr, transform = merge(srcs, bounds=box_, indexes=[2, 3], nodata=0)
        finally:
            for ds in srcs:
                ds.close()
    profile = dict(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=2,
                   dtype="float32", crs=f"EPSG:{epsg}", transform=transform,
                   compress="deflate", nodata=0)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr.astype("float32"))
    year = hit[0]["name"].split("/")[2].split("_")[1]
    return {"source": "Google Open Buildings 2.5D Temporal", "year": year,
            "tiles": len(hit), "shape": list(arr.shape[1:]), "epsg": epsg}


def fetch_ghsl(bbox: tuple, out_path: Path) -> dict:
    import rasterio
    from rasterio.windows import from_bounds
    w, s, e, n = bbox
    pad = 0.002
    with _env(), rasterio.open("/vsicurl/" + GHSL_URL) as ds:
        win = from_bounds(w - pad, s - pad, e + pad, n + pad, ds.transform).round_offsets().round_lengths()
        arr = ds.read(1, window=win).astype("float32")
        tr = ds.window_transform(win)
        nod = ds.nodata
    if nod is not None:
        arr[arr == nod] = 0
    profile = dict(driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                   dtype="float32", crs="EPSG:4326", transform=tr, nodata=0)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr, 1)
    return {"source": "JRC GHS-BUILT-H 2018", "shape": list(arr.shape)}


def fetch_heights(bbox: tuple, raw: Path, force: bool = False, log=print) -> dict:
    meta = {}
    p = raw / "heights_obt.tif"
    if force or not p.exists():
        try:
            m = fetch_obt(bbox, p, log)
            if m:
                meta["obt"] = m
                log(f"  heights: {m['source']} {m['year']}, {m['tiles']} tile(s)")
            else:
                log("  heights: no Open Buildings 2.5D tiles here")
        except Exception as exc:  # network or coverage problems are not fatal
            log(f"  heights (Open Buildings) skipped: {exc}")
    p = raw / "heights_ghsl.tif"
    if force or not p.exists():
        try:
            meta["ghsl"] = fetch_ghsl(bbox, p)
            log("  heights: GHS-BUILT-H fallback saved")
        except Exception as exc:
            log(f"  heights (GHS-BUILT-H) skipped: {exc}")
    return meta


class HeightSampler:
    """Per footprint height in metres from the saved rasters."""

    def __init__(self, raw: Path, proj):
        import rasterio
        from pyproj import Transformer
        self.proj = proj
        self.obt = self.ghsl = None
        p = raw / "heights_obt.tif"
        if p.exists():
            with rasterio.open(p) as ds:
                self.obt = (ds.read(1), ds.read(2), ds.transform)
                self.obt_tf = Transformer.from_crs(proj.epsg, ds.crs.to_epsg(), always_xy=True)
        p = raw / "heights_ghsl.tif"
        if p.exists():
            with rasterio.open(p) as ds:
                self.ghsl = (ds.read(1), ds.transform)
                self.ghsl_tf = Transformer.from_crs(proj.epsg, 4326, always_xy=True)

    def _pixels(self, poly, tf, transform, shape, all_touched=False):
        from rasterio.features import geometry_mask
        from shapely.ops import transform as stransform
        x0, y0 = self.proj.x0, self.proj.y0
        g = stransform(lambda x, y, z=None: tf.transform(np.asarray(x) + x0, np.asarray(y) + y0), poly)
        from rasterio.windows import from_bounds
        win = from_bounds(*g.bounds, transform)
        win = win.round_offsets().round_lengths()
        r0, c0 = max(0, int(win.row_off) - 1), max(0, int(win.col_off) - 1)
        r1 = min(shape[0], int(win.row_off + win.height) + 1)
        c1 = min(shape[1], int(win.col_off + win.width) + 1)
        if r1 <= r0 or c1 <= c0:
            return None
        from rasterio.transform import Affine
        sub = transform * Affine.translation(c0, r0)
        m = ~geometry_mask([g.__geo_interface__], (r1 - r0, c1 - c0), sub, all_touched=all_touched)
        return (slice(r0, r1), slice(c0, c1)), m

    def height(self, poly) -> tuple[float | None, str | None]:
        if self.obt is not None:
            h, pres, tr = self.obt
            got = self._pixels(poly.buffer(-0.5) if poly.area > 30 else poly, self.obt_tf, tr, h.shape)
            if got:
                sl, m = got
                hv, pv = h[sl][m], pres[sl][m]
                ok = (pv > 0.5) & (hv > 1.0)
                if ok.sum() >= max(8, 0.2 * m.sum()):
                    return float(np.percentile(hv[ok], 75)), "google_2.5d"
        if self.ghsl is not None:
            h, tr = self.ghsl
            got = self._pixels(poly, self.ghsl_tf, tr, h.shape, all_touched=True)
            if got:
                sl, m = got
                hv = h[sl][m]
                hv = hv[hv > 1.0]
                if hv.size:
                    return float(np.mean(hv)), "ghsl"
        return None, None
