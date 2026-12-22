"""Fetch open map data for an area and cache it on disk.

Sources (all free, no account needed):
  * Overture Maps (buildings, road segments, land use, water, places), read
    straight from the public S3 bucket with pyarrow.
  * Copernicus GLO-30 elevation (public S3 bucket, Cloud Optimized GeoTIFF).
  * Building heights from Google Open Buildings 2.5D Temporal, with JRC
    GHS-BUILT-H as a fallback (see heights.py).
  * OpenStreetMap through Overpass, optional, used only to add details that
    Overture leaves out (building:levels, roof:shape, shop tags).

Everything lands in <workspace>/areas/<slug>/raw so a second build is offline.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

OVERTURE_BUCKET = "overturemaps-us-west-2"
OVERTURE_REGION = "us-west-2"

# theme, type, columns we keep
OVERTURE_LAYERS = {
    "buildings": ("buildings", "building",
                  ["id", "geometry", "height", "num_floors", "roof_shape", "roof_color",
                   "facade_color", "facade_material", "roof_material", "roof_height", "roof_direction",
                   "roof_orientation", "class", "subtype",
                   "names", "min_height", "is_underground"]),
    "building_parts": ("buildings", "building_part",
                       ["id", "geometry", "height", "num_floors", "min_height", "building_id",
                        "roof_shape", "roof_height", "roof_direction", "roof_color"]),
    "segments": ("transportation", "segment",
                 ["id", "geometry", "subtype", "class", "subclass", "names", "road_surface",
                  "road_flags", "level_rules", "width_rules", "rail_flags", "access_restrictions",
                  "speed_limits"]),
    "land_use": ("base", "land_use", ["id", "geometry", "class", "subtype", "names"]),
    "water": ("base", "water", ["id", "geometry", "class", "subtype", "names", "is_salt"]),
    "places": ("places", "place", ["id", "geometry", "names", "categories", "basic_category", "confidence"]),
    # mapped street furniture, barriers and single trees: lamps, benches, bins, bollards, signals,
    # walls, fences, hedges, gates, bus stops, trees and tree rows where people have mapped them
    "infrastructure": ("base", "infrastructure", ["id", "geometry", "class", "subtype", "names", "height",
                                                  "level", "surface"]),
    "land": ("base", "land", ["id", "geometry", "class", "subtype", "names"]),
}

# A few ready areas so people can try the tool without looking up coordinates.
PRESETS = {
    "lagos-balogun": (3.3840, 6.4505, 3.3925, 6.4580),
    "lagos-yaba": (3.3700, 6.5060, 3.3800, 6.5150),
    "lagos-marina": (3.3880, 6.4470, 3.3990, 6.4530),
    # demo landmarks
    "lagos-national-theatre": (3.3640, 6.4710, 3.3750, 6.4800),
    "lagos-national-stadium": (3.3590, 6.4930, 3.3700, 6.5030),
    "unilag": (3.3920, 6.5130, 3.4030, 6.5230),
    "lagos-alausa": (3.3520, 6.6110, 3.3630, 6.6210),
}


@dataclass
class Area:
    slug: str
    bbox: tuple  # (west, south, east, north) in degrees
    release: str
    fetched_at: float

    def save(self, folder: Path):
        (folder / "area.json").write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(folder: Path) -> "Area":
        d = json.loads((folder / "area.json").read_text())
        d["bbox"] = tuple(d["bbox"])
        return Area(**d)


def workspace_dir() -> Path:
    return Path(os.environ.get("TERRAKILN_HOME", Path.home() / ".terrakiln"))


def area_dir(slug: str) -> Path:
    return workspace_dir() / "areas" / slug


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "area"


def parse_bbox(text: str) -> tuple:
    parts = [float(p) for p in text.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be west,south,east,north")
    w, s, e, n = parts
    if not (w < e and s < n):
        raise ValueError("bbox must be west,south,east,north with west<east and south<north")
    area_km2 = (e - w) * 111.32 * math.cos(math.radians((s + n) / 2)) * (n - s) * 110.57
    if area_km2 > 9:
        raise ValueError(f"bbox is {area_km2:.1f} km2; keep one area under 9 km2 and split bigger places")
    return (w, s, e, n)


def geocode(place: str) -> tuple:
    """Turn a place name into a bbox with Nominatim (OpenStreetMap)."""
    import requests
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": place, "format": "json", "limit": 1},
                     headers={"User-Agent": "TerrakilnBot/0.7 (open-source map-to-3D builder)"}, timeout=30)
    r.raise_for_status()
    hits = r.json()
    if not hits:
        raise ValueError(f"no match for '{place}'")
    s, n, w, e = (float(x) for x in hits[0]["boundingbox"])
    # Nominatim boxes for whole towns are huge; clamp to 800 m around the centre.
    lat, lon = float(hits[0]["lat"]), float(hits[0]["lon"])
    dlat = 0.4 / 110.57
    dlon = 0.4 / (111.32 * math.cos(math.radians(lat)))
    return (max(w, lon - dlon), max(s, lat - dlat), min(e, lon + dlon), min(n, lat + dlat))


# ---------------------------------------------------------------- Overture
def _s3():
    import pyarrow.fs as fs
    return fs.S3FileSystem(anonymous=True, region=OVERTURE_REGION)


def latest_overture_release() -> str:
    import pyarrow.fs as fs
    s3 = _s3()
    infos = s3.get_file_info(fs.FileSelector(f"{OVERTURE_BUCKET}/release/", recursive=False))
    rel = sorted(i.base_name for i in infos if i.type == fs.FileType.Directory)
    if not rel:
        raise RuntimeError("could not list Overture releases")
    return rel[-1]


def fetch_overture_layer(layer: str, bbox: tuple, release: str) -> list[dict]:
    """Return features as dicts with a shapely geometry under 'geometry'."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import shapely

    theme, typ, cols = OVERTURE_LAYERS[layer]
    path = f"{OVERTURE_BUCKET}/release/{release}/theme={theme}/type={typ}/"
    dset = ds.dataset(path, filesystem=_s3(), format="parquet")
    w, s, e, n = bbox
    flt = ((pc.field("bbox", "xmin") < e) & (pc.field("bbox", "xmax") > w) &
           (pc.field("bbox", "ymin") < n) & (pc.field("bbox", "ymax") > s))
    names = set(dset.schema.names)
    tbl = dset.to_table(filter=flt, columns=[c for c in cols if c in names])
    rows = tbl.to_pylist()
    for r in rows:
        r["geometry"] = shapely.from_wkb(r["geometry"])
    return rows


# ---------------------------------------------------------------- elevation
def _cop_tile_name(lat: int, lon: int) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return (f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM")


def fetch_elevation(bbox: tuple, out_path: Path) -> dict:
    """Read Copernicus GLO-30 for the bbox (plus a margin) into a small .npy grid."""
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds
    w, s, e, n = bbox
    m = 0.003
    w, s, e, n = w - m, s - m, e + m, n + m
    names = [_cop_tile_name(la, lo) for la in range(math.floor(s), math.floor(n) + 1)
             for lo in range(math.floor(w), math.floor(e) + 1)]
    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca:
        env["CURL_CA_BUNDLE"] = ca
    url = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
    with rasterio.Env(**env):
        if len(names) == 1:
            with rasterio.open(url.format(names[0])) as src:
                win = from_bounds(w, s, e, n, transform=src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win).astype("float32")
                tr = src.window_transform(win)
        else:   # the area sits across a 1 degree tile edge: mosaic the tiles it touches
            from rasterio.merge import merge
            srcs = []
            for nm in names:
                try:
                    srcs.append(rasterio.open(url.format(nm)))
                except Exception:   # noqa: BLE001  (open sea has no tile)
                    pass
            if not srcs:
                raise RuntimeError("no elevation tiles for this area")
            mos, tr = merge(srcs, bounds=(w, s, e, n), nodata=-9999)
            for x in srcs:
                x.close()
            arr = mos[0].astype("float32")
    name = "+".join(names)
    np.save(out_path, arr)
    meta = {"west": tr.c, "north": tr.f, "dx": tr.a, "dy": tr.e,
            "rows": arr.shape[0], "cols": arr.shape[1], "source": name}
    return meta


# ---------------------------------------------------------------- OSM extras
def fetch_osm_extras(bbox: tuple) -> list[dict]:
    """Optional: building tags Overture drops. Fails quietly when Overpass is unreachable."""
    import requests
    w, s, e, n = bbox
    q = f"""[out:json][timeout:60];
    (way["building"]({s},{w},{n},{e}););
    out tags center;"""
    try:
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q},
                          headers={"User-Agent": "TerrakilnBot/0.7 (open-source map-to-3D builder)"}, timeout=90)
        r.raise_for_status()
        return [{"osm_id": el["id"], "lat": el["center"]["lat"], "lon": el["center"]["lon"],
                 "tags": el.get("tags", {})}
                for el in r.json().get("elements", []) if "center" in el]
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]


# ---------------------------------------------------------------- main entry
def _dump(rows: list[dict], path: Path):
    import shapely
    out = []
    for r in rows:
        r = dict(r)
        r["geometry"] = shapely.to_wkt(r["geometry"], rounding_precision=7)
        out.append(r)
    path.write_text(json.dumps(out, default=str))


def load_layer(folder: Path, layer: str) -> list[dict]:
    import shapely
    p = folder / "raw" / f"{layer}.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    for r in rows:
        r["geometry"] = shapely.from_wkt(r["geometry"])
    return rows


def fetch_area(place: str | None = None, bbox: tuple | str | None = None,
               slug: str | None = None, use_osm: bool = True, force: bool = False,
               log=print) -> dict:
    """Fetch and cache everything for one area. Returns a short summary dict."""
    if isinstance(bbox, str):
        bbox = parse_bbox(bbox)
    if bbox is None and place:
        if place in PRESETS:
            bbox = PRESETS[place]
            slug = slug or place
        else:
            bbox = geocode(place)
    if bbox is None:
        raise ValueError("give a place name, a preset or a bbox")
    slug = slugify(slug or place or "area-%.4f-%.4f" % (bbox[0], bbox[1]))
    folder = area_dir(slug)
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    release = latest_overture_release()
    log(f"Overture release {release}")
    todo = [l for l in OVERTURE_LAYERS if force or not (raw / f"{l}.json").exists()]

    def job(layer):
        rows = fetch_overture_layer(layer, bbox, release)
        _dump(rows, raw / f"{layer}.json")
        return layer, len(rows)

    counts = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for layer, n in ex.map(job, todo):
            counts[layer] = n
            log(f"  {layer}: {n}")
    if force or not (raw / "elevation.npy").exists():
        try:
            meta = fetch_elevation(bbox, raw / "elevation.npy")
            (raw / "elevation.json").write_text(json.dumps(meta))
            log(f"  elevation: {meta['rows']}x{meta['cols']} from {meta['source']}")
        except Exception as exc:  # noqa: BLE001
            log(f"  elevation skipped: {exc}")
    from .heights import fetch_heights
    hmeta = fetch_heights(bbox, raw, force=force, log=log)
    if hmeta:
        (raw / "heights.json").write_text(json.dumps(hmeta))
    if use_osm and (force or not (raw / "osm_extras.json").exists()):
        extras = fetch_osm_extras(bbox)
        (raw / "osm_extras.json").write_text(json.dumps(extras))
        if extras and "error" in extras[0]:
            log("  OpenStreetMap extras skipped (Overpass not reachable)")
        else:
            log(f"  OpenStreetMap extras: {len(extras)} tagged buildings")
    Area(slug=slug, bbox=tuple(bbox), release=release, fetched_at=time.time()).save(folder)
    for layer in OVERTURE_LAYERS:
        if layer not in counts:
            counts[layer] = len(json.loads((raw / f"{layer}.json").read_text()))
    return {"slug": slug, "bbox": list(bbox), "folder": str(folder), "release": release,
            "counts": counts, "seconds": round(time.time() - t0, 1)}
