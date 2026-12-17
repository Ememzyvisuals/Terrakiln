"""Photo facades: real photos of building fronts laid on the walls of ordinary blocks.

A coded wall never looks like a real Lagos block: the plaster is too clean, the bays too even,
the colours too flat. A photo of a real block has all of that for free. So a facade here is one
front-on photo of a building, cut to its wall, with the floor lines marked. Terrakiln stacks its
floor bands to fit any block of 2 to 5 floors, repeats it along long walls, uses one bay of it on
the side walls and makes a few colour variants so a street of them does not look cloned.

Facades live in folders with a facade.json beside the image:
  ~/.terrakiln/facades/<name>/facade.jpg      (or any folder in TERRAKILN_FACADES)
  facade.json: {"width_m": 10.5, "bands": [0, 0.33, 0.67, 1.0],
                "side": {"u": [0.0, 0.39], "width_m": 4.1}}
bands are the floor lines from the ground up as fractions of the image height: the first band
is the ground floor, the last the top floor. add_facade() makes such a folder from a photo.

Every facade also has a "kind", the sort of building it suits: flats, house, bungalow, shops
(shop buildings: the photo gives the upper floors and Terrakiln builds the shop fronts), office,
tower or campus. A building takes a facade of its own kind, so a market street gets shop
buildings, a campus gets campus blocks and a high-rise gets a high-rise. compose_facade() makes
one from any photo: it straightens a wall seen at an angle and stacks clean floors picked from it,
so a floor hidden by a fence, a sign or a pole can be swapped for a clean one.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

TINTS = {  # gentle shifts, so the photo's own weathering stays
    "a": (1.0, 1.0, 1.0),
    "b": (1.03, 0.96, 0.89),   # warmer, peach
    "c": (0.95, 0.99, 0.97),   # pale green-grey
    "d": (1.0, 1.0, 1.04),     # cooler cream
}


def facade_dirs() -> list[Path]:
    dirs = [Path(p) for p in os.environ.get("TERRAKILN_FACADES", "").split(os.pathsep) if p]
    dirs.append(Path.home() / ".terrakiln" / "facades")
    dirs.append(Path(__file__).parent / "facades_lib")
    return [d for d in dirs if d.exists()]


def library() -> list[dict]:
    out = []
    for d in facade_dirs():
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            meta = sub / "facade.json"
            img = next((p for p in (sub / "facade.jpg", sub / "facade.png") if p.exists()), None)
            if meta.exists() and img:
                m = json.loads(meta.read_text())
                m["name"] = sub.name
                m["image"] = str(img)
                out.append(m)
    return out


def add_facade(photo: str | Path, box: tuple[int, int, int, int], floor_lines: list[int], width_m: float,
               name: str, side_px: tuple[int, int] | None = None, folder: Path | None = None) -> Path:
    """Cut a facade from a front-on photo. box is the wall (x0, y0 top, x1, y1 ground) in pixels,
    floor_lines the y of each floor slab between ground and top, side_px the x range of one bay
    for the side walls. Background showing through openings (white or sky) is darkened."""
    folder = folder or Path.home() / ".terrakiln" / "facades"
    out = folder / name
    out.mkdir(parents=True, exist_ok=True)
    im = Image.open(photo).convert("RGB")
    x0, y0, x1, y1 = box
    c = np.asarray(im.crop(box)).astype(np.float32)
    bright = c.min(axis=2) > 236
    c[bright] = (88, 78, 68)  # seen through a car port or a gap: shadow, not white
    Image.fromarray(c.astype(np.uint8)).save(out / "facade.jpg", quality=92)
    H = y1 - y0
    lines = sorted((y1 - y) / H for y in floor_lines)
    meta = {"width_m": float(width_m), "bands": [0.0, *[round(v, 4) for v in lines], 1.0]}
    if side_px:
        meta["side"] = {"u": [round((side_px[0] - x0) / (x1 - x0), 4), round((side_px[1] - x0) / (x1 - x0), 4)],
                        "width_m": round(float(width_m) * (side_px[1] - side_px[0]) / (x1 - x0), 3)}
    (out / "facade.json").write_text(json.dumps(meta, indent=1))
    return out


# wall paints seen on Lagos blocks, for facades marked "recolour": the photo's own wall colour is
# swapped for each in turn, keeping its shading, stains and edges
PAINTS = {"cream": (232, 220, 192), "peach": (226, 182, 142), "sky": (172, 197, 214), "sage": (196, 207, 168),
          "ochre": (226, 194, 104), "white": (236, 233, 226)}


def recolour(src: np.ndarray, target) -> np.ndarray:
    """Repaint the main wall colour of a facade photo (float RGB 0..255) as target."""
    px = src.reshape(-1, 3)
    med = np.median(px, axis=0)
    d = np.linalg.norm(src - med, axis=2)
    m = np.clip(1.6 - d / 48.0, 0.0, 1.0)[..., None]  # soft mask over the wall paint
    lum = src.mean(axis=2, keepdims=True) / max(float(med.mean()), 1.0)
    return np.clip(src * (1 - m) + lum * np.array(target, np.float32) * m, 0, 255)


KINDS = ("flats", "house", "bungalow", "shops", "office", "tower", "campus", "warehouse")


def rectify(photo: str | Path, quad, size: tuple[int, int]) -> Image.Image:
    """Straighten the wall inside quad (top-left, top-right, bottom-right, bottom-left, in photo
    pixels) into a front-on image of size (w, h)."""
    im = Image.open(photo).convert("RGB")
    tl, tr, br, bl = quad
    flat = [*tl, *bl, *br, *tr]  # PIL wants the source corners counter-clockwise from top-left
    return im.transform(size, Image.Transform.QUAD, flat, Image.Resampling.BICUBIC)


def compose_facade(photo: str | Path, quad, size: tuple[int, int], strips: list[tuple[int, int]],
                   width_m: float, name: str, kind: str | list = "flats", ground: str = "photo",
                   cols: tuple[int, int] | None = None,
                   side_u: tuple[float, float] | None = None, source: str = "",
                   folder: Path | None = None) -> Path:
    """Make a facade from a photo: straighten the wall (quad, see rectify), then stack the floor
    strips (y ranges in the straightened image, lowest floor first, top floor last). With
    ground="coded" the strips are the upper floors only and Terrakiln builds the ground floor.
    cols keeps an x range of the straightened wall (to leave out a pole or a neighbour). kind may
    be a list when the facade suits more than one sort of building."""
    kinds = [kind] if isinstance(kind, str) else list(kind)
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise ValueError(f"kind must be among {KINDS}, not {bad}")
    folder = folder or Path.home() / ".terrakiln" / "facades"
    out = folder / name
    out.mkdir(parents=True, exist_ok=True)
    wall = rectify(photo, quad, size)
    if cols:
        wall = wall.crop((cols[0], 0, cols[1], wall.height))
    w = wall.width
    parts = [wall.crop((0, y0, w, y1)) for y0, y1 in strips]
    H = sum(p.height for p in parts)
    img = Image.new("RGB", (w, H))
    y = H
    bands = [0.0]
    for p in parts:  # lowest floor at the bottom
        y -= p.height
        img.paste(p, (0, y))
        bands.append(round((H - y) / H, 4))
    c = np.asarray(img).astype(np.float32)
    c[c.min(axis=2) > 236] = (88, 78, 68)  # sky or white seen through a gap: shadow, not white
    Image.fromarray(c.astype(np.uint8)).save(out / "facade.jpg", quality=92)
    meta = {"width_m": float(width_m), "bands": bands, "kind": kinds, "ground": ground}
    if side_u:
        meta["side"] = {"u": [float(side_u[0]), float(side_u[1])],
                        "width_m": round(float(width_m) * (side_u[1] - side_u[0]), 3)}
    if source:
        meta["source"] = source
    (out / "facade.json").write_text(json.dumps(meta, indent=1))
    return out


def kinds_of(f: dict) -> list[str]:
    k = f.get("kind", "flats")
    return [k] if isinstance(k, str) else list(k)


def prepare(out: Path, log=print, regions: list | None = None) -> list[dict]:
    """Write the colour variants of every facade into the build's photo folder and return them
    as material names with their measurements. Each photo belongs to a region (facade.json
    "region", "lagos" when unset), and a build only uses the regions its style pack names, so a
    Lagos wall never turns up in Dubai."""
    out.mkdir(parents=True, exist_ok=True)
    variants = []
    for f in library():
        if regions is not None and f.get("region", "lagos") not in regions:
            continue
        src = np.asarray(Image.open(f["image"]).convert("RGB")).astype(np.float32)
        looks = [(k, np.clip(src * np.array(mul, np.float32), 0, 255)) for k, mul in TINTS.items()]
        if f.get("recolour"):
            looks = looks[:1] + [(k, recolour(src, c)) for k, c in PAINTS.items()]
        for k, img in looks:
            mat = f"facade_{f['name']}_{k}"
            Image.fromarray(img.astype(np.uint8)).save(out / f"{mat}.jpg", quality=90)
            variants.append({"mat": mat, "name": f["name"], "width_m": f["width_m"], "bands": f["bands"],
                             "side": f.get("side"), "kind": kinds_of(f), "ground": f.get("ground", "photo")})
    if variants:
        log(f"  photo facades: {len({v['name'] for v in variants})} photo(s), {len(variants)} colour variants")
    return variants


def goods_dir() -> Path:
    return Path(os.environ.get("TERRAKILN_GOODS") or Path.home() / ".terrakiln" / "goods")


def prepare_goods(out: Path, log=print, regions: list | None = None) -> list[dict]:
    """Photos of real shop stock (bolts of fabric on shelves, cloth hung on rails), kept in
    ~/.terrakiln/goods/<name>.jpg with goods.json giving each card's kind ("back": the back of an
    open shop, "hang": cloth hung outside) and its width over height. Open shops show them."""
    import json
    d = goods_dir()
    meta_p = d / "goods.json"
    if not meta_p.exists():
        return []
    meta = json.loads(meta_p.read_text())
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for name, m in sorted(meta.items()):
        if regions is not None and m.get("region", "lagos") not in regions:
            continue
        src = d / f"{name}.jpg"
        if not src.exists():
            continue
        mat = f"goods_{name}"
        Image.open(src).convert("RGB").save(out / f"{mat}.jpg", quality=90)
        cards.append({"mat": mat, "kind": m.get("kind", "back"), "aspect": float(m.get("aspect", 1.0))})
    if cards:
        log(f"  shop goods: {len(cards)} photo cards")
    return cards
