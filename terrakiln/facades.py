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


def prepare(out: Path, log=print) -> list[dict]:
    """Write the colour variants of every facade into the build's photo folder and return them
    as material names with their measurements."""
    out.mkdir(parents=True, exist_ok=True)
    variants = []
    for f in library():
        src = np.asarray(Image.open(f["image"]).convert("RGB")).astype(np.float32)
        for k, mul in TINTS.items():
            mat = f"facade_{f['name']}_{k}"
            img = np.clip(src * np.array(mul, np.float32), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(out / f"{mat}.jpg", quality=90)
            variants.append({"mat": mat, "width_m": f["width_m"], "bands": f["bands"], "side": f.get("side")})
    if variants:
        log(f"  photo facades: {len(variants) // len(TINTS)} photo(s), {len(variants)} colour variants")
    return variants
