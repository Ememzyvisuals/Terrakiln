"""Turn downloaded scanned PBR sets into the style pack's tileable textures.

Run tools/get_sources.sh first, then:
    python tools/prepare_textures.py --src ~/placeforge-sources --pack lagos

Walls, shutters and roofs are multiplied by a per building vertex colour, so
those maps are made near neutral here and only keep their dirt and relief.
Corrugated sheets are turned so the ridges run along the roof slope.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

PH = "polyhaven-textures-{repo}/{name}/1k/{name}_{kind}_1k.jpg"

# out name: (repo, set, rotate 90, saturation kept, target mean luminance)
TEXTURES = {
    "plaster": ("concrete-2", "painted_plaster_wall", False, 0.15, 0.80),
    "zinc_galv": ("metal", "worn_corrugated_iron", True, 0.5, 0.62),
    # same ridges as zinc_galv, rust colour taken from a flat rusty sheet scan
    "zinc_rust": ("metal", "worn_corrugated_iron", True, 0.6, 0.30),
    "shutter": ("metal", "painted_metal_shutter", False, 0.0, 0.66),
    "asphalt": ("asphalt-and-bitumen", "asphalt_02", False, 0.6, 0.26),
    "concrete": ("concrete", "brushed_concrete", False, 0.5, 0.60),
}


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def save(a: np.ndarray, p: Path, size: int):
    im = Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
    if im.size[0] != size:
        im = im.resize((size, size), Image.LANCZOS)
    im.save(p, quality=90)


def rot_normal(n: np.ndarray) -> np.ndarray:
    """Rotate an OpenGL normal map 90 degrees counter clockwise."""
    r = np.rot90(n, 1).copy()
    x, y = r[..., 0].copy(), r[..., 1].copy()
    r[..., 0] = 1.0 - y
    r[..., 1] = x
    return r


def grade(c: np.ndarray, sat: float, target: float) -> np.ndarray:
    lum = (c * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True)
    c = lum + (c - lum) * sat
    lum = (c * [0.2126, 0.7152, 0.0722]).sum(-1)
    return c * (target / max(1e-3, float(lum.mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--pack", default="lagos")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    src = Path(args.src).expanduser()
    out = Path(__file__).resolve().parents[1] / "placeforge" / "stylepacks" / args.pack / "textures"
    out.mkdir(parents=True, exist_ok=True)
    for name, (repo, tex, rot, sat, target) in TEXTURES.items():
        if args.only and name not in args.only:
            continue
        f = lambda kind: src / PH.format(repo=repo, name=tex, kind=kind)  # noqa: E731
        col = load(f("diff"))
        if name == "zinc_rust":
            # rust patches from the rusty sheet scan, its own fine ridges smoothed away
            from PIL import ImageFilter
            rust = Image.open(src / PH.format(repo="metal", name="rusty_corrugated_iron", kind="diff"))
            rust = rust.convert("RGB").resize(col.shape[1::-1]).filter(ImageFilter.BoxBlur(10))
            rust = np.asarray(rust, dtype=np.float32) / 255.0
            rust = 0.6 * rust + 0.4 * np.array([0.36, 0.22, 0.14], np.float32)
            lum = (col * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True)
            col = rust * (0.45 + 1.1 * lum)
        col = grade(col, sat, target)
        nrm = load(f("nor_gl"))
        rough = load(f("rough")) if f("rough").exists() else None
        if rot:
            col = np.rot90(col, 1)
            nrm = rot_normal(nrm)
            rough = np.rot90(rough, 1) if rough is not None else None
        save(col, out / f"{name}_color.jpg", args.size)
        save(nrm, out / f"{name}_normal.jpg", args.size)
        if rough is not None:
            save(rough, out / f"{name}_rough.jpg", args.size)
        print(f"{name}: {tex}{' (turned)' if rot else ''}")


if __name__ == "__main__":
    main()
