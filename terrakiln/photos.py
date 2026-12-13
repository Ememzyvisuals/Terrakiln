"""Straighten a street photo of a facade into a flat texture for one building wall."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _coeffs(dst, src):
    """PIL perspective coefficients mapping output pixel (dst) to input pixel (src)."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.lstsq(np.asarray(A, float), np.asarray(b, float), rcond=None)[0].tolist()


def rectify(photo: Path, corners, out: Path, wall_len: float, wall_h: float, px_per_m: int = 48,
            max_px: int = 1024) -> Path:
    """corners: facade corners in the photo, in pixels, order top-left, top-right, bottom-right, bottom-left.
    Without corners the whole photo is used as the facade."""
    im = Image.open(photo).convert("RGB")
    if not corners:
        corners = [[0, 0], [im.width, 0], [im.width, im.height], [0, im.height]]
    w = int(min(max_px, max(64, wall_len * px_per_m)))
    h = int(min(max_px, max(64, wall_h * px_per_m)))
    dst = [(0, 0), (w, 0), (w, h), (0, h)]
    flat = im.transform((w, h), Image.Transform.PERSPECTIVE, _coeffs(dst, corners), Image.Resampling.BICUBIC)
    out.parent.mkdir(parents=True, exist_ok=True)
    flat.save(out, quality=88)
    return out
