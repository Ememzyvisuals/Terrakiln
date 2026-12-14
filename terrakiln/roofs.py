"""Pitched roofs for footprints that are not plain rectangles (L, T, U and stepped houses).

Most tools give up on these: OSM2World and streets-gl run a straight skeleton (a big dependency
that fails on messy footprints), OpenGeoWorld keeps them flat unless they are almost a box. Lagos
houses are very often L or T shaped under a hipped zinc roof, so here the footprint is turned into
its oriented frame, cut on a grid at its own corners, and covered with a few overlapping maximal
rectangles. Each rectangle gets an ordinary hipped roof; where they overlap the higher one wins,
which gives the hips over outer corners and the valleys over inner corners that real cross-hipped
roofs have. The lower-envelope roof idea (a roof is the lowest of a few planes) comes from
OpenGeoWorld's roofs.js (MIT).
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, box
from shapely import affinity


def frame(poly: Polygon):
    """Angle (radians) of the footprint's long axis, from its minimum rotated rectangle."""
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return 0.0
    r = np.asarray(mrr.exterior.coords)[:4]
    e0, e1 = r[1] - r[0], r[2] - r[1]
    e = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
    return float(np.arctan2(e[1], e[0]))


def _cuts(vals, merge=0.6):
    vals = sorted(vals)
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] > merge:
            out.append(v)
        else:
            out[-1] = (out[-1] + v) / 2
    return out


def rect_parts(poly: Polygon, min_side: float = 3.0, cover: float = 0.9, max_parts: int = 4,
               spill: float = 0.06) -> list[Polygon] | None:
    """A few overlapping rectangles that together cover `cover` of the footprint and stay inside it
    (each may spill out by at most `spill` of its own area). None when the shape does not break
    up that way (round, diagonal or very ragged footprints keep their flat roof)."""
    if poly.is_empty or poly.area < 2 * min_side * min_side:
        return None
    ang = frame(poly)
    c = poly.centroid
    q = affinity.rotate(poly, -ang, origin=c, use_radians=True)
    pts = np.asarray(q.exterior.coords)[:-1]
    xs, ys = _cuts(pts[:, 0].tolist()), _cuts(pts[:, 1].tolist())
    if len(xs) > 14 or len(ys) > 14 or len(xs) < 2 or len(ys) < 2:
        return None
    nx, ny = len(xs) - 1, len(ys) - 1
    inside = np.zeros((nx, ny), bool)
    for i in range(nx):
        for j in range(ny):
            cell = box(xs[i], ys[j], xs[i + 1], ys[j + 1])
            if cell.area > 0 and q.intersection(cell).area / cell.area > 0.85:
                inside[i, j] = True
    if not inside.any():
        return None
    # every all-inside rectangle of cells, biggest first
    cands = []
    for i0 in range(nx):
        for i1 in range(i0, nx):
            for j0 in range(ny):
                for j1 in range(j0, ny):
                    if inside[i0:i1 + 1, j0:j1 + 1].all():
                        w, h = xs[i1 + 1] - xs[i0], ys[j1 + 1] - ys[j0]
                        if min(w, h) >= min_side:
                            cands.append((w * h, i0, i1, j0, j1))
    cands.sort(reverse=True)
    covered = np.zeros_like(inside)
    parts = []
    for _, i0, i1, j0, j1 in cands:
        if covered[i0:i1 + 1, j0:j1 + 1].all():
            continue  # adds nothing new
        r = box(xs[i0], ys[j0], xs[i1 + 1], ys[j1 + 1])
        if r.difference(q).area > spill * r.area:
            continue
        parts.append(r)
        covered[i0:i1 + 1, j0:j1 + 1] = True
        if len(parts) >= max_parts:
            break
    if not parts:
        return None
    from shapely.ops import unary_union
    if unary_union(parts).intersection(q).area < cover * q.area:
        return None
    return [affinity.rotate(p, ang, origin=c, use_radians=True) for p in parts]
