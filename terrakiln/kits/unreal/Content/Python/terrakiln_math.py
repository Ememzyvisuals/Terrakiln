"""Placement maths for the Unreal kit, kept free of the unreal module so it can be tested anywhere.

area.json holds glTF metres (X east, Y up, Z south). Unreal's glTF importer turns the meshes into
its own axes (Z up, centimetres, left-handed). The kit imports axes.glb, whose corners sit 1, 2 and
3 m along glTF X, Y and Z, reads back where they landed, and uses that same map M for every prop:
position M p, rotation M R M^-1, scale permuted the same way. So props always sit on the chunk
meshes, whatever the importer's own axis rule is.
"""
from __future__ import annotations

import math

# what Unreal's importer does when the probe cannot be read: glTF +Z (front) to Unreal +X,
# glTF +Y (up) to +Z, glTF +X to -Y, metres to centimetres
FALLBACK = [[0.0, 0.0, 100.0], [-100.0, 0.0, 0.0], [0.0, 100.0, 0.0]]


def axes_from_probe(points):
    """M (3x3, rows) from the probe's imported corner positions (any order, origin included)."""
    uniq = {}
    for p in points:   # importers split vertices by normal, so each corner comes several times
        if math.sqrt(sum(c * c for c in p)) > 1e-3:
            uniq.setdefault(tuple(round(c, 3) for c in p), list(p))
    pts = sorted(uniq.values(), key=lambda p: math.sqrt(sum(c * c for c in p)))
    if len(pts) < 3:
        return None
    cols = [[c / k for c in p] for p, k in zip(pts[:3], (1.0, 2.0, 3.0))]
    return [[cols[j][i] for j in range(3)] for i in range(3)]


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mulv(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def normalised(m):
    """M with each column made unit length (the rotation and mirror part of M)."""
    out = [row[:] for row in m]
    for j in range(3):
        k = math.sqrt(sum(m[i][j] ** 2 for i in range(3))) or 1.0
        for i in range(3):
            out[i][j] = m[i][j] / k
    return out


def quat_matrix(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def place(m, pl):
    """A placement {p, q, s} as (location, x axis, z axis, scale) in engine space."""
    mn = normalised(m)
    r = mul(mul(mn, quat_matrix(pl["q"])), transpose(mn))
    s = pl.get("s") or [1.0, 1.0, 1.0]
    scale = [sum(abs(mn[i][k]) * s[k] for k in range(3)) for i in range(3)]
    return mulv(m, pl["p"]), [r[0][0], r[1][0], r[2][0]], [r[0][2], r[1][2], r[2][2]], scale


def point(m, p):
    return mulv(m, p)
