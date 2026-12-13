"""Landmark shape kits: the parts that make a famous building recognisable, built on its real footprint.

A landmark template in "shape" mode keeps the generated body (walls, floors, windows, from its
recipe) and adds the features the street rules can't make: domes and minarets, a church tower
with a spire, a tower's rooftop crown and mast, the folded cap of a round theatre, a terminal's
long canopy, a row of columns with a pediment. Every feature is sized from the footprint itself,
so the same kit fits the real building wherever the map puts it. Photos set the numbers: the
agent (or `terrakiln landmark`) reads them and fills in the template's "shape" block.

shape fields (all optional except kit):

    kit             mosque | church | tower | rotunda | terminal | civic
    accent          hex colour of domes, spires, caps and roofs
    trim            hex colour of columns, balconies, finials
    mosque:  domes (int, 1 to 5), dome_size (0.2 to 0.6 of the short side), dome_shape (round | onion |
             low), minarets (0 to 4), minaret_height (m), finial (crescent | none)
    church:  tower (front | none), tower_height (m above the roof), spire_height (m), pinnacles (bool)
    tower:   crown (plant | stepped | none), mast_height (m), podium_floors (int, wider glass base)
    rotunda: cap_rise (m), folds (int), overhang (m)
    terminal: canopy_overhang (m), canopy_rise (m), columns (bool)
    civic:   columns (int across the front, 0 for auto), column_floors (int), pediment (bool)
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon

KITS = ("mosque", "church", "tower", "rotunda", "terminal", "civic")

SHAPE_FIELDS = {
    "kit": "mosque | church | tower | rotunda | terminal | civic",
    "accent": "hex colour of domes, spires, caps and roofs",
    "trim": "hex colour of columns, balconies and finials",
    "domes": "mosque: int 1 to 5", "dome_size": "mosque: 0.2 to 0.6 of the short side",
    "dome_shape": "mosque: round | onion | low", "minarets": "mosque: 0 to 4",
    "minaret_height": "mosque: metres", "finial": "mosque: crescent | none",
    "tower": "church: front | none", "tower_height": "church: metres above the eaves",
    "spire_height": "church: metres", "pinnacles": "church: true | false",
    "crown": "tower: plant | stepped | none", "mast_height": "tower: metres",
    "podium_floors": "tower: int, floors of a wider base",
    "cap_rise": "rotunda: metres", "folds": "rotunda: int", "overhang": "rotunda: metres",
    "canopy_overhang": "terminal: metres", "canopy_rise": "terminal: metres", "columns": "terminal: bool, civic: int",
    "column_floors": "civic: int", "pediment": "civic: true | false",
}


def _rgb(h):
    from .geometry import rgb
    return rgb(h)


def _frame(ext):
    poly = Polygon(ext)
    mrr = poly.minimum_rotated_rectangle
    c = np.asarray(mrr.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e1) < np.hypot(*e2):
        e1, e2 = e2, e1
    Lu, Lv = float(np.hypot(*e1)), float(np.hypot(*e2))
    u, v = e1 / Lu, e2 / Lv
    ctr = np.asarray(poly.centroid.coords[0])
    return poly, ctr, u, v, Lu, Lv


def _front(b, poly, ctr):
    """Outward unit normal and midpoint of the main front: the longest street-facing wall."""
    ext = np.asarray(b["footprint"], dtype=float)
    fronts = b.get("fronts") or []
    best = None
    for i in range(len(ext)):
        a, c = ext[i], ext[(i + 1) % len(ext)]
        L = float(np.hypot(*(c - a)))
        if L < 1e-6:
            continue
        score = L * (2.0 if i < len(fronts) and fronts[i] else 1.0)
        if best is None or score > best[0]:
            best = (score, a, c, L)
    _, a, c, L = best
    d = (c - a) / L
    n = np.array([d[1], -d[0]])
    mid = (a + c) / 2
    if poly.contains(Point(*(mid + n * 0.3))):
        n = -n
    return mid, n, d, L


def lathe(buf, mat, cx, cy, prof, col, segs=32, uvs=3.0, phase=0.0, fold=0.0):
    """Surface of revolution from a (radius, z) profile, bottom to top. fold lifts every other
    vertex by `fold` metres (scaled down toward the top) for pleated roofs."""
    prof = [(float(r), float(z)) for r, z in prof]
    verts, uv, tris = [], [], []
    n = len(prof)
    for i, (r, z) in enumerate(prof):
        t = i / max(n - 1, 1)
        for j in range(segs + 1):
            a = phase + 2 * math.pi * j / segs
            zz = z + (fold * (1 - t) if (j % 2 == 0 and fold) else 0.0)
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a), zz))
            uv.append((2 * math.pi * max(r, 0.5) * j / segs / uvs, z / uvs))
    w = segs + 1
    for i in range(n - 1):
        for j in range(segs):
            p = i * w + j
            tris.append((p, p + 1, p + w + 1))
            tris.append((p, p + w + 1, p + w))
    buf.add(mat, verts, uv, col, tris)


def _disc(buf, mat, cx, cy, r, z, col, segs=32, down=False):
    verts = [(cx, cy, z)] + [(cx + r * math.cos(2 * math.pi * j / segs), cy + r * math.sin(2 * math.pi * j / segs), z)
                             for j in range(segs)]
    uv = [(0.5, 0.5)] + [(0.5 + 0.5 * math.cos(2 * math.pi * j / segs), 0.5 + 0.5 * math.sin(2 * math.pi * j / segs))
                         for j in range(segs)]
    tris = [((0, j + 2, j + 1) if down else (0, j + 1, j + 2)) for j in range(segs - 1)]
    tris.append((0, 1, segs) if down else (0, segs, 1))
    buf.add(mat, verts, uv, col, tris)


# ------------------------------------------------------------------ features
def dome(buf, x, y, z, R, col, shape="round", drum=0.0, drum_col=None, finial="crescent", finial_col=None, segs=40):
    if drum > 0:
        lathe(buf, "plaster", x, y, [(R * 1.02, z), (R * 1.02, z + drum)], drum_col, segs=segs)
        lathe(buf, "concrete", x, y, [(R * 1.02, z + drum), (R * 1.1, z + drum), (R * 1.1, z + drum + 0.35),
                                      (R, z + drum + 0.35)], drum_col, segs=segs)
        z += drum + 0.35
    prof = []
    k = 14
    for i in range(k + 1):
        t = i / k * math.pi / 2
        if shape == "onion":
            r = R * (math.cos(t) + 0.28 * math.sin(2 * t)) * (1 - 0.15 * (i / k) ** 3)
            h = R * 1.55 * math.sin(t)
        elif shape == "low":
            r, h = R * math.cos(t), R * 0.55 * math.sin(t)
        else:
            r, h = R * math.cos(t), R * 1.02 * math.sin(t)
        prof.append((max(r, 0.0), z + h))
    lathe(buf, "paint", x, y, prof, col, segs=segs, uvs=2.0)
    top = prof[-1][1]
    fc = finial_col if finial_col is not None else _rgb("#c9a34a")
    if finial == "crescent":
        lathe(buf, "frame", x, y, [(0.06 * R + 0.05, top - 0.1), (0.04 * R + 0.04, top + 0.2 * R + 0.6),
                                   (0.0, top + 0.2 * R + 0.65)], fc, segs=8)
        rr = 0.12 * R + 0.25
        zc = top + 0.2 * R + 0.65 + rr
        from .geometry import box_oriented
        for j in range(9):          # a crescent as a bent bar in the x-z plane
            a0 = math.pi * (0.6 + 0.09 * j)
            box_oriented(buf, "frame", (x + rr * math.cos(a0), y, zc + rr * math.sin(a0) - 0.05),
                         (0.09, 0.09, rr * 0.3), 0.0, fc)
    return top


def minaret(buf, x, y, z, H, R, wall, accent, trim):
    lathe(buf, "plaster", x, y, [(R * 1.25, z), (R * 1.25, z + 2.0), (R, z + 2.2), (R, z + H * 0.55)], wall, segs=8,
          phase=math.pi / 8)
    for zb, k in ((H * 0.55, 1.6), (H * 0.8, 1.45)):
        lathe(buf, "concrete", x, y, [(R * 0.95, z + zb - 0.6), (R * k, z + zb - 0.05), (R * k, z + zb + 0.15),
                                      (R * k - 0.06, z + zb + 0.15)], trim, segs=16)
        _disc(buf, "concrete", x, y, R * k - 0.06, z + zb + 0.15, trim, segs=16)
        lathe(buf, "frame", x, y, [(R * k - 0.05, z + zb + 0.15), (R * k - 0.05, z + zb + 1.05)], trim, segs=16)
    lathe(buf, "plaster", x, y, [(R * 0.9, z + H * 0.55), (R * 0.9, z + H * 0.8), (R * 0.72, z + H * 0.8 + 0.2),
                                 (R * 0.72, z + H * 0.9)], wall, segs=8, phase=math.pi / 8)
    dome(buf, x, y, z + H * 0.9, R * 0.85, accent, shape="onion", finial="crescent", segs=16)


def minaret_spots(poly, ctr, mr=1.15):
    """Where a mosque's minarets stand: in from each corner of the footprint's bounding
    rectangle until the whole base is on the footprint."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    inner = poly.buffer(-mr * 1.4)
    out = []
    for q in rect:
        dq = (ctr - q) / np.hypot(*(ctr - q))
        for t in np.arange(1.5, np.hypot(*(ctr - q)) * 0.8, 0.5):
            c = q + dq * t
            if inner.contains(Point(*c)):
                out.append(c)
                break
    return out


def gothic_walls(buf, b, poly, base, top, wall, trim, tower_box=None):
    """Buttresses and tall pointed (lancet) windows along a church's long walls."""
    from .geometry import box_oriented
    ext = np.asarray(b["footprint"], dtype=float)
    glass = _rgb("#2c3540")
    for i in range(len(ext)):
        a, c = ext[i], ext[(i + 1) % len(ext)]
        L = float(np.hypot(*(c - a)))
        if L < 6.0:
            continue
        d = (c - a) / L
        nrm = np.array([d[1], -d[0]])
        if poly.contains(Point(*((a + c) / 2 + nrm * 0.4))):
            nrm = -nrm
        hd = math.atan2(nrm[1], nrm[0])
        if float(np.dot(d, [-nrm[1], nrm[0]])) < 0:   # d runs to the viewer's right, for front-facing quads
            a, c, d = c, a, -d
        n = max(1, int(L // 4.6))
        step = L / n
        H = top - base
        for k in range(n + 1):
            q = a + d * (k * step)
            if tower_box is not None and tower_box.distance(Point(*q)) < 1.0:
                continue
            box_oriented(buf, "plaster", (q[0] + nrm[0] * 0.35, q[1] + nrm[1] * 0.35, base - 0.3),
                         (0.7, 0.8, H * 0.82), hd, wall, uvscale=2.0)
            box_oriented(buf, "concrete", (q[0] + nrm[0] * 0.25, q[1] + nrm[1] * 0.25, base + H * 0.82 - 0.3),
                         (0.5, 0.85, 0.5), hd, trim)
        if H < 5.0:
            continue
        z0, z1 = base + 1.8, top - 2.2
        tip = min(1.2, (z1 - z0) * 0.2)
        for k in range(n):
            m = a + d * ((k + 0.5) * step) + nrm * 0.04
            if tower_box is not None and tower_box.distance(Point(*m)) < 2.0:
                continue
            hw = min(0.65, step * 0.16)
            l, r = m - d * hw, m + d * hw
            # stone surround, then the glass, then the pointed head
            sl, sr = m - d * (hw + 0.18), m + d * (hw + 0.18)
            buf.quad("concrete", [*sl, z0 - 0.15], [*sr, z0 - 0.15], [*sr, z1 - tip], [*sl, z1 - tip],
                     [(0, 0), (1, 0), (1, 1), (0, 1)], trim)
            buf.add("concrete", [[*sl, z1 - tip], [*sr, z1 - tip], [*m, z1 + 0.25]],
                    [(0, 0), (1, 0), (0.5, 1)], trim, [[0, 1, 2]])
            l2, r2 = l + nrm * 0.02, r + nrm * 0.02
            m2 = m + nrm * 0.02
            buf.quad("glass", [*l2, z0], [*r2, z0], [*r2, z1 - tip], [*l2, z1 - tip],
                     [(0, 0), (1, 0), (1, 1), (0, 1)], glass)
            buf.add("glass", [[*l2, z1 - tip], [*r2, z1 - tip], [*m2, z1]], [(0, 0), (1, 0), (0.5, 1)], glass, [[0, 1, 2]])


def spire_tower(buf, cx, cy, z0, w, h, spire, heading, wall, accent, trim, pinnacles=True):
    from .geometry import box_oriented
    box_oriented(buf, "plaster", (cx, cy, z0), (w, w, h), heading, wall, uvscale=3.0)
    # belfry louvres on each face
    c, s = math.cos(heading), math.sin(heading)
    for k in range(4):
        a = heading + k * math.pi / 2
        nx, ny = math.cos(a), math.sin(a)
        px, py = cx + nx * (w / 2 + 0.02), cy + ny * (w / 2 + 0.02)
        box_oriented(buf, "louvre", (px, py, z0 + h - 4.2), (0.04, w * 0.38, 2.6), a, _rgb("#3a3530"))
        box_oriented(buf, "concrete", (px, py, z0 + h - 0.6), (0.25, w + 0.1, 0.6), a, trim)
    lathe(buf, "paint", cx, cy, [(w * 0.62, z0 + h), (w * 0.62, z0 + h + 0.3), (0.0, z0 + h + spire)], accent, segs=4,
          phase=heading + math.pi / 4)
    lathe(buf, "frame", cx, cy, [(0.06, z0 + h + spire - 0.1), (0.04, z0 + h + spire + 1.6), (0, z0 + h + spire + 1.7)],
          _rgb("#c9a34a"), segs=6)
    box_oriented(buf, "frame", (cx, cy, z0 + h + spire + 1.0), (0.08, 0.7, 0.08), heading, _rgb("#c9a34a"))
    if pinnacles:
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            px = cx + (dx * c - dy * s) * w / 2
            py = cy + (dx * s + dy * c) * w / 2
            lathe(buf, "plaster", px, py, [(0.35, z0 + h), (0.35, z0 + h + 1.0), (0.0, z0 + h + 2.6)], wall, segs=4,
                  phase=heading + math.pi / 4)


def folded_cap(buf, cx, cy, z, R, rise, folds, overhang, accent, wall):
    """The National Theatre look: a pleated cap whose rim sticks out past a ring of columns."""
    Ro = R + overhang
    segs = max(8, 2 * int(folds))
    lathe(buf, "paint", cx, cy, [(Ro, z), (Ro * 0.98, z + 0.9), (Ro * 0.55, z + rise * 0.7), (Ro * 0.18, z + rise),
                                 (0.0, z + rise * 1.04)], accent, segs=segs, fold=1.4, uvs=4.0)
    lathe(buf, "paint", cx, cy, [(0.0, z - 0.05), (Ro, z - 0.05)], accent, segs=segs)       # soffit
    lathe(buf, "concrete", cx, cy, [(Ro + 0.05, z - 0.6), (Ro + 0.05, z + 0.05)], wall, segs=segs)  # rim fascia
    n = max(12, int(2 * math.pi * R / 6))
    for j in range(n):                       # columns ring under the cap rim
        a = 2 * math.pi * (j + 0.5) / n
        px, py = cx + (R + overhang * 0.55) * math.cos(a), cy + (R + overhang * 0.55) * math.sin(a)
        lathe(buf, "concrete", px, py, [(0.45, z - 7.0), (0.45, z - 0.6)], wall, segs=10)


def canopy(buf, ctr, u, v, Lu, Lv, z, overhang, rise, accent, trim, columns=True):
    from .geometry import box_oriented
    n_u, n_v = max(4, int(Lu / 6)), 10
    W = Lv / 2 + overhang
    verts, uv, tris = [], [], []
    for i in range(n_u + 1):
        su = -Lu / 2 - 2 + (Lu + 4) * i / n_u
        for j in range(n_v + 1):
            sv = -W + 2 * W * j / n_v
            h = rise * (1 - (sv / W) ** 2)
            p = ctr + u * su + v * sv
            verts.append((p[0], p[1], z + h))
            uv.append((su / 4, sv / 4))
    w = n_v + 1
    for i in range(n_u):
        for j in range(n_v):
            q = i * w + j
            tris += [(q, q + w, q + w + 1), (q, q + w + 1, q + 1)]
    buf.add("zinc_galv", verts, uv, accent, tris)
    buf.add("paint", verts, uv, trim, [(a, c, b) for a, b, c in tris])      # underside
    heading = math.atan2(u[1], u[0])
    for sv in (-W, W):
        p = ctr + v * sv
        box_oriented(buf, "concrete", (p[0], p[1], z - 0.4), (Lu + 4, 0.35, 0.5), heading, trim)
    if columns:
        k = max(2, int((Lu + 4) / 9))
        for i in range(k + 1):
            su = -Lu / 2 - 2 + (Lu + 4) * i / k
            for sv in (-W + 0.6, W - 0.6):
                p = ctr + u * su + v * sv
                lathe(buf, "frame", p[0], p[1], [(0.35, z - 9.0), (0.35, z), (0.12, z + 0.4)], trim, segs=10)


def colonnade(buf, mid, n, d, L, z0, H, count, wall, trim, pediment=True):
    from .geometry import box_oriented
    depth = 3.2
    count = count or max(4, int(L / 3.6))
    span = L * 0.86
    heading = math.atan2(d[1], d[0])
    base = mid + n * depth / 2
    box_oriented(buf, "concrete", (base[0], base[1], z0 - 0.3), (span + 1.2, depth + 0.6, 0.75), heading, trim)
    for k in range(count):
        t = -span / 2 + span * k / max(count - 1, 1)
        p = mid + d * t + n * (depth - 0.4)
        r = min(0.55, span / count * 0.18)
        lathe(buf, "concrete", p[0], p[1], [(r * 1.3, z0 + 0.45), (r * 1.3, z0 + 0.8), (r, z0 + 0.9), (r * 0.88, z0 + H - 0.9),
                                           (r * 1.3, z0 + H - 0.5), (r * 1.3, z0 + H)], trim, segs=14)
    box_oriented(buf, "concrete", (base[0], base[1], z0 + H), (span + 1.0, depth + 0.4, 1.3), heading, trim)
    if pediment:
        a = mid + d * (span / 2 + 0.5) + n * (depth + 0.2)
        c = mid - d * (span / 2 + 0.5) + n * (depth + 0.2)
        top = mid + n * (depth + 0.2)
        zt = z0 + H + 1.3
        rise = min(span * 0.16, 5.0)
        for off in (0.0, -depth - 0.4):
            aa, cc, tt = a + n * off, c + n * off, top + n * off
            if off == 0.0:
                buf.add("plaster", [(*aa, zt), (*cc, zt), (*tt, zt + rise)], [(0, 0), (span / 3, 0), (span / 6, rise / 3)],
                        wall, [(0, 2, 1), (0, 1, 2)])
        for s_ in (1, -1):
            e = mid + d * s_ * (span / 2 + 0.5)
            buf.quad("paint", (*(e + n * (depth + 0.3)), zt), (*(e - n * 0.3), zt), (*(mid - n * 0.3), zt + rise),
                     (*(mid + n * (depth + 0.3)), zt + rise), [(0, 0), (1, 0), (1, 1), (0, 1)], trim)
            buf.quad("paint", (*(mid + n * (depth + 0.3)), zt + rise), (*(mid - n * 0.3), zt + rise),
                     (*(e - n * 0.3), zt), (*(e + n * (depth + 0.3)), zt), [(0, 0), (1, 0), (1, 1), (0, 1)], trim)


# ------------------------------------------------------------------ kits
def add_features(buf, b, detail=0):
    """Add the landmark's kit on top of its generated body. Returns nothing; LOD1 gets the big
    shapes only."""
    sh = (b.get("landmark") or {}).get("shape") or {}
    kit = sh.get("kit")
    if kit not in KITS:
        return
    s = b["style"]
    base = float(b["base_z"])
    gh, fh = float(s["ground_height"]), float(s["floor_height"])
    floors = max(1, int(b["floors"]))
    top = base + gh + (floors - 1) * fh
    wall = _rgb(s["wall_color"])
    accent = _rgb(sh.get("accent", "#2f6b4f"))
    trim = _rgb(sh.get("trim", "#e9e4d8"))
    poly, ctr, u, v, Lu, Lv = _frame(b["footprint"])
    roof_z = top + 0.9 if s.get("roof") == "flat_parapet" else top
    heading = math.atan2(u[1], u[0])

    if kit == "mosque":
        nd = max(1, min(5, int(sh.get("domes", 1))))
        R = max(2.0, float(sh.get("dome_size", 0.4)) * Lv / 2)
        shape = sh.get("dome_shape", "round")
        # one main dome in the middle, smaller ones along the long side, then across it
        spots = [(0.0, 0.0, 1.0), (Lu * 0.3, 0.0, 0.45), (-Lu * 0.3, 0.0, 0.45),
                 (0.0, Lv * 0.28, 0.4), (0.0, -Lv * 0.28, 0.4)]
        for k, (su, sv, f) in enumerate(spots[:nd]):
            if detail and k:
                break
            p = ctr + u * su + v * sv
            if not poly.buffer(-0.5).contains(Point(*p)):
                continue
            # the drum stands on the roof slab itself (inside the parapet), on a low stepped base
            z0 = top - 0.05
            lathe(buf, "concrete", p[0], p[1], [(R * f * 1.16, z0), (R * f * 1.16, z0 + 0.55), (R * f * 1.02, z0 + 0.55)],
                  trim, segs=40 if not detail else 16)
            dome(buf, p[0], p[1], z0 + 0.5, R * f, accent, shape=shape, drum=R * f * 0.35 + 0.45,
                 drum_col=wall, finial=sh.get("finial", "crescent"), segs=40 if not detail else 16)
        nm = max(0, min(4, int(sh.get("minarets", 4))))
        mh = float(sh.get("minaret_height", max(roof_z - base + 14, 30)))
        mr = 1.15
        for p in minaret_spots(poly, ctr, mr)[:nm]:
            minaret(buf, p[0], p[1], base - 0.3, mh, mr, wall, accent, trim)
    elif kit == "church":
        if sh.get("tower", "front") == "front":
            mid, n, d, L = _front(b, poly, ctr)
            w = min(Lv * 0.42, 8.5, L * 0.5)
            p = mid - n * (w / 2 - 0.4)
            th = float(sh.get("tower_height", 12.0))
            spire_tower(buf, p[0], p[1], base - 0.3, w, (top - base) + th, float(sh.get("spire_height", 14.0)),
                        math.atan2(d[1], d[0]), wall, accent, trim, pinnacles=bool(sh.get("pinnacles", True)) and not detail)
            tb = Point(*p).buffer(w * 0.75)
        else:
            tb = None
        if not detail:
            gothic_walls(buf, b, poly, base, top, wall, trim, tower_box=tb)
    elif kit == "tower":
        crown = sh.get("crown", "plant")
        from .geometry import box_oriented
        if crown in ("plant", "stepped"):
            box_oriented(buf, "concrete", (ctr[0], ctr[1], roof_z - 0.2), (Lu * 0.6, Lv * 0.6, 4.2), heading, trim)
            box_oriented(buf, "louvre", (ctr[0], ctr[1], roof_z + 0.4), (Lu * 0.6 + 0.05, Lv * 0.6 + 0.05, 2.8), heading,
                         _rgb("#4a4d52"))
            if crown == "stepped":
                box_oriented(buf, "concrete", (ctr[0], ctr[1], roof_z + 4.0), (Lu * 0.38, Lv * 0.38, 3.0), heading, trim)
        mh = float(sh.get("mast_height", 10.0))
        if mh > 0:
            zt = roof_z + (7.0 if crown == "stepped" else 4.0)
            lathe(buf, "frame", ctr[0], ctr[1], [(0.25, zt - 0.2), (0.12, zt + mh), (0.0, zt + mh + 0.2)], _rgb("#b8bcc2"), segs=6)
            for k in range(3):
                box_oriented(buf, "frame", (ctr[0], ctr[1], zt + mh * (0.3 + 0.2 * k)), (1.6 - 0.4 * k, 0.08, 0.08),
                             heading, _rgb("#b8bcc2"))
        pf = int(sh.get("podium_floors", 0))
        if pf > 0:
            zp = base + gh + (pf - 1) * fh
            box_oriented(buf, "glass", (ctr[0], ctr[1], base - 0.3), (Lu + 5, Lv + 5, zp - base + 0.3), heading,
                         _rgb("#6f8796"))
            box_oriented(buf, "concrete", (ctr[0], ctr[1], zp), (Lu + 5.4, Lv + 5.4, 0.8), heading, trim)
    elif kit == "rotunda":
        R = math.sqrt(poly.area / math.pi)
        folded_cap(buf, ctr[0], ctr[1], roof_z, R, float(sh.get("cap_rise", R * 0.22)), int(sh.get("folds", 24)),
                   float(sh.get("overhang", 4.0)), accent, trim)
    elif kit == "terminal":
        canopy(buf, ctr, u, v, Lu, Lv, roof_z + 0.4, float(sh.get("canopy_overhang", 8.0)),
               float(sh.get("canopy_rise", 3.0)), accent, trim, columns=bool(sh.get("columns", True)))
    elif kit == "civic":
        mid, n, d, L = _front(b, poly, ctr)
        cf = max(1, int(sh.get("column_floors", 2)))
        H = gh + (cf - 1) * fh
        colonnade(buf, mid, n, d, L, base, H, int(sh.get("columns", 0)), wall, trim,
                  pediment=bool(sh.get("pediment", True)))


def palette_from_photos(paths, k=5):
    """Dominant colours of a building in its photos (sky and dark shadow left out), most common first."""
    from PIL import Image
    px = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((160, 160))
        a = np.asarray(im, dtype=np.float32).reshape(-1, 3)
        r, g, bl = a[:, 0], a[:, 1], a[:, 2]
        sky = (bl > r + 18) & (bl > g + 5) & (bl > 120)
        keep = ~sky & (a.sum(1) > 60) & (a.sum(1) < 735)
        px.append(a[keep])
    if not px:
        return []
    X = np.concatenate(px)
    if len(X) < k:
        return []
    rng = np.random.default_rng(0)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(15):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C = np.array([X[lab == i].mean(0) if np.any(lab == i) else C[i] for i in range(k)])
    counts = np.bincount(lab, minlength=k)
    order = np.argsort(-counts)
    return ["#%02x%02x%02x" % tuple(int(x) for x in C[i]) for i in order]
