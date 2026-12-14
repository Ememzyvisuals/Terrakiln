"""Landmark shape kits: the parts that make a famous building recognisable, built on its real footprint.

A landmark template in "shape" mode keeps the generated body (walls, floors, windows, from its
recipe) and adds the features the street rules can't make: domes and minarets, a church tower
with a spire, a tower's rooftop crown and mast, the folded cap of a round theatre, a terminal's
long canopy, a row of columns with a pediment. Every feature is sized from the footprint itself,
so the same kit fits the real building wherever the map puts it. Photos set the numbers: the
agent (or `terrakiln landmark`) reads them and fills in the template's "shape" block.

shape fields (all optional except kit):

    kit             mosque | church | tower | rotunda | terminal | civic | stadium
    accent          hex colour of domes, spires, caps and roofs
    trim            hex colour of columns, balconies, finials
    mosque:  domes (int, 1 to 5), dome_size (0.2 to 0.6 of the short side), dome_shape (round | onion |
             low), minarets (0 to 4), minaret_height (m), finial (crescent | none)
    church:  tower (front | none), tower_height (m above the roof), spire_height (m), pinnacles (bool)
    tower:   crown (plant | stepped | none), mast_height (m), podium_floors (int, wider glass base),
             fins (m between vertical sun fins on every face, 0 for none)
    rotunda: cap_rise (m), folds (int), overhang (m), fold_depth (m the rim zigzags)
    terminal: canopy_overhang (m), canopy_rise (m), columns (bool)
    civic:   columns (int across the front, 0 for auto), column_floors (int), pediment (bool)
    stadium: stand_height (m), stand_depth (m), seat_colors (list of hex), roof (main | both | none),
             track (bool), track_color (hex), floodlights (0 to 4), scoreboard (bool)
             The stadium kit replaces the generated body: stands, pitch, track, roof and masts.
    gate:    span (m of road the portal crosses), height (m to the top of the beam), lean (m the
             outer pylons lean out at the top), island (bool, a middle pylon between the two
             carriageways), clock (bool, a lit clock on top), booths (0 to 2 security booths),
             barriers (bool), sign_text (the lettering on the beam), sign_color (hex),
             letter_color (hex). A gate stands across a road, so its template is placed with
             match.at = [lon, lat] (snapped onto the nearest road), not on a building footprint.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon

KITS = ("mosque", "church", "tower", "rotunda", "terminal", "civic", "stadium", "gate")
BODYLESS = ("stadium", "gate")       # kits that draw the whole building, with no generated walls

SHAPE_FIELDS = {
    "kit": "mosque | church | tower | rotunda | terminal | civic | stadium",
    "accent": "hex colour of domes, spires, caps and roofs",
    "trim": "hex colour of columns, balconies and finials",
    "domes": "mosque: int 1 to 5", "dome_size": "mosque: 0.2 to 0.6 of the short side",
    "dome_shape": "mosque: round | onion | low", "minarets": "mosque: 0 to 4",
    "minaret_height": "mosque: metres", "finial": "mosque: crescent | none",
    "tower": "church: front | none", "tower_height": "church: metres above the eaves",
    "spire_height": "church: metres, 0 for a flat-topped tower", "pinnacles": "church: true | false",
    "clock": "church: true | false, clock faces on the tower",
    "crown": "tower: plant | stepped | none", "mast_height": "tower: metres",
    "podium_floors": "tower: int, floors of a wider base", "fins": "tower: metres between vertical fins, 0 none",
    "cap_rise": "rotunda: metres", "folds": "rotunda: int",
    "drum_height": "rotunda: metres of glazed drum ringed by leaning ribs above the podium, 0 for the plain cap",
    "drum_radius": "rotunda: 0.5 to 0.9 of the footprint radius", "rib_lean": "rotunda: metres the ribs lean out",
    "glass": "rotunda: hex colour of the drum glazing", "overhang": "rotunda: metres", "fold_depth": "rotunda: metres the rim zigzags up and down",
    "canopy_overhang": "terminal: metres", "canopy_rise": "terminal: metres", "columns": "terminal: bool, civic: int",
    "column_floors": "civic: int", "pediment": "civic: true | false",
    "stand_height": "stadium: metres to the top row", "stand_depth": "stadium: metres from pitch wall to back wall",
    "seat_colors": "stadium: list of hex, in turn round the bowl", "roof": "stadium: main | both | none",
    "track": "stadium: true | false", "track_color": "stadium: hex", "floodlights": "stadium: 0 to 4",
    "scoreboard": "stadium: true | false",
    "span": "gate: metres of road crossed", "height": "gate: metres to the top of the beam",
    "lean": "gate: metres the outer pylons lean out", "island": "gate: true | false",
    "clock": "gate: true | false", "booths": "gate: 0 to 2", "barriers": "gate: true | false",
    "sign_text": "gate: lettering on the beam", "sign_color": "gate: hex", "letter_color": "gate: hex",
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


def spire_tower(buf, cx, cy, z0, w, h, spire, heading, wall, accent, trim, pinnacles=True, clock=False):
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
    if clock:
        # a white clock face with dark hands on each side, below the belfry
        for k in range(4):
            a = heading + k * math.pi / 2
            nx, ny = math.cos(a), math.sin(a)
            r = w * 0.27
            zc = z0 + h - 4.2 - r - 1.2
            px, py = cx + nx * (w / 2 + 0.06), cy + ny * (w / 2 + 0.06)
            tx, ty = -ny, nx
            ring = [(px + tx * r * math.cos(t) , py + ty * r * math.cos(t), zc + r * math.sin(t))
                    for t in np.linspace(0, 2 * math.pi, 25)[:-1]]
            buf.add("paint", [(px, py, zc)] + ring, [(0.5, 0.5)] * 25, _rgb("#f1efe8"),
                    [[0, 1 + i, 1 + (i + 1) % 24] for i in range(24)])
            for ang, ln in ((math.pi / 2 - 0.5, 0.8), (math.pi / 2 + 1.9, 0.55)):
                ex, ez = math.cos(ang) * r * ln, math.sin(ang) * r * ln
                q0 = np.array([px + nx * 0.03, py + ny * 0.03])
                hx, hy = tx * ex, ty * ex
                buf.quad("paint", (q0[0] - tx * 0.06, q0[1] - ty * 0.06, zc), (q0[0] + tx * 0.06, q0[1] + ty * 0.06, zc),
                         (q0[0] + hx + tx * 0.04, q0[1] + hy + ty * 0.04, zc + ez), (q0[0] + hx - tx * 0.04, q0[1] + hy - ty * 0.04, zc + ez),
                         [(0, 0), (1, 0), (1, 1), (0, 1)], _rgb("#1c1c1e"))
    if spire > 0:
        lathe(buf, "paint", cx, cy, [(w * 0.62, z0 + h), (w * 0.62, z0 + h + 0.3), (0.0, z0 + h + spire)], accent, segs=4,
              phase=heading + math.pi / 4)
        lathe(buf, "frame", cx, cy, [(0.06, z0 + h + spire - 0.1), (0.04, z0 + h + spire + 1.6), (0, z0 + h + spire + 1.7)],
              _rgb("#c9a34a"), segs=6)
        box_oriented(buf, "frame", (cx, cy, z0 + h + spire + 1.0), (0.08, 0.7, 0.08), heading, _rgb("#c9a34a"))
    else:
        # a flat top behind a parapet, as on towers that never got their spire
        box_oriented(buf, "concrete", (cx, cy, z0 + h - 0.1), (w + 0.5, w + 0.5, 1.3), heading, trim)
    if pinnacles:
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            px = cx + (dx * c - dy * s) * w / 2
            py = cy + (dx * s + dy * c) * w / 2
            lathe(buf, "plaster", px, py, [(0.35, z0 + h), (0.35, z0 + h + 1.0), (0.0, z0 + h + 2.6)], wall, segs=4,
                  phase=heading + math.pi / 4)


def rib_crown(buf, cx, cy, z, R, sh, accent, trim, detail=0):
    """The National Theatre as it stands: on a wide low podium, a dark glazed drum ringed by white
    ribs that lean outwards as they rise; their tops carry a white rim that dips in a V between
    every two ribs, and a shallow roof with a small crown covers it all."""
    n = max(8, int(sh.get("folds", 28)))
    Rd = R * float(sh.get("drum_radius", 0.72))
    hd = float(sh.get("drum_height", 14.0))
    lean = float(sh.get("rib_lean", 6.0))
    rise = float(sh.get("cap_rise", 8.0))
    dip = float(sh.get("fold_depth", 4.0))
    white = trim
    glass = _rgb(sh.get("glass", "#2b3034"))
    segs = 2 * n
    # the glazed drum, set back behind the ribs, with white floor bands
    lathe(buf, "glass", cx, cy, [(Rd - 1.2, z), (Rd - 1.2 + lean * 0.55, z + hd)], glass, segs=segs)
    for f in (0.33, 0.66):
        rr = Rd - 1.0 + lean * 0.55 * f
        lathe(buf, "concrete", cx, cy, [(rr + 0.5, z + hd * f - 0.35), (rr + 0.5, z + hd * f + 0.35)], white, segs=segs)
    # the ribs: leaning blades, one at every rim peak
    for j in range(n):
        a = 2 * math.pi * j / n
        ca, sa = math.cos(a), math.sin(a)
        ta = np.array([-sa, ca])
        rdir = np.array([ca, sa])
        def ring(r, zz, wt, dp):
            c0 = np.array([cx, cy]) + rdir * r
            return [(*(c0 - ta * wt - rdir * dp), zz), (*(c0 - ta * wt + rdir * dp), zz),
                    (*(c0 + ta * wt + rdir * dp), zz), (*(c0 + ta * wt - rdir * dp), zz)]
        hexa(buf, "concrete", ring(Rd, z - 0.2, 0.75, 0.8) + ring(Rd + lean, z + hd + dip, 0.55, 0.6), white)
    # the rim: a white band whose top and bottom zigzag, high at each rib and low between them
    Rr = Rd + lean
    top_v, uv, tris = [], [], []
    for j in range(segs + 1):
        a = 2 * math.pi * j / segs
        up = dip if j % 2 == 0 else 0.0
        x, y = cx + (Rr + 0.7) * math.cos(a), cy + (Rr + 0.7) * math.sin(a)
        top_v += [(x, y, z + hd - 1.8 + up), (x, y, z + hd + 0.6 + up)]
        uv += [(j * 0.5, 0), (j * 0.5, 1)]
    for j in range(segs):
        q = 2 * j
        tris += [(q, q + 2, q + 3), (q, q + 3, q + 1)]
    buf.add("concrete", top_v, uv, white, tris)
    # the roof: from the rim's top, a shallow dome, then a small crown
    rows = []
    for k in range(6):
        t = k / 5
        rows.append((Rr * (1 - 0.82 * t), z + hd + 0.6 + rise * math.sin(t * math.pi / 2)))
    verts, ruv, rt = [], [], []
    w = segs + 1
    for i, (r, h) in enumerate(rows):
        for j in range(segs + 1):
            a = 2 * math.pi * j / segs
            up = dip * (1 - i / 5) ** 2 if j % 2 == 0 else 0.0
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a), h + up))
            ruv.append((j * 0.5, i))
    for i in range(len(rows) - 1):
        for j in range(segs):
            q = i * w + j
            rt += [(q, q + 1, q + w + 1), (q, q + w + 1, q + w)]
    buf.add("paint", verts, ruv, accent, rt)
    zc = rows[-1][1]
    Rc = rows[-1][0]
    lathe(buf, "concrete", cx, cy, [(Rc, zc - 0.5), (Rc, zc + 2.2), (Rc * 0.7, zc + 3.2), (0.0, zc + 3.6)], white, segs=segs)


def folded_cap(buf, cx, cy, z, R, rise, folds, overhang, accent, wall, fold_depth=None, detail=0):
    """The National Theatre look: a pleated cap like a military peak cap. Its rim zigzags up and
    down in deep folds, overhangs a ring of columns, and rises to a smaller crown in the middle."""
    Ro = R + overhang
    segs = max(8, 2 * int(folds))
    fd = float(fold_depth if fold_depth is not None else max(1.4, R * 0.06))
    rows = [(Ro, 0.0), (Ro * 0.97, rise * 0.12), (Ro * 0.78, rise * 0.48), (Ro * 0.5, rise * 0.8),
            (Ro * 0.3, rise * 0.93)]
    # folded skirt: every other rim point is lifted by fd, fading out toward the crown
    verts, uv, tris = [], [], []
    for i, (r, h) in enumerate(rows):
        t = i / (len(rows) - 1)
        for j in range(segs + 1):
            a = 2 * math.pi * j / segs
            lift = fd * (1 - t) ** 1.3 if j % 2 == 0 else 0.0
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a), z + h + lift))
            uv.append((j * 0.5, h / 3))
    w = segs + 1
    for i in range(len(rows) - 1):
        for j in range(segs):
            q = i * w + j
            tris += [(q, q + 1, q + w + 1), (q, q + w + 1, q + w)]
    buf.add("paint", verts, uv, accent, tris)
    # underside of the brim and the zigzag fascia that closes it
    sverts, suv, stris = [], [], []
    for j in range(segs + 1):
        a = 2 * math.pi * j / segs
        lift = fd if j % 2 == 0 else 0.0
        x, y = cx + Ro * math.cos(a), cy + Ro * math.sin(a)
        sverts += [(x, y, z - 0.7), (x, y, z + lift)]
        suv += [(j * 0.5, 0), (j * 0.5, 1)]
    for j in range(segs):
        q = 2 * j
        stris += [(q, q + 2, q + 3), (q, q + 3, q + 1)]
    buf.add("concrete", sverts, suv, wall, stris)
    lathe(buf, "paint", cx, cy, [(0.0, z - 0.7), (Ro, z - 0.7)], _shade_rgb(accent, 0.8), segs=segs)       # soffit
    # the crown: a short drum with its own folded lid
    Rc = Ro * 0.3
    zc = z + rise * 0.93
    lathe(buf, "concrete", cx, cy, [(Rc, zc), (Rc, zc + rise * 0.22)], wall, segs=segs)
    cverts, cuv, ctris = [], [], []
    crow = [(Rc * 1.12, 0.0), (Rc * 0.6, rise * 0.12), (0.0, rise * 0.17)]
    for i, (r, h) in enumerate(crow):
        for j in range(segs + 1):
            a = 2 * math.pi * j / segs
            lift = fd * 0.45 if (j % 2 == 0 and i == 0) else 0.0
            cverts.append((cx + r * math.cos(a), cy + r * math.sin(a), zc + rise * 0.22 + h + lift))
            cuv.append((j * 0.5, h / 3))
    for i in range(len(crow) - 1):
        for j in range(segs):
            q = i * w + j
            ctris += [(q, q + 1, q + w + 1), (q, q + w + 1, q + w)]
    buf.add("paint", cverts, cuv, accent, ctris)
    if detail:
        return
    n = max(12, int(2 * math.pi * R / 6))
    for j in range(n):                       # columns ring under the cap rim
        a = 2 * math.pi * (j + 0.5) / n
        px, py = cx + (R + overhang * 0.55) * math.cos(a), cy + (R + overhang * 0.55) * math.sin(a)
        lathe(buf, "concrete", px, py, [(0.55, z - 9.0), (0.55, z - 0.7)], wall, segs=10)


def _shade_rgb(c, f):
    return tuple(min(1.0, x * f) for x in c)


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
                        math.atan2(d[1], d[0]), wall, accent, trim, pinnacles=bool(sh.get("pinnacles", True)) and not detail,
                        clock=bool(sh.get("clock", False)) and not detail)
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
        fs = float(sh.get("fins", 0) or 0)
        if fs > 0:
            zf = base + (gh + (pf - 1) * fh if pf > 0 else 0.0)
            ext = np.asarray(b["footprint"], dtype=float)
            for i in range(len(ext)):
                a_, c_ = ext[i], ext[(i + 1) % len(ext)]
                L = float(np.hypot(*(c_ - a_)))
                if L < 3.0:
                    continue
                d_ = (c_ - a_) / L
                nr = np.array([d_[1], -d_[0]])
                if poly.contains(Point(*((a_ + c_) / 2 + nr * 0.3))):
                    nr = -nr
                hd = math.atan2(nr[1], nr[0])
                k = max(2, int(L / fs))
                for j in range(1, k):
                    q = a_ + d_ * (L * j / k) + nr * 0.45
                    box_oriented(buf, "concrete", (q[0], q[1], zf), (0.9, 0.32, top - zf + 0.9), hd, trim, uvscale=2.0)
        if pf > 0:
            zp = base + gh + (pf - 1) * fh
            box_oriented(buf, "glass", (ctr[0], ctr[1], base - 0.3), (Lu + 5, Lv + 5, zp - base + 0.3), heading,
                         _rgb("#6f8796"))
            box_oriented(buf, "concrete", (ctr[0], ctr[1], zp), (Lu + 5.4, Lv + 5.4, 0.8), heading, trim)
    elif kit == "rotunda" and float(sh.get("drum_height", 0) or 0) > 0:
        R = math.sqrt(poly.area / math.pi)
        rib_crown(buf, ctr[0], ctr[1], roof_z, R, sh, accent, trim, detail=detail)
    elif kit == "rotunda":
        R = math.sqrt(poly.area / math.pi)
        folded_cap(buf, ctr[0], ctr[1], roof_z, R, float(sh.get("cap_rise", R * 0.22)), int(sh.get("folds", 24)),
                   float(sh.get("overhang", 4.0)), accent, trim, fold_depth=sh.get("fold_depth"), detail=detail)
    elif kit == "terminal":
        canopy(buf, ctr, u, v, Lu, Lv, roof_z + 0.4, float(sh.get("canopy_overhang", 8.0)),
               float(sh.get("canopy_rise", 3.0)), accent, trim, columns=bool(sh.get("columns", True)))
    elif kit == "civic":
        mid, n, d, L = _front(b, poly, ctr)
        cf = max(1, int(sh.get("column_floors", 2)))
        H = gh + (cf - 1) * fh
        colonnade(buf, mid, n, d, L, base, H, int(sh.get("columns", 0)), wall, trim,
                  pediment=bool(sh.get("pediment", True)))
    elif kit == "stadium":
        stadium(buf, ctr, u, v, Lu, Lv, base, sh, wall, trim, detail)
    elif kit == "gate":
        gate(buf, b, ctr, u, v, base, sh, wall, accent, trim, detail)


# ------------------------------------------------------------------ gate
def hexa(buf, mat, P, col, uvscale=2.0):
    """A six-faced solid from 8 corners: P[0:4] the bottom ring, P[4:8] the top ring, both
    counter-clockwise seen from above. Leaning and tapering blocks are made this way."""
    P = [np.asarray(p, dtype=float) for p in P]
    def q(a, b_, c, d):
        w = float(np.linalg.norm(P[b_] - P[a])) or 1.0
        h = float(np.linalg.norm(P[d] - P[a])) or 1.0
        buf.quad(mat, P[a], P[b_], P[c], P[d], [[0, 0], [w / uvscale, 0], [w / uvscale, h / uvscale], [0, h / uvscale]], col)
    for i in range(4):
        j = (i + 1) % 4
        q(i, j, j + 4, i + 4)
    q(4, 5, 6, 7)
    q(3, 2, 1, 0)


def _ring(ctr, u, v, uu, vv, z):
    return [(*(ctr + u * a + v * c), z) for a, c in zip(uu, vv)]


def gate(buf, b, ctr, u, v, base, sh, wall, accent, trim, detail=0):
    """A campus or estate gate across a road: angular pylons leaning out at the top, a deep beam
    with the name on both faces, a middle pylon on the island between the carriageways, a clock
    on top, security booths and boom barriers."""
    from .geometry import box_oriented
    if u[0] * v[1] - u[1] * v[0] < 0:
        v = -v                      # keep u, v, up right-handed so every ring winds the same way
    span = float(sh.get("span", 14.0))
    H = float(sh.get("height", 10.0))
    lean = float(sh.get("lean", 1.4))
    pw, dep = 2.6, 3.0
    S = span + 3.0                          # the clear opening: the road and a little of each kerb
    hd = math.atan2(u[1], u[0])
    z0 = base - 0.3
    beam_lo, beam_hi = H - 3.0, H
    for side in (-1, 1):
        # outer pylon: a tapering block whose top leans outwards, taller than the beam
        a0, a1 = S / 2, S / 2 + pw
        bot_u = [a0, a1, a1, a0]
        top_u = [a0 + lean, a1 + lean * 1.1, a1 + lean * 1.1, a0 + lean]
        vv = [-dep / 2, -dep / 2, dep / 2, dep / 2]
        if side < 0:   # mirrored, and reordered so the ring stays counter-clockwise
            bot_u = [-a1, -a0, -a0, -a1]
            top_u = [-(a1 + lean * 1.1), -(a0 + lean), -(a0 + lean), -(a1 + lean * 1.1)]
        top_z = H + 2.6
        P = _ring(ctr, u, v, bot_u, vv, z0) + _ring(ctr, u, v, top_u, vv, top_z)
        hexa(buf, "concrete", P, wall)
        # a slanted cap: the top of the pylon cut at an angle, in the accent colour
        cu = [x + (0.0) for x in top_u]
        hi = [top_z, top_z + 1.6] if side > 0 else [top_z + 1.6, top_z]
        Pc = _ring(ctr, u, v, cu, [x * 1.04 for x in vv], top_z) + \
            [(*(ctr + u * cu[0] + v * vv[0] * 1.04), hi[0]), (*(ctr + u * cu[1] + v * vv[1] * 1.04), hi[1]),
             (*(ctr + u * cu[2] + v * vv[2] * 1.04), hi[1]), (*(ctr + u * cu[3] + v * vv[3] * 1.04), hi[0])]
        hexa(buf, "paint", Pc, accent)
        # a groove up the face of each pylon, leaning with it
        for f in (-1, 1):
            g0 = (a0 + a1) / 2 * side
            g1 = g0 + side * lean * 1.05
            ff = f * (dep / 2 + 0.03)
            ring_b = _ring(ctr, u, v, [g0 - 0.18, g0 + 0.18, g0 + 0.18, g0 - 0.18], [ff - 0.03, ff - 0.03, ff + 0.03, ff + 0.03], z0 + 1.0)
            ring_t = _ring(ctr, u, v, [g1 - 0.18, g1 + 0.18, g1 + 0.18, g1 - 0.18], [ff - 0.03, ff - 0.03, ff + 0.03, ff + 0.03], top_z - 0.6)
            hexa(buf, "paint", ring_b + ring_t, trim)
    # the beam across the road
    Lb = S + 2 * pw + 0.8
    box_oriented(buf, "concrete", (ctr[0], ctr[1], beam_lo), (Lb, dep * 0.8, beam_hi - beam_lo), hd, wall)
    box_oriented(buf, "paint", (ctr[0], ctr[1], beam_lo - 0.25), (Lb + 0.2, dep * 0.8 + 0.2, 0.25), hd, trim)
    sign = (b["landmark"].get("sign_mat"))
    if sign:
        for f in (-1, 1):
            n = v * f
            p = ctr + n * (dep * 0.4 + 0.03)
            za, zb = beam_lo + 0.35, beam_hi - 0.35
            # between the pylons' inner faces, which lean outwards as they rise
            w2 = S / 2 + lean * (za - z0) / (H + 2.6 - z0) - 0.35
            pa = p + u * w2 * f      # left edge as seen from in front of this face
            pb = p - u * w2 * f
            buf.quad(sign, (*pa, za), (*pb, za), (*pb, zb), (*pa, zb), [[0, 0], [1, 0], [1, 1], [0, 1]], np.ones(4, np.float32))
    # the middle pylon on the island between the carriageways
    if sh.get("island", True) and span >= 9:
        box_oriented(buf, "concrete", (ctr[0], ctr[1], z0 + 0.3), (1.8, 12.0, 0.22), hd, trim)   # kerbed island
        P = _ring(ctr, u, v, [-0.9, 0.9, 0.9, -0.9], [-1.1, -1.1, 1.1, 1.1], z0) + \
            _ring(ctr, u, v, [-0.7, 0.7, 0.7, -0.7], [-0.9, -0.9, 0.9, 0.9], beam_lo)
        hexa(buf, "concrete", P, wall)
    # a clock on top of the beam, its face on both sides
    if sh.get("clock", True):
        cw, ch = 3.4, 1.5
        box_oriented(buf, "paint", (ctr[0], ctr[1], beam_hi), (cw, 0.7, ch), hd, accent)
        clk = b["landmark"].get("clock_mat")
        if clk:
            for f in (-1, 1):
                p = ctr + v * f * 0.37
                pa, pb = p + u * (cw / 2 - 0.15) * f, p - u * (cw / 2 - 0.15) * f
                buf.quad(clk, (*pa, beam_hi + 0.15), (*pb, beam_hi + 0.15), (*pb, beam_hi + ch - 0.15),
                         (*pa, beam_hi + ch - 0.15), [[0, 0], [1, 0], [1, 1], [0, 1]], np.ones(4, np.float32))
    if detail:
        return
    # security booths just inside the gate, beside the road
    nb = int(sh.get("booths", 2))
    ins = -np.asarray(sh["out"], dtype=float) if sh.get("out") else v
    for k, side in enumerate((1, -1)[:nb]):
        p = ctr + u * side * (S / 2 + pw + 2.6) + ins * 5.0
        box_oriented(buf, "concrete", (p[0], p[1], z0), (3.0, 2.6, 1.3), hd, wall)
        box_oriented(buf, "glass", (p[0], p[1], z0 + 1.3), (2.9, 2.5, 1.2), hd, np.array([0.35, 0.42, 0.45, 1.0], np.float32))
        box_oriented(buf, "concrete", (p[0], p[1], z0 + 2.5), (3.6, 3.2, 0.3), hd, trim)
    # boom barriers, one per carriageway, red and white
    if sh.get("barriers", True):
        red, white = np.array([0.72, 0.08, 0.06, 1.0], np.float32), np.array([0.92, 0.92, 0.9, 1.0], np.float32)
        half = S / 2 - (1.0 if span >= 9 else 0.0)
        for side in (-1, 1):
            post = ctr + u * side * (S / 2 - 0.4) + v * 2.2 * side
            box_oriented(buf, "paint", (post[0], post[1], z0 + 0.3), (0.35, 0.35, 0.95), hd, white)
            n_seg = max(3, int(half / 0.7))
            for j in range(n_seg):
                t0 = 0.3 + (half - 0.5) * j / n_seg
                t1 = 0.3 + (half - 0.5) * (j + 1) / n_seg
                p = post - u * side * (t0 + t1) / 2
                box_oriented(buf, "paint", (p[0], p[1], z0 + 1.15), (t1 - t0, 0.1, 0.1), hd, red if j % 2 == 0 else white)


# ------------------------------------------------------------------ stadium
def _sq(a, A, B, p=2.6):
    """Point on a superellipse (a rounded rectangle) with semi-axes A, B at angle a."""
    c, s_ = math.cos(a), math.sin(a)
    return (A * math.copysign(abs(c) ** (2 / p), c), B * math.copysign(abs(s_) ** (2 / p), s_))


def stadium(buf, ctr, u, v, Lu, Lv, base, sh, wall, trim, detail=0):
    from .geometry import box_oriented
    A, B = Lu / 2, Lv / 2
    D = float(sh.get("stand_depth", min(28.0, B * 0.32)))
    H = float(sh.get("stand_height", 20.0))
    Ai, Bi = A - D, B - D
    segs = 160 if not detail else 48
    rows = 18 if not detail else 1
    cols = [_rgb(c) for c in sh.get("seat_colors", ["#1f7a3a", "#e6e6df"])]
    heading = math.atan2(u[1], u[0])

    def P(a, k, z):
        x, y = _sq(a, Ai + k * D, Bi + k * D)
        q = ctr + u * x + v * y
        return (float(q[0]), float(q[1]), z)

    z_in = base + 2.2
    # stepped seating bowl, split into coloured sectors
    nsec = 16
    per = segs // nsec
    for sct in range(nsec):
        col = cols[sct % len(cols)]
        verts, uv, tris = [], [], []
        prof = []
        for r in range(rows):
            k0, k1 = r / rows, (r + 1) / rows
            z0 = z_in + (H - 2.2) * k0
            z1 = z_in + (H - 2.2) * k1
            prof += [(k0, z0), (k0, z1)] if rows > 1 else [(k0, z0)]
            if r == rows - 1:
                prof.append((k1, z1))
        w = per + 1
        for i in range(w):
            a = 2 * math.pi * (sct * per + i) / segs
            for k, z in prof:
                verts.append(P(a, k, z))
                uv.append((i * 0.8, (k * D + z) * 0.8))
        n = len(prof)
        for i in range(per):
            for j in range(n - 1):
                p0 = i * n + j
                tris += [(p0, p0 + n, p0 + n + 1), (p0, p0 + n + 1, p0 + 1)]
        buf.add("paint", verts, uv, col, tris)
        # aisle stairs between sectors
        if not detail:
            a = 2 * math.pi * (sct * per) / segs
            q0, q1 = P(a, 0.0, z_in), P(a, 1.0, base + H)
            mid = ((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2)
            ang = math.atan2(q1[1] - q0[1], q1[0] - q0[0])
            L = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
            for t in range(rows):
                f = (t + 0.5) / rows
                box_oriented(buf, "concrete", (q0[0] + (q1[0] - q0[0]) * f, q0[1] + (q1[1] - q0[1]) * f,
                                              z_in + (H - 2.2) * (t / rows)), (L / rows, 1.3, (H - 2.2) / rows + 0.05),
                             ang, trim)

    def ring(k, z0, z1, mat, col, out=True):
        verts, uv, tris = [], [], []
        for i in range(segs + 1):
            a = 2 * math.pi * i / segs
            verts += [P(a, k, z0), P(a, k, z1)]
            uv += [(i * 1.5, z0 / 3), (i * 1.5, z1 / 3)]
        for i in range(segs):
            p0 = 2 * i
            t = [(p0, p0 + 2, p0 + 3), (p0, p0 + 3, p0 + 1)]
            tris += t if out else [(a_, c_, b_) for a_, b_, c_ in t]
        buf.add(mat, verts, uv, col, tris)

    # pitch wall, then the outer facade: solid bands with two open concourse levels between,
    # their dark recesses set back under the stands, and a parapet on top
    ring(0.0, base - 0.2, z_in + 0.9, "concrete", trim, out=False)
    bands = [(base - 0.3, base + 4.2), (base + H * 0.42, base + H * 0.6), (base + H * 0.78, base + H + 1.4)]
    gaps = [(base + 4.2, base + H * 0.42), (base + H * 0.6, base + H * 0.78)]
    for z0, z1 in bands:
        ring(1.0, z0, z1, "plaster", wall, out=True)
    dark = _rgb("#2b2a28")
    for z0, z1 in gaps:
        ring(0.97, z0, z1, "concrete", dark, out=True)
        if not detail:       # balustrade along each open level
            ring(1.004, z0, z0 + 1.05, "concrete", trim, out=True)
    ring(1.0, base + H, base + H + 1.4, "concrete", wall, out=False)
    if not detail:
        nf = int(2 * math.pi * (A + B) / 2 / 7.5)
        for i in range(nf):                     # concrete fins round the outside
            a = 2 * math.pi * (i + 0.5) / nf
            q, q2 = P(a, 1.0, 0), P(a, 1.02, 0)
            na = math.atan2(q2[1] - q[1], q2[0] - q[0])
            box_oriented(buf, "concrete", (q[0] + math.cos(na) * 0.5, q[1] + math.sin(na) * 0.5, base - 0.3),
                         (1.0, 0.7, H + 1.6), na, trim)
        for i in range(4):                      # entrance gates, one per side
            a = i * math.pi / 2
            q, q2 = P(a, 1.0, 0), P(a, 1.02, 0)
            na = math.atan2(q2[1] - q[1], q2[0] - q[0])
            box_oriented(buf, "glass", (q[0] + math.cos(na) * 0.12, q[1] + math.sin(na) * 0.12, base), (0.2, 9.0, 4.5),
                         na, _rgb("#2a3138"))
            box_oriented(buf, "concrete", (q[0] + math.cos(na) * 1.4, q[1] + math.sin(na) * 1.4, base + 4.8),
                         (2.8, 12.0, 0.6), na, trim)

    # the ground inside: track, then grass pitch with white lines
    tc = _rgb(sh.get("track_color", "#a4553f"))
    Ti, Bt = max(Ai - 1.0, 10.0), max(Bi - 1.0, 8.0)
    track = bool(sh.get("track", True))

    def disc(mat, A_, B_, z, col, n=96):
        verts = [(float(ctr[0]), float(ctr[1]), z)]
        uv = [(0.0, 0.0)]
        for i in range(n):
            x, y = _sq(2 * math.pi * i / n, A_, B_, p=2.2)
            q = ctr + u * x + v * y
            verts.append((float(q[0]), float(q[1]), z))
            uv.append((x / 4, y / 4))
        tris = [(0, i + 1, (i + 1) % n + 1) for i in range(n)]
        buf.add(mat, verts, uv, col, tris)

    disc("paint" if track else "grass", Ti, Bt, base + 0.05, tc if track else _rgb("#4f7a35"))
    pl, pw = min(105.0, (Ti - (9 if track else 2)) * 2), min(68.0, (Bt - (9 if track else 2)) * 2)
    box_oriented(buf, "grass", (ctr[0], ctr[1], base), (pl + 6, pw + 6, 0.1), heading, _rgb("#4b7f33"))
    if not detail:
        white = _rgb("#f2f2ee")
        for sv in (-pw / 2, pw / 2):
            p_ = ctr + v * sv
            box_oriented(buf, "paint", (p_[0], p_[1], base + 0.12), (pl, 0.14, 0.02), heading, white)
        for su in (-pl / 2, 0.0, pl / 2):
            p_ = ctr + u * su
            box_oriented(buf, "paint", (p_[0], p_[1], base + 0.12), (0.14, pw, 0.02), heading, white)
        for su in (-1, 1):                      # penalty boxes and goals
            for (dep, wid) in ((16.5, 40.3), (5.5, 18.3)):
                p_ = ctr + u * su * (pl / 2 - dep)
                box_oriented(buf, "paint", (p_[0], p_[1], base + 0.12), (0.14, wid, 0.02), heading, white)
                for sv in (-wid / 2, wid / 2):
                    p2 = ctr + u * su * (pl / 2 - dep / 2) + v * sv
                    box_oriented(buf, "paint", (p2[0], p2[1], base + 0.12), (dep, 0.14, 0.02), heading, white)
            g = ctr + u * su * (pl / 2 + 0.06)
            for sv in (-3.66, 3.66):            # goal: two posts and a crossbar, net frame behind
                p2 = g + v * sv
                box_oriented(buf, "frame", (p2[0], p2[1], base), (0.12, 0.12, 2.44), heading, white)
                b2 = g + u * su * 1.8 + v * sv
                box_oriented(buf, "frame", (b2[0], b2[1], base), (0.05, 0.05, 1.2), heading, white)
            box_oriented(buf, "frame", (g[0], g[1], base + 2.32), (0.12, 7.44, 0.12), heading, white)
            gb = g + u * su * 1.8
            box_oriented(buf, "frame", (gb[0], gb[1], base), (0.05, 7.32, 0.05), heading, white)
        lathe(buf, "paint", ctr[0], ctr[1], [(9.15, base + 0.13), (9.0, base + 0.13)], white, segs=48)
        if track:
            for ln in range(1, 8):              # lane lines
                f = ln * 1.22
                verts, uv, tris = [], [], []
                n = 96
                for i in range(n + 1):
                    x, y = _sq(2 * math.pi * i / n, Ti - f, Bt - f, p=2.2)
                    x2, y2 = _sq(2 * math.pi * i / n, Ti - f - 0.06, Bt - f - 0.06, p=2.2)
                    for xx, yy in ((x, y), (x2, y2)):
                        q = ctr + u * xx + v * yy
                        verts.append((float(q[0]), float(q[1]), base + 0.09))
                        uv.append((0, 0))
                for i in range(n):
                    p0 = 2 * i
                    tris += [(p0, p0 + 3, p0 + 2), (p0, p0 + 1, p0 + 3)]
                buf.add("paint", verts, uv, white, tris)

    # cantilever roof over the main stand (and the opposite one)
    roof = sh.get("roof", "main")
    sides = {"main": (-1,), "both": (-1, 1)}.get(roof, ())
    for sd in sides:
        a0, a1 = (math.pi * 1.22, math.pi * 1.78) if sd < 0 else (math.pi * 0.22, math.pi * 0.78)
        n = 24
        verts, uv, tris = [], [], []
        for i in range(n + 1):
            a = a0 + (a1 - a0) * i / n
            for k, z in ((1.02, base + H + 6.5), (0.25, base + H + 4.0)):
                verts.append(P(a, k, z))
                uv.append((i, k * 4))
        for i in range(n):
            p0 = 2 * i
            tris += [(p0, p0 + 2, p0 + 3), (p0, p0 + 3, p0 + 1)]
        buf.add("zinc_galv", verts, uv, _rgb("#b9bcbf"), tris)
        buf.add("paint", verts, uv, _rgb("#d9d9d4"), [(a_, c_, b_) for a_, b_, c_ in tris])
        for i in range(0, n + 1, 3):            # columns at the back and raking ties
            a = a0 + (a1 - a0) * i / n
            q = P(a, 1.03, 0)
            lathe(buf, "frame", q[0], q[1], [(0.45, base), (0.35, base + H + 6.6)], _rgb("#8f949a"), segs=8)
            if not detail:
                q2 = P(a, 0.55, base + H + 5.2)
                ang = math.atan2(q2[1] - q[1], q2[0] - q[0])
                Lr = math.hypot(q2[0] - q[0], q2[1] - q[1])
                box_oriented(buf, "frame", ((q[0] + q2[0]) / 2, (q[1] + q2[1]) / 2, base + H + 6.0), (Lr, 0.3, 0.5),
                             ang, _rgb("#8f949a"))

    # floodlight masts on the corners, heads aimed at the pitch (lit at night)
    nfl = max(0, min(4, int(sh.get("floodlights", 4))))
    mh = max(H + 22.0, 40.0)
    for i in range(nfl):
        a = math.pi / 4 + i * math.pi / 2
        q = P(a, 1.0, 0)
        o = np.array([q[0], q[1]]) - ctr
        o = o / max(np.hypot(*o), 1e-6)
        mx, my = q[0] + o[0] * 6, q[1] + o[1] * 6
        lathe(buf, "frame", mx, my, [(1.3, base), (0.9, base + mh * 0.5), (0.55, base + mh)], _rgb("#9aa0a6"),
              segs=4 if detail else 6)
        ang = math.atan2(-o[1], -o[0])
        box_oriented(buf, "frame", (mx, my, base + mh), (1.2, 10.0, 6.0), ang, _rgb("#6e7378"))
        hx, hy = mx - o[0] * 0.62, my - o[1] * 0.62
        box_oriented(buf, "glass_lit_cool", (hx, hy, base + mh + 0.4), (0.05, 9.2, 5.2), ang, _rgb("#e8eef2"))
    if sh.get("scoreboard", True) and not detail:
        q = P(0.0, 1.0, 0)
        o = np.array([q[0], q[1]]) - ctr
        o = o / max(np.hypot(*o), 1e-6)
        ang = math.atan2(-o[1], -o[0])
        sx, sy = q[0] + o[0] * 4.0, q[1] + o[1] * 4.0       # on legs just outside the back wall
        for off in (-6.0, 6.0):
            lx, ly = sx - o[1] * off, sy + o[0] * off
            box_oriented(buf, "frame", (lx, ly, base), (0.8, 0.8, H + 6.0), ang, _rgb("#55595e"))
        box_oriented(buf, "frame", (sx, sy, base + H + 5.0), (1.0, 18.0, 7.0), ang, _rgb("#202326"))
        f = np.array([math.cos(ang), math.sin(ang)])
        box_oriented(buf, "glass_lit_cool", (sx + f[0] * 0.52, sy + f[1] * 0.52, base + H + 5.4), (0.04, 17.0, 6.2), ang,
                     _rgb("#1d3346"))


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
