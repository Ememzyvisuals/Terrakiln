"""The ground round an entrance gate, so a gate reads as a place you turn into rather than a frame
standing in the middle of a street.

A gate template's shape block may carry a "precinct" block (all optional):

    inside        metres of campus drive drawn beyond the gate (default 110)
    outside       metres of approach drawn in front of it (default 40)
    half          metres from the drive's centre to the edge of the grounds each side (default 45)
    lane          width of each carriageway, metres (default 7.5)
    fence_color   the boundary railing (default a brown steel palisade)
    gate_color    the sliding gates, folded open (default white)
    board_text    lettering on the welcome board in front of the gate
    campus_walls  wall colours given to the plain buildings beyond the gate
    campus_trim   their trim colour
    campus_reach  metres beyond the gate in which plain buildings take the campus look

Laying it out clears the street blocks, stalls and adverts off the grounds, takes the pavements
away there, and stores in the gate's landmark block what landmark_shapes draws: a dual
carriageway with a grassed median, lawns with black and white kerbs, a boundary railing that
runs off both sides of the gate, open sliding gates and a welcome board. Palms, lamps, hedges and
trees go into the layout's props so the usual models stand there.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

VEHICLES = ("car", "danfo", "keke", "okada", "taxi", "bus")


def _polys(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def _ring(p):
    return {"exterior": np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist(),
            "holes": [np.round(np.asarray(h.coords)[:-1], 3).tolist() for h in p.interiors]}


def lay_out(layout: dict, b: dict, q, out, across, tz, pack_props: dict | None = None, log=print) -> dict:
    """Fit the grounds round gate building `b` (centre q, `out` pointing to the outside, `across`
    along the opening). Edits the layout in place and returns the geometry to draw."""
    lm = b["landmark"]
    sh = lm["shape"]
    pr = dict(sh.get("precinct") or {})
    inside = float(pr.get("inside", 110.0))
    outside = float(pr.get("outside", 40.0))
    half = float(pr.get("half", 45.0))
    lane = float(pr.get("lane", 7.5))
    iw = float(sh.get("island_width", 8.4))
    cw = iw / 2 + lane                       # centre line to the outer kerb of each carriageway
    q = np.asarray(q, float)
    ins = -np.asarray(out, float)
    ac = np.asarray(across, float)

    def P(al, x):
        return q + ins * al + ac * x

    def rect(a0, a1, x0, x1):
        return Polygon([P(a0, x0), P(a0, x1), P(a1, x1), P(a1, x0)])

    R = rect(-outside, inside, -half, half)
    corridor = rect(-outside - 2, inside + 2, -cw, cw)
    # buildings, pavements and street clutter off the grounds
    blds = layout["buildings"]
    n0 = len(blds)
    blds[:] = [x for x in blds if x.get("landmark") or not R.buffer(2.0).contains(Polygon(x["footprint"]).centroid)]
    cleared = n0 - len(blds)
    for key in ("sidewalks", "walkways"):
        keep = []
        for s in layout.get(key) or []:
            p = Polygon(s["exterior"], s.get("holes") or []).buffer(0)
            rest = p.difference(R).difference(corridor.buffer(0.5))
            keep += [_ring(x) for x in _polys(rest) if x.area > 0.5]
        layout[key] = keep
    # mapped land-use patches (yards, campus) never show through the new drive
    lu = []
    for s in layout.get("landuse") or []:
        p = Polygon(s["exterior"], s.get("holes") or []).buffer(0)
        if not p.intersects(corridor):
            lu.append(s)
            continue
        for x in _polys(p.difference(corridor.buffer(0.3))):
            if x.area > 1.0:
                lu.append({**{k: v for k, v in s.items() if k not in ("exterior", "holes")}, **_ring(x)})
    layout["landuse"] = lu
    props = layout.get("props") or {}
    zone = R.buffer(3.0)
    for k, items in props.items():
        if not isinstance(items, list):
            continue
        if k in VEHICLES:
            items[:] = [it for it in items if it.get("precinct") is None and not (
                zone.contains(Point(it["x"], it["y"])) and not corridor.buffer(-1.5).contains(Point(it["x"], it["y"])))]
        else:
            items[:] = [it for it in items if it.get("precinct") is None and not zone.contains(Point(it["x"], it["y"]))]
    # keep the lane clear round the spot where the inside view stands
    cam = Point(*(np.asarray(q, float) + ins * 70 - ac * (iw / 2 + lane / 2)))
    for k in VEHICLES:
        if isinstance(props.get(k), list):
            props[k] = [it for it in props[k] if cam.distance(Point(it["x"], it["y"])) > 10.0]
    for k in ("billboard",):
        if k in props:
            props[k] = [it for it in props[k] if not R.buffer(25.0).contains(Point(it["x"], it["y"]))]
    # old fences of the layout that cross the grounds
    layout["fences"] = [f for f in layout.get("fences") or [] if not LineString(f["coords"]).intersects(R)]

    roads = unary_union([Polygon(r["exterior"], r.get("holes") or []).buffer(0) for r in layout.get("roads") or []])
    side_roads = roads.difference(corridor.buffer(3.0)).intersection(R)
    side_roads = unary_union([p for p in _polys(side_roads.buffer(-0.5).buffer(0.5)) if p.area > 25])
    lawn = R.difference(corridor.buffer(0.25))
    if not side_roads.is_empty:
        lawn = lawn.difference(side_roads.buffer(0.3))
    # buildings that stay (named halls and the like) keep a paved apron round them
    occ = unary_union([Polygon(x["footprint"]).buffer(0) for x in blds
                       if not (x.get("landmark") or {}).get("structure") and Polygon(x["footprint"]).intersects(R.buffer(4))])
    if not occ.is_empty:
        lawn = lawn.difference(occ.buffer(2.5))
    # the grassed median: wide from the approach up to and under the gate (the pylon stands on it),
    # then a narrow strip with a clipped hedge down the campus road, as in the photos of the gate
    il = float(sh.get("island_length", 22.0))
    narrow_at = float(pr.get("median_narrow_at", 30.0))
    nm = float(pr.get("median_narrow", 2.2)) / 2
    median = unary_union([rect(-outside + 1.5, narrow_at, -iw / 2, iw / 2),
                          rect(narrow_at - 0.5, inside - 6.0, -nm, nm)])
    # the boundary railing: off both sides of the gate, along the gate's line, broken by side roads
    post_out = max(float(sh.get("span", 14.0)) + 3.0, float(sh.get("min_opening", 20.0))) / 2 + 4.4
    fence = []
    for s in (1, -1):
        ln = LineString([P(0.0, s * post_out), P(0.0, s * (half - 0.5))])
        if not side_roads.is_empty:
            ln = ln.difference(side_roads.buffer(1.5))
        if not occ.is_empty:
            ln = ln.difference(occ.buffer(1.0))
        for part in getattr(ln, "geoms", [ln]):
            if part.length > 1.0:
                fence.append(np.round(np.asarray(part.coords), 3).tolist())
    gates = [[P(0.9, s * (post_out + 0.3)).tolist(), P(0.9, s * (post_out + 7.3)).tolist()] for s in (1, -1)]
    # the small CCTV notice on the median before the gate (the photos show no welcome board)
    boards = [{"at": P(-9.0, 1.6).tolist(), "face": list(map(float, -ins)), "w": 1.0, "h": 1.25, "lift": 1.9,
               "mat": f"cctv_{lm['sign_mat'][5:]}"}]
    if pr.get("board_text") and pr.get("welcome_board"):
        boards.append({"at": P(-14.0, cw + 7.0).tolist(), "face": list(map(float, -ins)),
                       "w": 5.0, "h": 2.4, "lift": 1.4, "mat": f"board_{lm['sign_mat'][5:]}"})
    # railings along both edges of the campus road, from the gate inwards
    rail_len = float(pr.get("rail_inside", 3.0))  # the railing stops at the gate; the campus road is open
    for s_ in (1, -1):
        # brown railings hug the road edge on the approach and on into the campus (photos of the gate)
        ln = LineString([P(-outside + 1.0, s_ * (cw + 1.1)), P(rail_len, s_ * (cw + 1.1))])
        if not side_roads.is_empty:
            ln = ln.difference(side_roads.buffer(1.5))
        for part in getattr(ln, "geoms", [ln]):
            if part.length > 1.0:
                fence.append(np.round(np.asarray(part.coords), 3).tolist())

    # palms, lamps, hedges and shade trees on the grounds
    P_ = pack_props or {}
    palms = (P_.get("palm") or {}).get("files") or ["palm_a.glb", "palm_b.glb", "palm_c.glb"]
    trees = (P_.get("tree") or {}).get("files") or ["tree_a.glb", "tree_b.glb", "tree_c.glb"]
    rng = np.random.default_rng(int(abs(q[0] * 13 + q[1] * 7)) % 99991)
    ok = lawn.buffer(-0.8)

    def add(kind, file, p, heading, scale=1.0):
        if not ok.contains(Point(*p)) and kind not in ("streetlight",):
            return
        props.setdefault(kind, []).append({
            "file": file, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2),
            "z": round(float(tz(np.array([p[0]]), np.array([p[1]]))[0]) + 0.15, 2), "heading": round(float(heading), 3),
            "scale": round(float(scale), 3), "id": f"{kind}_gp{len(props.get(kind, []))}", "precinct": True,
            "grounds": True})

    face_in = math.atan2(ins[1], ins[0])
    for s in (1, -1):
        to_road = math.atan2(-ac[1] * s, -ac[0] * s)
        # tall slim royal palms line the campus road both sides, as in the campus photos
        al = 6.0
        while al < inside - 5:
            add("palm", pr.get("drive_palm", "palm_royal.glb"), P(al, s * (cw + 3.0)), rng.uniform(0, 6.28),
                rng.uniform(0.88, 1.02))
            al += 11.0
        # trimmed hedges in short runs along the drive, clumps outside
        al = 4.0
        while al < inside - 4:
            run = rng.uniform(5, 10)
            t = al
            while t < min(al + run, inside - 4):
                add("bush", "bush.glb", P(t, s * (cw + 5.0)), rng.uniform(0, 6.28), rng.uniform(0.8, 1.0))
                t += 1.6
            al += run + rng.uniform(4, 9)
        for al in np.arange(-outside + 4, -3.0, 6.5):
            add("bush", "bush.glb", P(al + rng.uniform(-1, 1), s * (cw + 3.2)), rng.uniform(0, 6.28), rng.uniform(0.9, 1.2))
        # shade trees standing back on the lawns, in two loose rows
        for off in (13.0, 25.0):
            al = rng.uniform(-outside + 4, -outside + 10)
            while al < inside:
                p = P(al + rng.uniform(-2, 2), s * (cw + off + rng.uniform(-2, 2)))
                add("tree", trees[int(rng.integers(len(trees)))], p, rng.uniform(0, 6.28), rng.uniform(0.95, 1.3))
                al += rng.uniform(12, 18)
    # on the median: tall lamp posts, round clipped shrubs on the wide part, a hedge on the narrow part
    def addm(kind, file, p, heading, scale=1.0, lift=0.3):
        props.setdefault(kind, []).append({
            "file": file, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2),
            "z": round(float(tz(np.array([p[0]]), np.array([p[1]]))[0]) + lift, 2), "heading": round(float(heading), 3),
            "scale": round(float(scale), 3), "id": f"{kind}_gm{len(props.get(kind, []))}", "precinct": True,
            "grounds": True})
    k = 0
    for al in np.arange(-outside + 5.0, inside - 8.0, 21.0):
        if abs(al) < il / 2 + 1.0:
            continue
        x = 0.0 if al > narrow_at else (1.9 if k % 2 else -1.9)
        addm("streetlight", "streetlight.glb", P(al, x), math.atan2(ac[1], ac[0]) + (math.pi if k % 2 else 0.0))
        k += 1
    for al in np.arange(-outside + 3.0, narrow_at - 1.0, 4.5):
        if abs(al) < il / 2 + 0.5:
            continue
        for x in (-2.4, 2.4):
            addm("bush", "bush.glb", P(al + rng.uniform(-0.5, 0.5), x), rng.uniform(0, 6.28), rng.uniform(0.85, 1.1))
    for al in np.arange(narrow_at + 1.0, inside - 7.0, 1.1):
        addm("bush", "bush.glb", P(al, 0.0), rng.uniform(0, 6.28), 0.75)

    # the campus look for the plain buildings beyond the gate: cream and yellow walls, red roofs
    walls = pr.get("campus_walls") or ["#e6c35c", "#e9cf7a", "#efe2c0", "#e3c46a"]
    trim = pr.get("campus_trim", "#8a3b2a")
    reach = float(pr.get("campus_reach", 260.0))
    camp = rect(0.0, reach, -reach * 0.7, reach * 0.7)
    nre = 0
    for x in blds:
        if x.get("landmark") or not camp.contains(Polygon(x["footprint"]).centroid):
            continue
        st = x["style"]
        st["wall_color"] = walls[int(st.get("seed", 1)) % len(walls)]
        st["trim_color"] = trim
        st["base_color"] = "#8f7a5c"
        st["ground_floor"] = "residential" if st.get("ground_floor") == "shops" else st.get("ground_floor")
        st["awning"] = "none"
        if st.get("roof") in ("flat", "flat_parapet", "shed_zinc") and x["floors"] <= 5:
            st["roof"] = "hipped_zinc"
        st["roof_color"] = "#9a3a28"
        st["flats"] = False  # campus buildings are not street blocks of flats
        if x["floors"] >= 2:
            st["facade_kind"] = "campus"  # photo walls of real campus blocks
        x["shops"] = 0
        x["shop_names"] = []
        nre += 1

    # ground heights on a 4 m grid, so the lawns and the drive follow the land
    x0, y0, x1, y1 = R.buffer(6.0).bounds
    gx = np.arange(x0, x1 + 4, 4.0)
    gy = np.arange(y0, y1 + 4, 4.0)
    GX, GY = np.meshgrid(gx, gy)
    GZ = tz(GX.ravel(), GY.ravel()).reshape(GX.shape)
    log(f"  precinct: {lm['name']}: cleared {cleared} street blocks, {nre} campus buildings restyled")
    return {"corridor": _ring(corridor), "median": _ring(median), "lawns": [_ring(p) for p in _polys(lawn) if p.area > 6],
            "side_roads": [_ring(p) for p in _polys(side_roads)], "fence": fence, "gates": gates, "boards": boards,
            "ins": ins.tolist(), "ac": ac.tolist(), "q": q.tolist(), "cw": cw, "iw": iw, "inside": inside,
            "outside": outside, "lane": lane,
            "grid": {"x0": float(gx[0]), "y0": float(gy[0]), "step": 4.0, "z": np.round(GZ, 3).tolist()}}


def zgrid(g):
    """A z(x, y) function from the stored grid (bilinear)."""
    Z = np.asarray(g["z"], float)
    x0, y0, st = g["x0"], g["y0"], g["step"]

    def f(x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        fx = np.clip((x - x0) / st, 0, Z.shape[1] - 1.001)
        fy = np.clip((y - y0) / st, 0, Z.shape[0] - 1.001)
        i, j = fy.astype(int), fx.astype(int)
        ty, tx = fy - i, fx - j
        return (Z[i, j] * (1 - tx) * (1 - ty) + Z[i, j + 1] * tx * (1 - ty) + Z[i + 1, j] * (1 - tx) * ty
                + Z[i + 1, j + 1] * tx * ty)
    return f


# ------------------------------------------------------------------ drawing
def _poly(d):
    return Polygon(d["exterior"], d.get("holes") or []).buffer(0)


def draw(buf, b, sh, detail=0):
    """Draw the stored grounds of a gate (see lay_out)."""
    from .geometry import box_oriented, cap_polygon, rgb
    pr = (b.get("landmark") or {}).get("precinct")
    if not pr or detail:
        return
    zf = zgrid(pr["grid"])
    ins, ac, q = np.asarray(pr["ins"]), np.asarray(pr["ac"]), np.asarray(pr["q"])
    W = np.ones(4, np.float32)
    grass = np.array([0.36, 0.47, 0.22, 1.0], np.float32)
    blk, wht = np.array([0.05, 0.05, 0.05, 1.0], np.float32), np.array([0.9, 0.9, 0.87, 1.0], np.float32)
    kerb_grey = rgb("#a8a397")
    corridor = _poly(pr["corridor"])
    roadish = corridor.union(unary_union([_poly(r) for r in pr.get("side_roads", [])] or [Polygon()]))

    def z1(x, y):
        return float(zf(x, y)[0])

    # the drive: fresh asphalt over the old street, with lane lines
    cap_polygon(buf, "asphalt", corridor, zf, W, uvscale=6.0, zoff=0.07)
    cw, iw, lane = pr["cw"], pr["iw"], pr["lane"]
    hd = math.atan2(ins[1], ins[0])
    for s in (() if pr.get("plain_asphalt", True) else (1, -1)):
        mid_lane = s * (iw / 2 + lane / 2)
        al = -pr["outside"]
        while al < pr["inside"] - 4:
            p = q + ins * (al + 1.5) + ac * mid_lane
            box_oriented(buf, "paint", (p[0], p[1], z1(p[0], p[1]) + 0.07), (3.0, 0.14, 0.012), hd, wht)
            al += 9.0
        for edge in (iw / 2 + 0.35, cw - 0.35):
            p0 = q + ins * (-pr["outside"]) + ac * s * edge
            p1 = q + ins * (pr["inside"]) + ac * s * edge
            m = (p0 + p1) / 2
            L = float(np.hypot(*(p1 - p0)))
            n = max(1, int(L / 10))
            for k in range(n):
                pa = p0 + (p1 - p0) * (k + 0.5) / n
                box_oriented(buf, "paint", (pa[0], pa[1], z1(pa[0], pa[1]) + 0.07), (L / n + 0.02, 0.15, 0.012), hd,
                             np.array([0.92, 0.85, 0.35, 1.0], np.float32) if edge < iw else wht)

    def kerbs(poly, top, always=False):
        """Kerb faces round a raised patch: black and white blocks where it meets the drive or a road,
        a plain concrete lip elsewhere."""
        for ring in [poly.exterior] + list(poly.interiors):
            c = np.asarray(ring.coords)
            for i in range(len(c) - 1):
                a, e = c[i], c[i + 1]
                L = float(np.hypot(*(e - a)))
                if L < 0.05:
                    continue
                d = (e - a) / L
                hdk = math.atan2(d[1], d[0])
                mid = (a + e) / 2
                if always or roadish.buffer(0.7).contains(Point(*mid)):
                    n = max(1, int(round(L / 1.0)))
                    for k in range(n):
                        p = a + d * (k + 0.5) * L / n
                        box_oriented(buf, "paint", (p[0], p[1], z1(p[0], p[1]) - 0.08), (L / n - 0.03, 0.3, top + 0.2),
                                     hdk, blk if k % 2 else wht)
                else:
                    za, zb = z1(*a), z1(*e)
                    buf.quad("concrete", (*a, za - 0.05), (*e, zb - 0.05), (*e, zb + top), (*a, za + top),
                             [[0, 0], [L / 3, 0], [L / 3, 0.07], [0, 0.07]], kerb_grey)

    for d in pr["lawns"]:
        p = _poly(d)
        cap_polygon(buf, "grass", p, zf, grass, uvscale=5.0, zoff=0.17)
        kerbs(p, 0.17)
    med = _poly(pr["median"])
    cap_polygon(buf, "grass", med.buffer(-0.15), zf, grass, uvscale=5.0, zoff=0.3)
    kerbs(med, 0.3, always=True)

    # the boundary railing: a brown dwarf wall, square pillars every 3 m, steel bars between
    fc = rgb((sh.get("precinct") or {}).get("fence_color", "#6b3b2a"))
    iron = np.array([*(fc[:3] * 0.85), 1.0], np.float32)
    for line in pr["fence"]:
        c = np.asarray(line, float)
        for i in range(len(c) - 1):
            a, e = c[i], c[i + 1]
            L = float(np.hypot(*(e - a)))
            if L < 0.3:
                continue
            d = (e - a) / L
            hdk = math.atan2(d[1], d[0])
            m = (a + e) / 2
            zm = z1(*m) + 0.05
            box_oriented(buf, "plaster", (m[0], m[1], zm), (L, 0.36, 0.6), hdk, fc)
            box_oriented(buf, "concrete", (m[0], m[1], zm + 0.6), (L + 0.04, 0.42, 0.06), hdk, fc)
            npil = max(1, int(L / 3.0))
            for k in range(npil + 1):
                p = a + d * L * k / npil
                zp = z1(*p) + 0.05
                box_oriented(buf, "plaster", (p[0], p[1], zp), (0.45, 0.45, 2.55), hdk, fc)
                box_oriented(buf, "concrete", (p[0], p[1], zp + 2.55), (0.55, 0.55, 0.1), hdk, fc)
            for zz in (zm + 1.05, zm + 2.25):
                box_oriented(buf, "iron", (m[0], m[1], zz), (L, 0.05, 0.06), hdk, iron)
            nb = int(L / 0.14)
            for k in range(nb):
                p = a + d * (k + 0.5) * L / nb
                box_oriented(buf, "iron", (p[0], p[1], zm + 0.66), (0.035, 0.035, 1.72), hdk, iron)
    # the sliding gates, pushed open along the railing
    gw = rgb((sh.get("precinct") or {}).get("gate_color", "#e9e9e4"))
    for a, e in pr["gates"]:
        a, e = np.asarray(a, float), np.asarray(e, float)
        L = float(np.hypot(*(e - a)))
        d = (e - a) / L
        hdk = math.atan2(d[1], d[0])
        m = (a + e) / 2
        zm = z1(*m) + 0.1
        for zz in (zm + 0.1, zm + 1.1, zm + 2.1):
            box_oriented(buf, "paint", (m[0], m[1], zz), (L, 0.08, 0.08), hdk, gw)
        for k in range(int(L / 0.16) + 1):
            p = a + d * k * L / int(L / 0.16)
            box_oriented(buf, "paint", (p[0], p[1], zm + 0.1), (0.04, 0.04, 2.08), hdk, gw)
        for p in (a, e):
            box_oriented(buf, "paint", (p[0], p[1], zm), (0.1, 0.1, 2.3), hdk, gw)
    # boards on two posts, facing the road in front of the gate
    for bd in pr["boards"]:
        p = np.asarray(bd["at"], float)
        f = np.asarray(bd["face"], float)
        f = f / (np.hypot(*f) or 1.0)
        t = np.array([-f[1], f[0]])
        w, h, lift = bd["w"], bd["h"], bd["lift"]
        zb = z1(*p) + 0.15
        hdb = math.atan2(t[1], t[0])
        for s in (-1, 1):
            pp = p + t * s * (w / 2 - 0.3)
            box_oriented(buf, "zinc_galv", (pp[0], pp[1], zb), (0.12, 0.12, lift + h), hdb, W)
        box_oriented(buf, "paint", (p[0], p[1], zb + lift), (w + 0.1, 0.08, h + 0.1), hdb, np.array([0.85, 0.85, 0.83, 1.0], np.float32))
        fp = p + f * 0.05
        pa, pb = fp - t * w / 2, fp + t * w / 2
        buf.quad(bd["mat"], (*pa, zb + lift + 0.05), (*pb, zb + lift + 0.05), (*pb, zb + lift + h), (*pa, zb + lift + h),
                 [[0, 0], [1, 0], [1, 1], [0, 1]], W)
