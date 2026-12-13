"""Pick preview camera views for a built area: one overview, one market aerial and a few street-level shots."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree


def _terrain(layout):
    g = layout["terrain_grid"]
    z = np.asarray(g["z"], dtype=float)
    x0, y0, st = g["x0"], g["y0"], g["step"]

    def at(x, y):
        fx = np.clip((x - x0) / st, 0, z.shape[1] - 1.001)
        fy = np.clip((y - y0) / st, 0, z.shape[0] - 1.001)
        i, j = int(fy), int(fx)
        ty, tx = fy - i, fx - j
        return float(z[i, j] * (1 - tx) * (1 - ty) + z[i, j + 1] * tx * (1 - ty)
                     + z[i + 1, j] * (1 - tx) * ty + z[i + 1, j + 1] * tx * ty)
    return at


def pick_views(layout: dict, n_street: int = 3) -> list[dict]:
    x0, y0, x1, y1 = layout["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = max(x1 - x0, y1 - y0)
    zat = _terrain(layout)
    views = [{"name": "overview", "loc": [cx - 0.5 * R, cy - 0.7 * R, 0.5 * R], "look_at": [cx, cy + 0.05 * R, 0], "lens": 32}]

    stalls = [Point(p["x"], p["y"]) for k in ("stall", "parasol") for p in layout["props"].get(k, [])]
    if stalls:
        tree = STRtree(stalls)
        counts = [len(tree.query(s.buffer(40))) for s in stalls]
        best = stalls[int(np.argmax(counts))]
        bx, by = best.x, best.y
    else:
        bx, by = cx, cy
    # lift the camera above any tower between it and the market, so it never starts inside one
    cam = (bx - 90, by - 110)
    sight = LineString([cam, (bx, by)])
    z_cam = 75 + zat(bx, by)
    from shapely.geometry import Polygon
    for b in layout["buildings"]:
        poly = Polygon(b["footprint"])
        dcam = poly.distance(Point(cam))
        if poly.distance(sight) > 12 or dcam > 120:
            continue
        top = b["base_z"] + (b.get("height") or 3.6 + 3.0 * (max(1, b["floors"]) - 1))
        # the sight line drops from the camera to the market; keep it 15 m over each roof
        frac = 1.0 - min(1.0, dcam / sight.length)
        need = zat(bx, by) + (top + 15 - zat(bx, by)) / max(frac, 0.05)
        if frac > 0.05:
            z_cam = max(z_cam, need if dcam < 30 else min(need, 160))
    views.append({"name": "market_aerial", "loc": [cam[0], cam[1], min(z_cam, 180)],
                  "look_at": [bx, by, zat(bx, by)], "lens": 30})

    # street level: busy shop streets first, spread apart
    lines = []
    for r in layout["road_lines"]:
        if r["class"] not in ("primary", "secondary", "tertiary", "residential", "unclassified", "living_street"):
            continue
        ln = LineString(r["coords"])
        if ln.length < 70:
            continue
        busy = len(tree.query(ln.buffer(14))) if stalls else 0
        lines.append((busy, ln, r))
    lines.sort(key=lambda t: -t[0])
    chosen = []
    for busy, ln, r in lines:
        mid = ln.interpolate(0.5, normalized=True)
        if any(mid.distance(c) < 150 for c in chosen):
            continue
        chosen.append(mid)
        d = min(ln.length * 0.3, 25)
        p = ln.interpolate(d)
        q = ln.interpolate(min(d + 45, ln.length))
        h = math.atan2(q.y - p.y, q.x - p.x)
        off = r["width"] * 0.2
        ex, ey = p.x - math.sin(h) * off, p.y + math.cos(h) * off
        views.append({"name": f"street_{len(chosen)}", "street": r.get("name"),
                      "loc": [ex, ey, zat(ex, ey) + 1.7],
                      "look_at": [q.x, q.y, zat(q.x, q.y) + 4.5], "lens": 22})
        if len(chosen) >= n_street:
            break
    # recipe buildings: look at the main front from across the street
    from shapely.geometry import Polygon
    k = 0
    for b in layout["buildings"]:
        if not b.get("recipe") or k >= 3:
            continue
        ext = np.asarray(b["footprint"])
        best, bi = 0.0, None
        want = b["recipe"].get("front")
        if isinstance(want, (int, float)):
            # the photographed side, the same edge the geometry treats as the main front
            ccw = Polygon(ext).exterior.is_ccw
            score = None
            for i in range(len(ext)):
                a, c = ext[i], ext[(i + 1) % len(ext)]
                L = float(np.hypot(*(c - a)))
                if L < 1e-6:
                    continue
                dd = (c - a) / L
                n_out = np.array([dd[1], -dd[0]]) if ccw else np.array([-dd[1], dd[0]])
                diff = abs((math.atan2(n_out[0], n_out[1]) - math.radians(want) + math.pi) % (2 * math.pi) - math.pi)
                sc = diff - 0.02 * L
                if score is None or sc < score:
                    score, best, bi = sc, L, i
        else:
            for i, f in enumerate(b.get("fronts", [])):
                a, c = ext[i], ext[(i + 1) % len(ext)]
                L = float(np.hypot(*(c - a)))
                if f and L > best:
                    best, bi = L, i
        if bi is None:
            continue
        a, c = ext[bi], ext[(bi + 1) % len(ext)]
        mid = (a + c) / 2
        d = (c - a) / best
        nrm = np.array([d[1], -d[0]])
        poly = Polygon(ext)
        if poly.contains(Point(*(mid + nrm * 0.5))):
            nrm = -nrm
        H = b["style"].get("ground_height", 3.6) + (b["floors"] - 1) * b["style"].get("floor_height", 3.0)
        dist = min(max(best * 0.55, 14, H * 0.5), 40)
        e = mid + nrm * dist + d * dist * 0.35
        fx0, fy0, fx1, fy1 = layout["frame"]
        if not (fx0 + 5 < e[0] < fx1 - 5 and fy0 + 5 < e[1] < fy1 - 5):
            continue  # camera would stand outside the built area
        zg = zat(*mid)
        k += 1
        views.append({"name": f"recipe_{k}", "building": b["id"], "loc": [float(e[0]), float(e[1]), zg + 1.7],
                      "look_at": [float(mid[0]), float(mid[1]), zg + min(H * 0.45, 10.0)], "lens": 20})
    # landmarks: the whole building from across its main street, high enough to see the roof kit
    k = 0
    import shapely

    fps = [Polygon(np.asarray(bb["footprint"])) for bb in layout["buildings"]]
    hts = [bb["style"].get("ground_height", 3.6) + (bb["floors"] - 1) * bb["style"].get("floor_height", 3.0)
           for bb in layout["buildings"]]
    ids = [bb["id"] for bb in layout["buildings"]]
    btree = shapely.STRtree(fps)
    for b in layout["buildings"]:
        lm = b.get("landmark")
        if not lm or k >= 4:
            continue
        ext = np.asarray(b["footprint"])
        poly = Polygon(ext)
        best, bi = 0.0, None
        fr = b.get("fronts", [])
        for i in range(len(ext)):
            a, c = ext[i], ext[(i + 1) % len(ext)]
            L = float(np.hypot(*(c - a))) * (2.0 if i < len(fr) and fr[i] else 1.0)
            if L > best:
                best, bi = L, i
        if bi is None:
            continue
        a, c = ext[bi], ext[(bi + 1) % len(ext)]
        L = float(np.hypot(*(c - a)))
        d = (c - a) / L
        nrm = np.array([d[1], -d[0]])
        mid = (a + c) / 2
        if poly.contains(Point(*(mid + nrm * 0.5))):
            nrm = -nrm
        H = b["style"].get("ground_height", 3.6) + (b["floors"] - 1) * b["style"].get("floor_height", 3.0)
        sh = lm.get("shape") or {}
        Hbody = H
        if sh.get("kit") == "mosque":
            H = max(H, float(sh.get("minaret_height", H + 14)))
        elif sh.get("kit") == "tower":
            H = H + float(sh.get("mast_height", 10.0)) * 0.6
        elif sh.get("kit") == "church":
            H = H + float(sh.get("tower_height", 12.0)) + float(sh.get("spire_height", 14.0))
        size = max(math.sqrt(poly.area), H * (1.0 if H > 40 else 0.8))
        ctr = np.asarray(poly.centroid.coords[0])
        zg = zat(*ctr)
        fx0, fy0, fx1, fy1 = layout["frame"]
        # try camera spots all round; keep one that sees the building past its neighbours,
        # favouring the main front and a three-quarter angle
        best_e, best_s = None, -1e9
        base_ang = math.atan2(nrm[1], nrm[0])
        for dist in (min(max(size * 1.3, 30), 160), min(max(size * 1.8, 40), 200), min(max(size * 0.9, 24), 120)):
            for j in range(24):
                ang = base_ang + j * math.pi / 12
                dvec = np.array([math.cos(ang), math.sin(ang)])
                e = ctr + dvec * dist
                if not (fx0 + 5 < e[0] < fx1 - 5 and fy0 + 5 < e[1] < fy1 - 5):
                    continue
                cz = max(6.0, min(H * 0.35, 45.0))
                ept = Point(*e)
                if any(hts[i] > cz - 1 and fps[i].buffer(2.0).contains(ept) for i in btree.query(ept.buffer(2.0))):
                    continue
                sight = LineString([e, ctr])
                hidden = 0.0
                for i in btree.query(sight):
                    if ids[i] == b["id"] or not fps[i].intersects(sight):
                        continue
                    # how high a neighbour would have to be to hide the building's middle
                    t = Point(*e).distance(fps[i]) / dist
                    need = cz + (H * 0.5 - cz) * t
                    if hts[i] > need:
                        hidden += hts[i] - need
                score = -hidden * 3 + math.cos(j * math.pi / 12 - 0.45) * 10 - abs(dist - size * 1.3) * 0.05
                if score > best_s:
                    best_s, best_e = score, e
        if best_e is None:
            continue
        e = best_e
        k += 1
        views.append({"name": f"landmark_{k}", "building": b["id"], "landmark": lm.get("name"),
                      "loc": [float(e[0]), float(e[1]), zg + max(6.0, min(H * 0.35, 45.0))],
                      "look_at": [float(ctr[0]), float(ctr[1]), zg + (Hbody * 0.9 if sh.get("kit") == "church" else H * (0.55 if H > 40 else 0.5))], "lens": 24})
    return views
