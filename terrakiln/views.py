"""Pick preview camera views for a built area: one overview, one market aerial and a few street-level shots."""
from __future__ import annotations

import math
import re

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree


def _terrain(layout):
    g = layout.get("terrain_grid")
    if not g:   # flat place (open water, no elevation tiles)
        return lambda x, y: 0.0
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


def _structures(layout, zat) -> list[dict]:
    """Bridges, flyovers and railways: "bridge" looks at the longest raised deck from the side,
    "deck" stands on it looking along the road, "rail" stands beside a track at grade."""
    x0, y0, x1, y1 = layout["frame"]
    inner = Polygon([(x0 + 25, y0 + 25), (x1 - 25, y0 + 25), (x1 - 25, y1 - 25), (x0 + 25, y1 - 25)])
    out = []
    decks = []
    for e in layout.get("elevated", []):
        c = np.asarray(e["coords"], float)
        z = np.asarray(e["z"], float)
        up = z > 4.0
        if up.sum() < 2:
            continue
        # how much of the raised part (not its ramps or ground runs) stands inside the place
        raised = sum(LineString(c[i:i + 2]).intersection(inner).length for i in range(len(c) - 1)
                     if up[i] and up[i + 1])
        if raised < 60:
            continue
        decks.append((raised, e, c, z))
    if decks:
        _, e, c, z = max(decks, key=lambda d: d[0])
        line = LineString(c)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        # the highest point of the deck inside the place, well away from its edges
        up = z > 4.0
        ok = np.array([inner.buffer(-40).contains(Point(q)) for q in c]) & up
        if not ok.any():
            ok = np.array([inner.contains(Point(q)) for q in c]) & up
        polys = [Polygon(b_["footprint"]) for b_ in layout["buildings"]]
        tree = STRtree(polys) if polys else None
        hts = [float(b_.get("height") or ((b_.get("style") or {}).get("ground_height", 3.6)
                                           + (max(1, b_.get("floors") or 1) - 1) * (b_.get("style") or {}).get("floor_height", 3.0)
                                           + 3.0)) for b_ in layout["buildings"]]
        zmax = float(np.max(np.where(ok, z, -1e9)))
        best = None
        # look along the deck for a spot with a clear view from the side: no building between the
        # camera and the deck that stands taller than the deck, the camera not inside a building
        for k_ in np.flatnonzero(ok & (z > 0.6 * zmax))[::max(1, int(ok.sum() // 12))]:
            d_ = s[k_]
            a_, b_ = line.interpolate(max(0, d_ - 5)), line.interpolate(min(line.length, d_ + 5))
            tx_, ty_ = b_.x - a_.x, b_.y - a_.y
            tl_ = math.hypot(tx_, ty_) or 1.0
            tx_, ty_ = tx_ / tl_, ty_ / tl_
            p_ = line.interpolate(d_)
            zg_ = zat(p_.x, p_.y)
            deck_h = float(z[k_])
            look = (p_.x + tx_ * 15, p_.y + ty_ * 15)
            for side_ in (1, -1):
                for dist in (70, 55, 90, 120):
                    cam = (p_.x - ty_ * side_ * dist - tx_ * 40, p_.y + tx_ * side_ * dist - ty_ * 40)
                    if not inner.contains(Point(cam)):
                        continue
                    sight = LineString([cam, look])
                    inside = 0 if tree is None else sum(1 for j in tree.query(Point(cam))
                                                        if polys[int(j)].contains(Point(cam)))
                    # how high the camera must stand to see the deck over every building in between
                    need = 18.0
                    lz = deck_h - 3.0
                    for j in ([] if tree is None else tree.query(sight)):
                        j = int(j)
                        if hts[j] <= lz or not polys[j].intersects(sight):
                            continue
                        f_ = min(sight.project(Point(q_)) for q_ in polys[j].intersection(sight).coords) / sight.length \
                            if polys[j].intersection(sight).geom_type == "LineString" else 0.5
                        if f_ >= 0.97:
                            need = 1e9
                            break
                        need = max(need, (hts[j] + 2.0 - lz * f_) / (1 - f_) - deck_h)
                    score = inside * 1000 + need + dist / 50 + (zmax - deck_h) / 5
                    if best is None or score < best[0]:
                        best = (score, cam, p_, zg_ + deck_h, tx_, ty_, d_, need)
        if best is None:
            k = int(np.argmax(np.where(ok, z, -1e9)))
            d = s[k]
            p = line.interpolate(d)
            a_, b_ = line.interpolate(max(0, d - 5)), line.interpolate(min(line.length, d + 5))
            tx, ty = b_.x - a_.x, b_.y - a_.y
            tl = math.hypot(tx, ty) or 1.0
            tx, ty = tx / tl, ty / tl
            zt = zat(p.x, p.y) + float(z[k])
            cx_, cy_ = p.x - ty * 70 - tx * 40, p.y + tx * 70 - ty * 40
            need = 18.0
        else:
            _, (cx_, cy_), p, zt, tx, ty, d, need = best
        out.append({"name": "bridge", "loc": [cx_, cy_, zt + min(max(18.0, need), 80.0)],
                    "look_at": [p.x + tx * 15, p.y + ty * 15, zt - 3], "lens": 24})
        # "deck" stands on the highest point of the deck, looking along it
        k = int(np.argmax(np.where(ok, z, -1e9)))
        d = s[k]
        a_, b_ = line.interpolate(max(0, d - 5)), line.interpolate(min(line.length, d + 5))
        tx, ty = b_.x - a_.x, b_.y - a_.y
        tl = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tl, ty / tl
        nx, ny = -ty, tx
        p = line.interpolate(d)
        zt = zat(p.x, p.y) + float(z[k])
        side = 1.0 if e.get("kind") == "rail" else -1.0
        q = line.interpolate(max(0, d - 40))
        out.append({"name": "deck", "loc": [q.x + nx * side * 2.0, q.y + ny * side * 2.0, zat(q.x, q.y) + float(np.interp(max(0, d - 40), s, z)) + 2.0],
                    "look_at": [p.x + tx * 60, p.y + ty * 60, zt + 1.5], "lens": 22})
    ground = []
    for rl in layout.get("rail_lines", []):   # the stretches of track at grade
        c = np.asarray(rl["coords"], float)
        z = np.asarray(rl.get("z") or np.zeros(len(c)), float)
        run = []
        for q, zz in list(zip(c, z)) + [(None, 9.0)]:
            if zz <= 0.3:
                run.append(q)
                continue
            if len(run) >= 2:
                line = LineString(run).intersection(inner)
                if not line.is_empty and line.geom_type == "LineString" and line.length > 80:
                    ground.append(line)
            run = []
    if ground:
        line = max(ground, key=lambda g: g.length)
        d = line.length / 2
        p = line.interpolate(d)
        a, b = line.interpolate(d - 5), line.interpolate(d + 5)
        tx, ty = (b.x - a.x) / 10, (b.y - a.y) / 10
        zg = zat(p.x, p.y)
        out.append({"name": "rail", "loc": [p.x - ty * 6 - tx * 30, p.y + tx * 6 - ty * 30, zg + 2.2],
                    "look_at": [p.x + tx * 40, p.y + ty * 40, zg + 1.0], "lens": 24})
    return out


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
        # stay well inside the build (past its edge there is only the flat horizon photo), and look
        # inwards, towards the middle of the place
        from shapely.geometry import box as _box
        inner = _box(*layout["frame"]).buffer(-45)
        piece = ln.intersection(inner)
        if piece.is_empty:
            continue
        piece = max(getattr(piece, "geoms", [piece]), key=lambda g: g.length)
        if piece.geom_type != "LineString" or piece.length < 70:
            continue
        ctr = Point((layout["frame"][0] + layout["frame"][2]) / 2, (layout["frame"][1] + layout["frame"][3]) / 2)
        if Point(piece.coords[0]).distance(ctr) < Point(piece.coords[-1]).distance(ctr):
            piece = LineString(list(piece.coords)[::-1])
        ln = piece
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
    def _full_h(bb):
        # roofs, parapets, tanks and landmark kits stand above the storey count: count them so a
        # camera never sits behind or inside something taller than it thinks
        h = bb["style"].get("ground_height", 3.6) + (bb["floors"] - 1) * bb["style"].get("floor_height", 3.0) + 4.0
        ks = (bb.get("landmark") or {}).get("shape") or {}
        if ks.get("kit") == "mosque":
            h = max(h, float(ks.get("minaret_height", h + 14)))
        elif ks.get("kit") == "church":
            h += float(ks.get("tower_height", 12.0)) + float(ks.get("spire_height", 14.0))
        elif ks.get("kit") == "tower":
            h += float(ks.get("mast_height", 10.0))
        elif ks.get("kit") == "stadium":
            h = float(ks.get("stand_height", 20.0)) + 8.0
        elif ks.get("kit") == "rotunda" and ks.get("drum_height"):
            h += float(ks["drum_height"]) + float(ks.get("cap_rise", 4.0)) + 2.0
        elif ks.get("kit"):
            h += 6.0
        return h
    hts = [_full_h(bb) for bb in layout["buildings"]]
    lm_fps = [fps_i for fps_i, bb in zip([Polygon(np.asarray(x["footprint"])) for x in layout["buildings"]],
                                          layout["buildings"]) if bb.get("landmark")]
    ids = [bb["id"] for bb in layout["buildings"]]
    btree = shapely.STRtree(fps)
    # one view per landmark that stands alone (not a look shared by a group of buildings),
    # shape kits and models first, bigger ones first
    order = sorted([bb for bb in layout["buildings"] if bb.get("landmark") and not bb["landmark"].get("group")],
                   key=lambda bb: (bb["landmark"].get("mode") == "recipe", -Polygon(bb["footprint"]).area))
    for b in order:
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
        if sh.get("kit") in ("stadium", "rotunda"):
            # a stadium (or a round theatre) is read from above: a high three-quarter view
            mrr = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
            Lu = max(float(np.hypot(*(mrr[1] - mrr[0]))), float(np.hypot(*(mrr[2] - mrr[1]))))
            ctr = np.asarray(poly.centroid.coords[0])
            zg = zat(*ctr)
            fx0, fy0, fx1, fy1 = layout["frame"]
            low = sh.get("kit") == "rotunda"
            dist = (0.75 if low else 0.62) * Lu + 25.0
            camz = zg + (max(38.0, 0.24 * Lu) if low else max(55.0, 0.36 * Lu))
            e = None
            base_ang = math.atan2(nrm[1], nrm[0])
            for j in (0.6, -0.6, 0.6 + math.pi, -0.6 + math.pi, 0.0, math.pi, 1.57, -1.57):
                q = ctr + np.array([math.cos(base_ang + j), math.sin(base_ang + j)]) * dist
                if fx0 + 5 < q[0] < fx1 - 5 and fy0 + 5 < q[1] < fy1 - 5:
                    e = q
                    break
            if e is None:
                continue
            k += 1
            dd = float(np.hypot(*(ctr - e)))
            slant = math.hypot(dd, camz - zg)
            lens = float(min(35.0, max(16.0, 18.0 * slant / (Lu * 0.62))))
            views.append({"name": f"landmark_{k}", "building": b["id"], "landmark": lm.get("name"),
                          "loc": [float(e[0]), float(e[1]), float(camz)],
                          "look_at": [float(ctr[0]), float(ctr[1]), float(zg + (12.0 if low else 4.0))],
                          "lens": round(lens, 1)})
            continue
        Hbody = H
        if sh.get("kit") == "mosque":
            H = max(H, float(sh.get("minaret_height", H + 14)))
        elif sh.get("kit") == "tower":
            H = H + float(sh.get("mast_height", 10.0)) * 0.6
        elif sh.get("kit") == "church":
            H = H + float(sh.get("tower_height", 12.0)) + float(sh.get("spire_height", 14.0))
        size = max(math.sqrt(poly.area), H * (1.0 if H > 40 else 0.8))
        if sh.get("kit") == "church":
            size = max(size, H * 1.25)   # far enough back to see the spire
        ctr = np.asarray(poly.centroid.coords[0])
        zg = zat(*ctr)
        fx0, fy0, fx1, fy1 = layout["frame"]
        # try camera spots all round; keep one that sees the building past its neighbours,
        # favouring the main front and a three-quarter angle
        best_e, best_s = None, -1e9
        base_ang = math.atan2(nrm[1], nrm[0])
        mins = []
        if sh.get("kit") == "mosque" and int(sh.get("minarets", 4)):
            from .landmark_shapes import minaret_spots
            mins = minaret_spots(poly, ctr)[:int(sh.get("minarets", 4))]
        for dist in (min(max(size * 1.3, 30), 160), min(max(size * 1.8, 40), 200), min(max(size * 0.9, 24), 120)):
            for j in range(24):
                ang = base_ang + j * math.pi / 12
                dvec = np.array([math.cos(ang), math.sin(ang)])
                e = ctr + dvec * dist
                if not (fx0 + 5 < e[0] < fx1 - 5 and fy0 + 5 < e[1] < fy1 - 5):
                    continue
                cz = max(6.0, min(H * 0.35, 45.0))
                ept = Point(*e)
                if any(lp.buffer(3.0).contains(ept) for lp in lm_fps):
                    continue
                if poly.distance(ept) < max(15.0, min(H * 0.55, 45.0)):
                    continue   # too close to take the whole building in
                sight = LineString([e, ctr])
                # sample points on the facade that faces this spot, low to high, and raise the
                # camera in steps until most of them can be seen over the neighbours
                near_pt = np.asarray(poly.exterior.interpolate(poly.exterior.project(ept)).coords[0])
                sd = np.array([-dvec[1], dvec[0]])
                targets = [np.asarray(poly.exterior.interpolate(poly.exterior.project(Point(*(near_pt + sd * o)))).coords[0])
                           for o in (-size * 0.3, 0.0, size * 0.3)] + [ctr]
                fr_h = (0.12, 0.4, 0.7, 1.0)
                cap = min(max(H * 1.1, 40.0), 110.0)
                best_v, zreq = -1.0, None
                zc = cz
                while zc <= cap + 1e-6:
                    seen = tot = 0
                    for tp in targets:
                        ln = LineString([e, tp])
                        L0 = float(np.hypot(*(tp - e))) or 1.0
                        hits = []
                        for i in btree.query(ln):
                            if ids[i] == b["id"] or not fps[i].intersects(ln):
                                continue
                            dd = Point(*e).distance(fps[i])
                            hits.append((min(0.97, dd / L0), hts[i]))
                        for f in fr_h:
                            tz = Hbody * f if tp is not ctr else H * f
                            tot += 1
                            if all(zc + (tz - zc) * t > hh + 0.5 for t, hh in hits):
                                seen += 1
                    v = seen / tot
                    if v > best_v + 0.02:
                        best_v, zreq = v, zc
                    if v >= 0.9:
                        break
                    zc += 6.0
                if best_v < 0.55:
                    continue
                if any(hts[i] > zreq - 1.5 and fps[i].buffer(2.0).contains(ept) for i in btree.query(ept.buffer(2.0))):
                    continue
                camz = max(cz, zreq)
                hidden = (camz - cz) * 0.25 + (1.0 - best_v) * 20
                # walls close beside the camera fill the side of a wide shot: check a wedge of the
                # view near the camera, not just the line to the middle
                tw = -dvec
                side = np.array([-tw[1], tw[0]])
                R = dist * 0.55
                wedge = Polygon([e, e + (tw * math.cos(0.55) + side * math.sin(0.55)) * R,
                                 e + (tw * math.cos(0.55) - side * math.sin(0.55)) * R])
                crowd = 0.0
                for i in btree.query(wedge):
                    if ids[i] == b["id"] or not fps[i].intersects(wedge):
                        continue
                    near = 1.0 - min(1.0, Point(*e).distance(fps[i]) / R)
                    if hts[i] > camz - 2:
                        crowd += (hts[i] - camz + 2) * near
                # a minaret standing on the line to the dome hides it
                block = 0.0
                for mp in mins:
                    if sight.distance(Point(*mp)) < 3.5 and np.hypot(*(mp - ctr)) > 3:
                        block += 25.0
                score = -hidden * 3 - crowd * 1.5 - block + math.cos(j * math.pi / 12 - 0.45) * 10 \
                    - abs(dist - size * 1.3) * 0.25
                if score > best_s:
                    best_s, best_e, best_z = score, e, camz
        if best_e is None:
            continue
        e = best_e
        k += 1
        camz = zg + best_z
        d = float(np.hypot(*(ctr - e)))
        dn = max(8.0, d - size * 0.35)
        a_top = math.atan2(zg + H - camz, dn)
        a_base = math.atan2(zg - camz, dn)
        half = (a_top - a_base) / 2 + 0.06
        pitch = (a_top + a_base) / 2
        lens = float(min(32.0, max(15.0, 18.0 * 0.5625 / math.tan(half))))
        look_z = camz + d * math.tan(pitch)
        views.append({"name": f"landmark_{k}", "building": b["id"], "landmark": lm.get("name"),
                      "loc": [float(e[0]), float(e[1]), float(camz)],
                      "look_at": [float(ctr[0]), float(ctr[1]), float(look_z)], "lens": round(lens, 1)})
    # each landmark straight from the front, at eye level from across its street: what someone
    # standing there sees (the views above are three-quarter views from higher up)
    fx0, fy0, fx1, fy1 = layout["frame"]
    # bridge and flyover decks hide what is behind them, and a camera under one sees only the deck
    decks = []
    for el in layout.get("elevated", []):
        cs, zs = el["coords"], el["z"]
        for k in range(len(cs) - 1):
            zz = max(zs[k], zs[k + 1])
            if zz > 0.5:
                decks.append((LineString([cs[k], cs[k + 1]]).buffer(el["width"] / 2 + 1.0), zz + 1.2))
    # compound walls go up along the back of sidewalks: a camera just behind one sees only the wall
    from .geometry import _poly_from
    walls = []
    for sw in layout.get("sidewalks") or []:
        try:
            sp = _poly_from(sw)
        except Exception:
            continue
        for g in getattr(sp, "geoms", [sp]):
            if getattr(g, "exterior", None) is not None:
                walls.append(LineString(g.exterior.coords))
    wtree = STRtree(walls) if walls else None
    import shapely
    rp = []
    for r in layout.get("roads") or []:
        try:
            rp.append(_poly_from(r))
        except Exception:
            pass
    roads_u = shapely.union_all([g.buffer(0) for g in rp]) if rp else Polygon()

    def behind_wall(seg):
        """True when seg crosses the back edge of a sidewalk (where compound walls stand), not
        the kerb on the road side."""
        for i in wtree.query(seg):
            cut = walls[i].intersection(seg)
            for g in getattr(cut, "geoms", [cut]):
                for q in getattr(g, "coords", []):
                    if roads_u.distance(Point(*q)) > 1.5:
                        return True
        return False
    for b in order[:10]:

        lm = b["landmark"]
        ext = np.asarray(b["footprint"])
        poly = Polygon(ext)
        fr = b.get("fronts", [])
        bi = max(range(len(ext)), key=lambda i: float(np.hypot(*(ext[(i + 1) % len(ext)] - ext[i])))
                 * (2.0 if i < len(fr) and fr[i] else 1.0))
        a, c = ext[bi], ext[(bi + 1) % len(ext)]
        L = float(np.hypot(*(c - a)))
        if L < 1e-6:
            continue
        def side(nrm, d, W, fmid):
            # a wide front need not be backed away from: a wide lens takes it in from nearer
            far = min(max(min(W * 0.95, 70.0 + W * 0.3), Ht * 1.3, 28.0), 170.0)
            # a tall tower in a narrow street is seen as from a footbridge or a window across the road
            cap = min(max(25.0, Ht * 0.45), 40.0) if Ht > 20 else 14.0

            def try_dir(dv):
                dist = far
                low = None
                while dist >= 12.0:
                    e = fmid + dv * dist
                    ok = fx0 + 3 < e[0] < fx1 - 3 and fy0 + 3 < e[1] < fy1 - 3
                    if ok and any(dp.intersects(LineString([e, fmid])) for dp, _ in decks):
                        ok = False   # a deck across the view hides the front's foot: look elsewhere
                    if ok and wtree is not None:
                        near = LineString([e, e + (fmid - e) * min(1.0, 9.0 / max(dist, 1e-6))])
                        if behind_wall(near):
                            ok = False   # a compound wall a few steps in front of the camera
                    if ok and not any(fps[i].buffer(1.0).contains(Point(*e)) for i in btree.query(Point(*e).buffer(1.0))):
                        # how high the camera has to stand to see the lower third of the front over
                        # whatever is in between (buildings, from their full height)
                        ze = zat(*e)
                        need = 1.7
                        for o in (-0.35, 0.0, 0.35):
                            tp = fmid + d * W * o
                            ln = LineString([e, tp])
                            tz = Ht * 0.3
                            for i in btree.query(ln):
                                if ids[i] == b["id"] or not fps[i].intersects(ln):
                                    continue
                                # the far edge of whatever is crossed decides what it hides
                                cut = fps[i].intersection(ln)
                                pts = [q for g in getattr(cut, "geoms", [cut]) for q in getattr(g, "coords", [])]
                                far_d = max((math.hypot(q[0] - e[0], q[1] - e[1]) for q in pts), default=0.0)
                                t = min(0.97, far_d / dist)
                                hb = hts[i] - 4.0 + zat(*np.asarray(fps[i].centroid.coords[0])) - ze
                                need = max(need, (hb + 0.8 - tz * t) / (1 - t))
                            for dp, dz in decks:
                                if dp.intersects(ln):
                                    cut = dp.intersection(ln)
                                    pts = [q for g in getattr(cut, "geoms", [cut]) for q in getattr(g, "coords", [])]
                                    far_d = max((math.hypot(q[0] - e[0], q[1] - e[1]) for q in pts), default=0.0)
                                    t = min(0.97, far_d / dist)
                                    need = max(need, (dz + 0.8 - tz * t) / (1 - t))
                        # past the cap a raised view still shows the front, as from a drone; it
                        # loses a little for each metre higher, and a close one loses more
                        if need <= max(cap, 30.0, Ht * 0.9):
                            # eye level with nothing in the way reads like a photo; every metre the
                            # camera has to climb over roofs costs a little
                            sc = min(dist, far) / far - max(0.0, need - cap) / 60.0 - max(0.0, need - 2.5) / 30.0
                            if low is None or sc > low[3]:
                                low = (dist, e, need, sc)
                        if need <= cap:
                            break
                    dist *= 0.85
                return low

            # straight on first; when the street in front is too tight, turn up or down the street
            pick, best = None, -1e9
            for ang in (0, 20, -20, 35, -35, 50, -50):
                ra = math.radians(ang)
                dv = np.array([nrm[0] * math.cos(ra) - nrm[1] * math.sin(ra), nrm[0] * math.sin(ra) + nrm[1] * math.cos(ra)])
                got = try_dir(dv)
                if got is not None:
                    score = got[3] - abs(ang) / 110.0
                    if score > best:
                        best, pick = score, got[:3]
                    if ang == 0 and got[0] >= far * 0.6 and got[2] <= cap:
                        break
            return None if pick is None else (*pick, best)

        d0 = (c - a) / L
        n0 = np.array([d0[1], -d0[0]])
        if poly.contains(Point(*((a + c) / 2 + n0 * 0.5))):
            n0 = -n0
        # parts that stand out past the front edge (a stadium's stands fill its whole box)
        ext_s = ext
        if ((lm.get("shape") or {}).get("kit")) == "stadium":
            ext_s = np.asarray(poly.minimum_rotated_rectangle.exterior.coords[:-1])
        Ht = _full_h(b) - 2.0
        # the main front first; if the ground in front of it is built up, another side
        pick, best = None, -1e9
        kit = (lm.get("shape") or {}).get("kit")
        sides = [(n0, 0.0), (np.array([-n0[1], n0[0]]), 0.22), (np.array([n0[1], -n0[0]]), 0.22), (-n0, 0.3)]
        if kit in ("rotunda", "stadium"):
            # a round building looks the same from every side: try eight, and only lean a little
            # toward the mapped front
            sides = [(np.array([math.cos(a) * n0[0] - math.sin(a) * n0[1], math.sin(a) * n0[0] + math.cos(a) * n0[1]]),
                      0.04 * min(k, 8 - k)) for k, a in enumerate(np.arange(8) * math.pi / 4)]
        fb = (lm.get("shape") or {}).get("front_bearing")
        if fb is not None:
            # the template says where the photos were taken from (degrees clockwise from north)
            ra = math.radians(float(fb))
            sides = [(np.array([math.sin(ra), math.cos(ra)]), 0.0)]
        for nrm, side_pen in sides:
            d = np.array([-nrm[1], nrm[0]])
            proj = ext @ d
            W = float(proj.max() - proj.min())
            off = float((ext_s @ nrm).max())
            fmid = d * float((proj.max() + proj.min()) / 2) + nrm * off
            got = side(nrm, d, W, fmid)
            if got is not None and got[3] - side_pen > best:
                best, pick = got[3] - side_pen, (got[0], got[1], got[2], nrm, d, W, fmid)
            if best >= 0.55 and pick[2] <= 3.0:
                break
        if pick is None:
            continue
        dist, e, need, nrm, d, W, fmid = pick
        zg = zat(*fmid)
        # eye level when nothing is in the way; otherwise as from a first floor or a footbridge
        camz = zat(*e) + need
        a_top = math.atan2(zg + Ht - camz, dist)
        a_base = math.atan2(zg - camz, dist)
        vf = a_top - a_base + 0.1
        hf = 2 * math.atan((W / 2 + 3.0) / dist)
        lens = min(10.125 / math.tan(vf / 2), 18.0 / math.tan(hf / 2))
        lens = float(min(50.0, max(14.0, lens)))
        pitch = (a_top + a_base) / 2
        ctr = fmid
        views.append({"name": "front_" + re.sub(r"[^a-z0-9]+", "_", lm["name"].lower()).strip("_")[:32],
                      "building": b["id"], "landmark": lm.get("name"),
                      "loc": [float(e[0]), float(e[1]), float(camz)],
                      "look_at": [float(ctr[0]), float(ctr[1]), float(camz + dist * math.tan(pitch))],
                      "lens": round(lens, 1)})
    # an entrance with grounds (precinct.py): the approach from outside, the drive from inside,
    # and the whole place from above, in place of the usual front view
    for b in layout["buildings"]:
        pr = (b.get("landmark") or {}).get("precinct")
        if not pr:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", b["landmark"]["name"].lower()).strip("_")[:32]
        q, ins, ac = np.asarray(pr["q"]), np.asarray(pr["ins"]), np.asarray(pr["ac"])
        zg = zat(*q)
        views[:] = [v for v in views if v.get("name") != "front_" + slug]
        back = min(38.0, pr["outside"] - 2.0)
        # stand on the inbound carriageway (traffic keeps right), like a driver arriving
        lane_off = pr.get("iw", 8.4) / 2 + pr.get("lane", 7.5) / 2
        e = q - ins * back - ac * lane_off
        views.append({"name": "front_" + slug, "building": b["id"], "landmark": b["landmark"]["name"],
                      "loc": [float(e[0]), float(e[1]), zg + 1.6], "look_at": [*map(float, q + ins * 12 - ac * 2.5), zg + 6.0],
                      "lens": 22.0})
        # stand in the middle of the outbound lane, looking back at the gate
        e = q + ins * 70 + ac * (pr.get("iw", 8.4) / 2 + pr.get("lane", 7.5) / 2)
        views.append({"name": "inside_" + slug, "building": b["id"], "landmark": b["landmark"]["name"],
                      "loc": [float(e[0]), float(e[1]), zg + 1.8], "look_at": [*map(float, q), zg + 5.5], "lens": 24.0})
        e = q - ins * 55 + ac * 60
        views.append({"name": "above_" + slug, "building": b["id"], "landmark": b["landmark"]["name"],
                      "loc": [float(e[0]), float(e[1]), zg + 48], "look_at": [*map(float, q + ins * 40), zg], "lens": 24.0})
        # the whole place from high above the road outside, the gate in front, the grounds beyond
        e = q - ins * 110 + ac * 25
        views.append({"name": "aerial_" + slug, "building": b["id"], "landmark": b["landmark"]["name"],
                      "loc": [float(e[0]), float(e[1]), zg + 120], "look_at": [*map(float, q + ins * 330), zg],
                      "lens": 24.0})
    # a main-road junction from above: road markings, zebra crossings, stop lines
    from .geometry import _junctions, ZEBRA
    main_ends = []
    for r in layout["road_lines"]:
        if r["class"] in ZEBRA:
            main_ends += [r["coords"][0], r["coords"][-1]]
    js = [(x, y, jr) for x, y, jr in _junctions(layout)
          if any(math.hypot(x - e[0], y - e[1]) < 4.5 for e in main_ends)
          and x0 + 30 < x < x1 - 30 and y0 + 30 < y < y1 - 30]
    if js:
        jx, jy, jr = min(js, key=lambda j: math.hypot(j[0] - cx, j[1] - cy))
        zg = zat(jx, jy)
        views.append({"name": "junction", "loc": [jx - 26, jy - 30, zg + 22], "look_at": [jx, jy, zg], "lens": 24})
    # houses with roofs over L and T footprints
    from .roofs import rect_parts
    best_h, best_n = None, 0
    hips = [b for b in layout["buildings"] if b["style"].get("roof") in ("hipped_zinc", "gable_zinc") and not b.get("landmark")]
    comp = []
    for b in hips:
        poly = Polygon(b["footprint"])
        if poly.area / max(poly.minimum_rotated_rectangle.area, 1e-6) < 0.82 and rect_parts(poly) and len(rect_parts(poly)) > 1:
            comp.append(poly.centroid)
    if comp:
        tree = STRtree(comp)
        for c in comp:
            if not (x0 + 30 < c.x < x1 - 30 and y0 + 30 < c.y < y1 - 30):
                continue
            n = len(tree.query(c.buffer(35)))
            if n > best_n:
                best_n, best_h = n, c
    if best_h is not None:
        zg = zat(best_h.x, best_h.y)
        views.append({"name": "rooftops", "loc": [best_h.x - 22, best_h.y - 26, zg + 24], "look_at": [best_h.x, best_h.y, zg + 3], "lens": 26})
    views += _structures(layout, zat)
    views += _block_close(layout, zat)
    views += _style_close(layout, zat)
    # the way into each landmark's grounds: stand on the road outside the gate, look up the drive
    bpolys = [Polygon(x["footprint"]) for x in layout["buildings"]]
    blds_tree = STRtree(bpolys) if bpolys else None
    for b in layout["buildings"]:
        ent = (b.get("landmark") or {}).get("entrance")
        # a tower seen from its gate is a wall of windows going up: its front view says more
        if not ent or ((b["landmark"].get("shape") or {}).get("kit") == "tower"):
            continue
        g, to = np.asarray(ent["at"], float), np.asarray(ent["to"], float)
        d = to - g
        dl = float(np.hypot(*d))
        if dl < 1:
            continue
        d /= dl
        # on the road just outside the gate: try a few spots, keep one in the open with a clear
        # line up the drive (a gate on a narrow lane gives no entrance view at all)
        nr = np.array([-d[1], d[0]])
        cam = None
        for back in (7.0, 10.0, 5.0, 13.0):
            for side in (0.0, 3.0, -3.0):
                c = g - d * back + nr * side
                pc = Point(*c)
                if blds_tree is not None and any(bpolys[j].distance(pc) < 3.0 for j in blds_tree.query(pc.buffer(3.0))):
                    continue
                sight = LineString([c, to]).buffer(1.0)
                if blds_tree is not None and any(bpolys[j].intersects(sight) and layout["buildings"][j] is not b
                                                 and bpolys[j].intersection(sight).area > 1.0
                                                 for j in blds_tree.query(sight)):
                    continue
                if any(abs(it["x"] - c[0]) < 3.0 and abs(it["y"] - c[1]) < 3.0
                       for k, items in (layout.get("props") or {}).items() if isinstance(items, list)
                       and k not in ("litter", "wire") for it in items):
                    continue
                if any(LineString(fz["coords"]).distance(pc) < 2.5 for fz in layout.get("fences", [])
                       if LineString(fz["coords"]).distance(Point(*g)) < 40):
                    continue
                cam = c
                break
            if cam is not None:
                break
        if cam is None:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", b["landmark"]["name"].lower()).strip("_")[:32]
        h = float(b.get("height") or 3.2 * int(b.get("floors") or 3))
        zg = zat(*cam)
        views.append({"name": "entrance_" + slug, "building": b["id"], "landmark": b["landmark"]["name"],
                      "loc": [float(cam[0]), float(cam[1]), zg + 1.8],
                      "look_at": [float(to[0]), float(to[1]), zat(*to) + min(h * 0.45, 14.0)], "lens": 22.0})
    return views


def _square_on(b, poly, polys, tree, frame, lmin=8.0, lmax=40.0):
    """A camera square on to a building's longest street front, far enough back to see it whole,
    with nothing in the way; None when there is no such place."""
    x0, y0, x1, y1 = frame
    ext = np.asarray(poly.exterior.coords)[:-1]
    fr = b.get("fronts") or []
    lens = [np.hypot(*(ext[(i + 1) % len(ext)] - ext[i])) if i < len(fr) and fr[i] else 0 for i in range(len(ext))]
    if not lens:
        return None
    i = int(np.argmax(lens))
    L = lens[i]
    if not lmin <= L <= lmax:
        return None
    a, c = ext[i], ext[(i + 1) % len(ext)]
    mid = (a + c) / 2
    d = (c - a) / L
    nrm = np.array([d[1], -d[0]])
    if poly.contains(Point(*(mid + nrm * 1.0))):
        nrm = -nrm
    fl = int(b.get("floors") or 1)
    back = max(L * 0.7 + 6, fl * 3.2 * 0.9 + 6)
    cam = mid + nrm * back
    if not (x0 + 10 < cam[0] < x1 - 10 and y0 + 10 < cam[1] < y1 - 10):
        return None
    sight = LineString([cam, mid + nrm * 0.6]).buffer(1.5)
    if any(polys[j].intersects(sight) for j in tree.query(sight) if polys[j] is not poly):
        return None
    return cam, mid


def _style_close(layout, zat):
    """One square-on look per building style that wears a photo facade (style_flats,
    style_shops, style_campus ...), so each style can be held up against its real reference."""
    from .geometry import facade_kind_for, campus_of
    x0, y0, x1, y1 = layout["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    blds = layout["buildings"]
    polys = [Polygon(b["footprint"]) for b in blds]
    tree = STRtree(polys)
    camp = campus_of(layout)
    best = {}
    for b, poly in zip(blds, polys):
        k = facade_kind_for(b, camp)
        if not k or not any(b.get("fronts") or []):
            continue
        got = _square_on(b, poly, polys, tree, layout["frame"], lmax=60.0 if k in ("campus", "tower", "office") else 32.0)
        if not got:
            continue
        cam, mid = got
        score = math.hypot(mid[0] - cx, mid[1] - cy)
        if k not in best or score < best[k][0]:
            best[k] = (score, b, cam, mid)
    out = []
    for k, (score, b, cam, mid) in sorted(best.items()):
        zg = zat(*mid)
        fl = int(b["floors"])
        h = 3.0 + (fl - 1) * 3.1
        out.append({"name": f"style_{k}", "building": b["id"], "loc": [float(cam[0]), float(cam[1]), zg + 1.7],
                    "look_at": [float(mid[0]), float(mid[1]), zg + min(h * 0.45, 1.2 + fl * 1.5)],
                    "lens": 24.0 if fl <= 5 else 18.0})
    return out


def _block_close(layout, zat, n=2):
    """Close looks at ordinary walk-up blocks of flats, square on to their street front, so a
    block can be held up against a photo of a real one. Uses the same draw as the builder."""
    x0, y0, x1, y1 = layout["frame"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    blds = layout["buildings"]
    polys = [Polygon(b["footprint"]) for b in blds]
    tree = STRtree(polys)
    cands = []
    for b, poly in zip(blds, polys):
        st = b.get("style") or {}
        if b.get("landmark") or b.get("recipe") or st.get("flats") is False or st.get("ground_floor") == "shops":
            continue
        if not 3 <= int(b.get("floors") or 1) <= 4 or not any(b.get("fronts") or []):
            continue
        rng = np.random.default_rng(st.get("seed", 1) + 271828)
        if not (rng.random() < float(st.get("flats_share", 0.8))):
            continue
        carport = rng.random() < 0.55
        ext = np.asarray(poly.exterior.coords)[:-1]
        fr = b["fronts"]
        lens = [np.hypot(*(ext[(i + 1) % len(ext)] - ext[i])) if i < len(fr) and fr[i] else 0 for i in range(len(ext))]
        i = int(np.argmax(lens))
        L = lens[i]
        if not 10 <= L <= 28:
            continue
        a, c = ext[i], ext[(i + 1) % len(ext)]
        mid = (a + c) / 2
        d = (c - a) / L
        nrm = np.array([d[1], -d[0]])
        if poly.contains(Point(*(mid + nrm * 1.0))):
            nrm = -nrm
        cam = mid + nrm * (L * 0.7 + 6)
        if not (x0 + 10 < cam[0] < x1 - 10 and y0 + 10 < cam[1] < y1 - 10):
            continue
        sight = LineString([cam, mid + nrm * 0.6]).buffer(1.5)
        if any(polys[j].intersects(sight) for j in tree.query(sight) if polys[j] is not poly):
            continue
        score = math.hypot(mid[0] - cx, mid[1] - cy) - (60 if carport else 0)
        cands.append((score, b["id"], cam, mid, int(b["floors"])))
    cands.sort(key=lambda t: t[0])
    out = []
    for score, bid, cam, mid, fl in cands[:n]:
        zg = zat(*mid)
        out.append({"name": f"block_close_{len(out) + 1}", "building": bid,
                    "loc": [float(cam[0]), float(cam[1]), zg + 1.7],
                    "look_at": [float(mid[0]), float(mid[1]), zg + 1.2 + fl * 1.5], "lens": 24.0})
    return out
