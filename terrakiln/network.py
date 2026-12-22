"""The road and rail network a game drives on: traffic.json.

The builder already places cars, buses and trains along their lanes. This turns the streets into
a connected network that a game can run: every lane as a 3D polyline in the direction of travel,
the lanes it leads into at its end (curved junction connectors in between), its speed, and whether
it ends at a junction where drivers give way. Divided roads run one way per carriageway, lanes keep
to the left or the right as the country drives, and flyovers, bridges and ramps are lanes like any
other, at their deck height. Vehicles start where the builder placed them; trains run their lines.

traffic.json (glTF metres: X east, Y up, Z south, origin at the area centre, as every chunk):
    format   "terrakiln-traffic/1"
    side     "right" or "left"
    lanes    [{id, pts: [x, y, z, x, y, z, ...], len, speed (m/s), next: [lane ids], stop (gives way
              at its end), junction (node id for connectors through a junction, else -1), class}]
    vehicles [{model (prop model name), lane, s (metres along it), length}]
    trains   [{pts: [...], len, cars: [model names], car_length, speed, s, loop}]
Every engine kit runs the same rules (see docs/traffic.md and the kit players): follow the lane,
keep a gap to the vehicle ahead, wait at the stop line while another vehicle is crossing the
junction, then take one of the next lanes at random; a lane that leads nowhere (the edge of the
build) sends its vehicle back in at a free lane start.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .traffic import (JUNCTION_CLEAR, LANES_EACH_WAY, MIN_LANE_OFF, RAIL_TOP_DECK, RAIL_TOP_GROUND,
                      VEHICLE_LEN, deck_top, ground_z)

SPEED = {"motorway": 22.0, "trunk": 18.0, "primary": 14.0, "secondary": 12.0, "tertiary": 10.0,
         "residential": 8.0, "unclassified": 8.0, "living_street": 5.0, "service": 6.0}
WALK_ONLY = {"footway", "path", "pedestrian", "steps", "cycleway", "bridleway", "track"}
NODE_SNAP = 3.0       # segment ends closer than this (and within 3 m of height) are one node
CONT_TRIM = 3.0       # trimmed off a lane end that simply continues into the next road piece
JUNCTION_JOIN = 16.0  # junction nodes joined by a road piece shorter than this are one junction


def _resample(c: np.ndarray, step: float = 4.0) -> np.ndarray:
    """Points every `step` metres along a 3D polyline (ends kept)."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c[:, :2], axis=0).T))]
    if d[-1] < 1e-6:
        return c[:1]
    n = max(2, int(math.ceil(d[-1] / step)) + 1)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, c[:, k]) for k in range(3)])


def _offset(c: np.ndarray, off: float) -> np.ndarray:
    """Shift a 3D polyline sideways by `off` metres (positive: to the left of its direction)."""
    t = np.zeros((len(c), 2))
    t[1:-1] = c[2:, :2] - c[:-2, :2]
    t[0] = c[1, :2] - c[0, :2]
    t[-1] = c[-1, :2] - c[-2, :2]
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    out = c.copy()
    out[:, :2] += n * off
    return out


def _trim(c: np.ndarray, a: float, b: float) -> np.ndarray | None:
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c[:, :2], axis=0).T))]
    L = d[-1]
    if L - a - b < 2.0:
        return None
    t = np.r_[a, d[(d > a) & (d < L - b)], L - b]
    return np.column_stack([np.interp(t, d, c[:, k]) for k in range(3)])


def _cut(c: np.ndarray, ds: list) -> list:
    """Split a 3D polyline at these distances along it (metres, in plan)."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c[:, :2], axis=0).T))]
    out, last = [], 0.0
    for t in sorted(ds) + [d[-1]]:
        if t - last < 1.0:
            continue
        k = (d > last) & (d < t)
        q = np.vstack([[np.interp(last, d, c[:, j]) for j in range(3)], c[k],
                       [np.interp(t, d, c[:, j]) for j in range(3)]])
        out.append(q)
        last = t
    return out


def _split_at_tees(pieces: list) -> list:
    """Where a road ends on the side of another (a T junction drawn without a shared point), cut the
    other road there so both meet at one node."""
    tree = shapely.STRtree([p["line"] for p in pieces])
    cuts = {}
    for i, p in enumerate(pieces):
        for q in (p["c"][0], p["c"][-1]):
            pt = Point(q[0], q[1])
            for j in tree.query(pt.buffer(2.5)):
                j = int(j)
                o = pieces[j]
                if j == i or abs(float(np.interp(o["line"].project(pt), [0, o["line"].length],
                                                 [o["c"][0, 2], o["c"][-1, 2]])) - q[2]) > 3.0:
                    continue
                d = o["line"].project(pt)
                if o["line"].distance(pt) < 2.5 and 4.0 < d < o["line"].length - 4.0:
                    cuts.setdefault(j, []).append(d)
    out = []
    for j, p in enumerate(pieces):
        if j not in cuts:
            out.append(p)
            continue
        for c in _cut(p["c"], cuts[j]):
            if len(c) >= 2:
                out.append(dict(p, c=c, line=LineString(c[:, :2])))
    return out


def _length(c: np.ndarray) -> float:
    return float(np.hypot(*np.diff(c[:, :2], axis=0).T).sum()) if len(c) > 1 else 0.0


def _dir(c: np.ndarray, end: bool) -> np.ndarray:
    v = (c[-1, :2] - c[-2, :2]) if end else (c[1, :2] - c[0, :2])
    return v / (np.hypot(*v) or 1.0)


def _divided(lines: list, keep_left: bool) -> list:
    """For each road line: (way, gap). way is +1 or -1 if it is one carriageway of a divided road
    (traffic on it runs along or against its points), else 0; gap is the distance to the other
    carriageway's line, which caps how wide this one can be. Same test as traffic.road_traffic."""
    big = [i for i, r in enumerate(lines) if r["class"] in ("motorway", "trunk", "primary", "secondary", "tertiary")]
    tree = shapely.STRtree([lines[i]["line"] for i in big]) if big else None
    out = []
    for r in lines:
        line, cls = r["line"], r["class"]
        if tree is None or line.length < 20:
            out.append((0, 99.0))
            continue
        votes, gap = 0, 99.0
        for f in (0.25, 0.5, 0.75):
            d = line.length * f
            p = line.interpolate(d)
            a, b = line.interpolate(max(0, d - 3)), line.interpolate(min(line.length, d + 3))
            tx, ty = b.x - a.x, b.y - a.y
            tl = math.hypot(tx, ty) or 1.0
            tx, ty = tx / tl, ty / tl
            for j in tree.query(p.buffer(40)):
                o = lines[big[int(j)]]
                if o["line"].equals(line) or o["class"] != cls:
                    continue
                q = o["line"].interpolate(o["line"].project(p))
                dist = p.distance(q)
                if not 5 < dist < 40:
                    continue
                zp = float(np.interp(d, [0, line.length], [r["c"][0, 2], r["c"][-1, 2]])) if "c" in r else 0.0
                zq = float(np.interp(o["line"].project(q), [0, o["line"].length], [o["c"][0, 2], o["c"][-1, 2]])) if "c" in o else 0.0
                if abs(zp - zq) > 3.0:
                    continue   # one passes over the other
                k = o["line"].project(q)
                a2, b2 = o["line"].interpolate(max(0, k - 3)), o["line"].interpolate(min(o["line"].length, k + 3))
                ox, oy = b2.x - a2.x, b2.y - a2.y
                ol = math.hypot(ox, oy) or 1.0
                if abs((tx * ox + ty * oy) / ol) < 0.92:
                    continue
                left = tx * (q.y - p.y) - ty * (q.x - p.x) > 0
                votes += 1 if left else -1
                gap = min(gap, dist)
                break
        if abs(votes) < 2:
            out.append((0, 99.0))
            continue
        way = 1 if votes > 0 else -1
        out.append((-way if keep_left else way, gap))
    return out


def road_network(layout: dict, terrain) -> dict:
    """Lanes and their connections from layout.json (map metres, Z up)."""
    rules = layout.get("street_rules") or {}
    keep_left = (rules.get("traffic") or {}).get("side") == "left"
    gz = ground_z(terrain)
    pieces = []
    for rl in layout.get("road_lines", []):
        if rl["class"] in WALK_ONLY or len(rl["coords"]) < 2:
            continue
        c = np.asarray(rl["coords"], dtype=np.float64)
        c = _resample(np.column_stack([c, gz(c[:, 0], c[:, 1])]))
        pieces.append({"class": rl["class"], "width": rl["width"], "c": c, "line": LineString(c[:, :2]),
                       "oneway": rl.get("oneway", 0), "speed": rl.get("speed")})
    for e in layout.get("elevated", []):
        if e.get("kind") != "road" or e.get("class") in WALK_ONLY:
            continue
        cc, top = deck_top(e, terrain)
        if len(cc) < 2:
            continue
        # only the raised part (ramp feet included): the ground runs either side are road lines
        up = np.asarray(e["z"], dtype=np.float64) > 0.01
        keep = up | np.r_[up[1:], False] | np.r_[False, up[:-1]]
        k = 0
        while k < len(keep):
            if not keep[k]:
                k += 1
                continue
            j = k
            while j < len(keep) and keep[j]:
                j += 1
            if j - k >= 2:
                c = _resample(np.column_stack([cc[k:j], top[k:j]]))
                pieces.append({"class": e["class"], "width": e["width"], "c": c, "line": LineString(c[:, :2]),
                               "deck": True, "oneway": e.get("oneway", 0), "speed": e.get("speed")})
            k = j
    pieces = _split_at_tees(pieces)
    ways = _divided(pieces, keep_left)

    # nodes: piece ends that meet
    ends = []
    for i, p in enumerate(pieces):
        ends.append((i, 0, p["c"][0]))
        ends.append((i, 1, p["c"][-1]))
    pts = np.array([e[2] for e in ends]) if ends else np.zeros((0, 3))
    node_of = {}
    nodes = []
    for k, (i, which, q) in enumerate(ends):
        if (i, which) in node_of:
            continue
        nid = len(nodes)
        close = np.where((np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) < NODE_SNAP) & (np.abs(pts[:, 2] - q[2]) < 3.0))[0]
        members = []
        for m in close:
            key = (ends[m][0], ends[m][1])
            if key not in node_of:
                node_of[key] = nid
                members.append(key)
        nodes.append(members)
    degree = [len(m) for m in nodes]
    # junctions that are really one: nodes joined by a short piece (a roundabout, a staggered
    # crossing) share one junction, and the short pieces between them are inside it
    root = list(range(len(nodes)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    inside = set()
    for i, p in enumerate(pieces):
        a, b = node_of[(i, 0)], node_of[(i, 1)]
        if p["line"].length < JUNCTION_JOIN and max(degree[a], degree[b]) >= 3 and min(degree[a], degree[b]) >= 2:
            root[find(a)] = find(b)
            inside.add(i)
    is_junction = [False] * len(nodes)
    for nid in range(len(nodes)):
        if degree[nid] >= 3:
            is_junction[find(nid)] = True
    jn = [find(n) if is_junction[find(n)] else -1 for n in range(len(nodes))]

    lanes = []
    starts_at = {}   # node -> [(lane id, piece, rank)]
    ends_at = {}
    for i, p in enumerate(pieces):
        cls = p["class"]
        way, gap = ways[i]
        if p.get("oneway"):   # one-way as mapped wins over a guess from a twin line
            way = p["oneway"]
        signs = [way] if way else [1, -1]
        for sign in signs:
            if way:   # one carriageway: no wider than the gap to the other one allows
                w = max(3.3, min(p["width"], gap - 1.5))
                n_l = max(1, min(int(round(w / 3.3)), LANES_EACH_WAY.get(cls, 1) + 1))
                lw = min(3.5, w / n_l)
                offs = [(n_l * lw / 2) - (k + 0.5) * lw for k in range(n_l)]   # outer lane first
            else:
                n_l = LANES_EACH_WAY.get(cls, 1)
                lw = p["width"] / 2 / n_l
                offs = [max((n_l - k - 0.5) * lw, MIN_LANE_OFF) for k in range(n_l)]
            c = p["c"] if sign > 0 else p["c"][::-1]
            n0, n1 = (node_of[(i, 0)], node_of[(i, 1)]) if sign > 0 else (node_of[(i, 1)], node_of[(i, 0)])
            side = 1 if keep_left else -1   # lanes sit to this side of the line's direction
            for rank, off in enumerate(offs):
                lc = _offset(c, side * off)   # rank 0 is the kerb-side lane
                a = JUNCTION_CLEAR if degree[n0] >= 3 else (CONT_TRIM if degree[n0] == 2 else 0.0)
                b = JUNCTION_CLEAR if degree[n1] >= 3 else (CONT_TRIM if degree[n1] == 2 else 0.0)
                L = _length(lc)
                keep = max(2.0, 0.3 * L)
                if a + b > 0 and L - a - b < keep:   # a short piece (a roundabout's): trim it less
                    f = max(0.0, (L - keep) / (a + b))
                    a, b = a * f, b * f
                t = _trim(lc, a, b)
                if t is None:
                    continue
                lid = len(lanes)
                lanes.append({"id": lid, "c": t, "speed": min(p.get("speed") or SPEED.get(cls, 8.0), SPEED.get(cls, 8.0) * 1.6),
                              "class": cls, "next": [],
                              "stop": jn[n1] >= 0 and i not in inside, "junction": jn[n1] if i in inside else -1,
                              "piece": i, "rank": rank, "n0": n0, "n1": n1})
                starts_at.setdefault(n0, []).append(lid)
                ends_at.setdefault(n1, []).append(lid)

    # connectors through each node; at a dead end inside the place (a cul-de-sac) drivers turn round
    for nid in range(len(nodes)):
        uturn = degree[nid] == 1
        for a in ends_at.get(nid, []):
            la = lanes[a]
            pa, ta = la["c"][-1], _dir(la["c"], True)
            targets = {}
            for b in starts_at.get(nid, []):
                lb = lanes[b]
                if lb["piece"] == la["piece"] and not uturn:
                    continue   # no U-turns but at a dead end
                tb = _dir(lb["c"], False)
                if float(np.dot(ta, tb)) < -0.6 and not uturn:
                    continue
                targets.setdefault((lb["piece"], tuple(lb["c"][0].round(0))), []).append(b)
            # one connector into each road leaving the node, lane rank to the matching rank
            by_piece = {}
            for b in [x for v in targets.values() for x in v]:
                by_piece.setdefault(lanes[b]["piece"], []).append(b)
            for pc, bs in by_piece.items():
                bs.sort(key=lambda b: lanes[b]["rank"])
                b = bs[min(la["rank"], len(bs) - 1)]
                lb = lanes[b]
                pb, tb = lb["c"][0], _dir(lb["c"], False)
                dist = float(np.hypot(*(pb[:2] - pa[:2])))
                if dist < 0.5:
                    la["next"].append(b)
                    continue
                k = max(dist / 3.0, 3.0) if uturn else dist / 3.0
                ctrl = [pa, np.r_[pa[:2] + ta * k, pa[2]], np.r_[pb[:2] - tb * k, pb[2]], pb]
                ts = np.linspace(0, 1, max(4, int(dist / 2.0) + 2))
                curve = np.array([((1 - t) ** 3) * ctrl[0] + 3 * ((1 - t) ** 2) * t * ctrl[1] +
                                  3 * (1 - t) * t * t * ctrl[2] + (t ** 3) * ctrl[3] for t in ts])
                cid = len(lanes)
                lanes.append({"id": cid, "c": curve, "speed": min(la["speed"], lb["speed"], 7.0 if degree[nid] >= 3 else 30),
                              "class": "connector", "next": [b], "stop": False,
                              "junction": jn[nid], "piece": -1, "rank": 0, "n0": nid, "n1": nid})
                la["next"].append(cid)
    # where two lanes merge into one away from a junction (a road narrowing, a slip road joining),
    # drivers take turns there too: the merge point becomes a small junction
    feeds = {}
    for l in lanes:
        if l["class"] == "connector" and l["junction"] < 0:
            feeds.setdefault(l["next"][0], []).append(l)
    for target, cons in feeds.items():
        if len(cons) < 2:
            continue
        nid = cons[0]["n0"]
        for c in cons:
            c["junction"] = nid
        for l in lanes:
            if l["class"] != "connector" and l["n1"] == nid and any(c["id"] in l["next"] for c in cons):
                l["stop"] = True
    _conflicts(lanes)
    return {"keep_left": keep_left, "lanes": lanes, "nodes": len(nodes)}


def _conflicts(lanes: list, near: float = 2.4) -> None:
    """For each lane inside a junction, the other lanes of that junction whose paths cross it, come
    within `near` metres of it, or lead into the same lane. One lane straight after another (one
    leads into the next) is a way through, not a conflict."""
    by_j = {}
    for l in lanes:
        if l["junction"] >= 0:
            by_j.setdefault(l["junction"], []).append(l)
    for js in by_j.values():
        geo = [LineString(l["c"][:, :2]) if len(l["c"]) > 1 else Point(l["c"][0, :2]) for l in js]
        for l in js:
            l["conflicts"] = []
        for i in range(len(js)):
            a = js[i]
            for k in range(i + 1, len(js)):
                b = js[k]
                if b["id"] in a["next"] or a["id"] in b["next"]:
                    continue
                if abs(float(np.median(a["c"][:, 2])) - float(np.median(b["c"][:, 2]))) > 4.0:
                    continue   # one passes over the other
                same_end = bool(set(a["next"]) & set(b["next"]))
                if same_end or geo[i].distance(geo[k]) < near:
                    a["conflicts"].append(b["id"])
                    b["conflicts"].append(a["id"])


def _gl(c: np.ndarray) -> list:
    """Map metres (X east, Y north, Z up) to glTF metres (X east, Y up, Z south), flat."""
    out = []
    for x, y, z in c:
        out += [round(float(x), 2), round(float(z), 2), round(float(-y), 2)]
    return out


def _place_vehicles(net: dict, layout: dict) -> list:
    lanes = [l for l in net["lanes"] if l["class"] != "connector"]
    if not lanes:
        return []
    lines = [LineString(l["c"][:, :2]) for l in lanes]
    tree = shapely.STRtree(lines)
    out = []
    taken = {}
    for v in (layout.get("props") or {}).get("traffic", []):
        pt = Point(v["x"], v["y"])
        hv = np.array([math.cos(v["heading"]), math.sin(v["heading"])])
        best = None
        for j in tree.query(pt.buffer(3.0)):
            l = lanes[int(j)]
            ln = lines[int(j)]
            s = ln.project(pt)
            if ln.distance(pt) > 3.0:
                continue
            a, b = ln.interpolate(max(0, s - 1)), ln.interpolate(min(ln.length, s + 1))
            d = np.array([b.x - a.x, b.y - a.y])
            if float(np.dot(d / (np.hypot(*d) or 1), hv)) < 0.7:
                continue
            dist = ln.distance(pt)
            if best is None or dist < best[0]:
                best = (dist, l["id"], s)
        if best is None:
            continue
        L = VEHICLE_LEN.get(v["file"], 4.8)
        lid, s = best[1], best[2]
        # never two vehicles overlapping on one lane
        if any(abs(s - s2) < (L + L2) / 2 + 1.0 for s2, L2 in taken.get(lid, [])):
            continue
        taken.setdefault(lid, []).append((s, L))
        out.append({"model": Path(v["file"]).stem, "lane": lid, "s": round(float(s), 2), "length": L})
    return out


def _rail_runs(layout: dict, terrain) -> list:
    """Railway lines joined end to end into runs a train can travel, at rail-top height."""
    runs = []
    for rl in layout.get("rail_lines", []):
        if len(rl["coords"]) < 2:
            continue
        if max(rl["z"]) > 0:
            cc, top = deck_top({"coords": rl["coords"], "z": rl["z"]}, terrain)
            z = top + RAIL_TOP_DECK
        else:
            cc = np.asarray(rl["coords"], float)
            z = ground_z(terrain)(cc[:, 0], cc[:, 1]) + RAIL_TOP_GROUND
        runs.append(np.column_stack([cc, z]))
    # join runs that meet end to start or end to end
    merged = True
    while merged:
        merged = False
        for i in range(len(runs)):
            for j in range(len(runs)):
                if i == j or runs[i] is None or runs[j] is None:
                    continue
                a, b = runs[i], runs[j]
                for ra, rb in ((a, b), (a, b[::-1])):
                    if np.hypot(*(ra[-1, :2] - rb[0, :2])) < 2.0:
                        runs[i] = np.vstack([ra, rb[1:]])
                        runs[j] = None
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    return [_resample(r, 5.0) for r in runs if r is not None]


def write_traffic(layout: dict, terrain, out: Path, pack=None, rng_seed: int = 31) -> Path | None:
    """traffic.json for a build: the lane network, its vehicles, and a train on each long line."""
    net = road_network(layout, terrain)
    rules = layout.get("street_rules") or {}
    rng = np.random.default_rng(rng_seed)
    vehicles = _place_vehicles(net, layout)
    trains = []
    train_file = ((rules.get("trains") or {}).get("file") or "metro_car.glb")
    for r in _rail_runs(layout, terrain):
        L = _length(r)
        if L < 150 or (rules.get("trains") or {}).get("off"):
            continue
        cars = int(rng.integers(3, 6))
        trains.append({"pts": _gl(r), "len": round(L, 1), "cars": [Path(train_file).stem] * cars,
                       "car_length": 19.5, "speed": 12.0, "s": round(float(rng.uniform(0, L)), 1), "loop": False})
    lanes = [{"id": l["id"], "pts": _gl(l["c"]), "len": round(_length(l["c"]), 2), "speed": l["speed"],
              "next": l["next"], "stop": l["stop"], "junction": l["junction"], "class": l["class"],
              **({"conflicts": l["conflicts"]} if l.get("conflicts") else {})}
             for l in net["lanes"]]
    if not lanes and not trains:
        return None
    doc = {"format": "terrakiln-traffic/1", "side": "left" if net["keep_left"] else "right",
           "units": "metres, glTF axes (X east, Y up, Z south)", "lanes": lanes, "vehicles": vehicles, "trains": trains}
    path = Path(out) / "traffic.json"
    path.write_text(json.dumps(doc))
    return path
