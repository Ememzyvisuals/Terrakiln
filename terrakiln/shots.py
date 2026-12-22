"""Camera shots for films and explainer animations: a few lines of JSON become a smooth camera move
over a built place, rendered to video and saved as an animated camera (in a .blend and a GLB) for
Blender, game engines and three.js.

A shot is a list of moves played one after another; each starts where the last one ended.

    {"name": "theatre_drop", "fps": 24,
     "moves": [
       {"move": "start", "at": "street_1"},                      # stand where a preview view stands
       {"move": "rise", "height": 220, "seconds": 4},             # straight up, the view tips down
       {"move": "fly_to", "target": "National Theatre", "seconds": 4},
       {"move": "orbit", "degrees": 120, "radius": 160, "seconds": 5},
       {"move": "dive", "to": "front_national_theatre", "seconds": 4},
       {"move": "hold", "seconds": 1.5}]}

Moves:
  start   put the camera at a view ("at": a preview view's name), or at a target with "height"
  hold    stay put
  rise    straight up to "height" metres above the ground, looking more and more down
  fly_to  travel at the current height (or "height") until "target" is right below the camera,
          then look down at it
  orbit   circle the target ("target", default: what the camera looks at) by "degrees", at
          "radius" and "height"
  push    move "distance" metres toward what the camera looks at (negative pulls back)
  dive    come down to a street view ("to": a view's name) or to "target" at "height" (6 m), landing
          on a clear spot in front of it with no tree, lamp or building in the way
  along   follow a road ("road": its name) at "height", looking ahead
  keys    your own key positions: [{"loc": [x, y, z], "look_at": [x, y, z], "lens": 28}]
Every move takes "seconds" and eases in and out (set "ease": false to keep a steady speed), and
can set "lens" (mm). Targets: "centre", a preview view's name, part of a landmark's or a
building's name, [x, y] in the place's metres, or {"lonlat": [lon, lat]}.

Presets for `terrakiln shot <slug> <preset>`: rise_and_dive (up from the street, across, and down
onto the target), orbit, reveal (from the street up to the whole place), flyover (along the
longest main road).
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon

EYE = 1.7


def _ground(layout):
    g = layout.get("terrain_grid")
    if not g:
        return lambda x, y: 0.0
    z = np.asarray(g["z"], float)
    x0, y0, st = g["x0"], g["y0"], g["step"]

    def at(x, y):
        fx = min(max((x - x0) / st, 0), z.shape[1] - 1.001)
        fy = min(max((y - y0) / st, 0), z.shape[0] - 1.001)
        i, j = int(fy), int(fx)
        ty, tx = fy - i, fx - j
        return float(z[i, j] * (1 - tx) * (1 - ty) + z[i, j + 1] * tx * (1 - ty)
                     + z[i + 1, j] * (1 - tx) * ty + z[i + 1, j + 1] * tx * ty)
    return at


TALL_PROPS = ("tree", "street_tree", "palm", "streetlight", "electric_pole", "billboard", "traffic_signal", "bus_shelter")


def _landing(layout, p, size, loc0, height, zat):
    """Where a dive ends: a spot in front of the target with nothing in the way. Tries points all
    round it and keeps the one with no tree, lamp or building within reach of the camera, nothing
    standing between the camera and the target, and the clearest way down, on the side the camera
    comes from so the dive doesn't cut across the roof."""
    pts = []
    for kind, items in (layout.get("props") or {}).items():
        if any(kind.startswith(t) for t in TALL_PROPS):
            pts += [(q["x"], q["y"]) for q in items if isinstance(q, dict) and "x" in q]
    P = np.asarray(pts, float) if pts else np.zeros((0, 2))
    polys = [Polygon(b["footprint"]) for b in layout["buildings"]]
    target_poly = None
    for poly in polys:
        if poly.contains(Point(p[:2])) or poly.distance(Point(p[:2])) < 1.0:
            target_poly = poly
            break
    come = loc0[:2] - p[:2]
    a_come = math.atan2(come[1], come[0])

    def near(q, r):
        if not len(P):
            return 0
        return int((np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) < r).sum())

    best = None
    for k in range(24):
        a = a_come + math.radians(15) * ((k + 1) // 2) * (1 if k % 2 else -1)
        for dist in (1.3, 1.6, 2.0):
            q = p[:2] + np.array([math.cos(a), math.sin(a)]) * size * dist
            x0, y0, x1, y1 = layout["frame"]
            if not (x0 + 20 < q[0] < x1 - 20 and y0 + 20 < q[1] < y1 - 20):
                continue
            if any(poly.contains(Point(q)) for poly in polys):
                continue
            sight = LineString([q, p[:2]])
            score = near(q, 12.0) * 20
            # things between the camera and the target, in the near half of the view
            half = LineString([q, q + (p[:2] - q) * 0.5])
            if len(P):
                d = np.array([half.distance(Point(x)) for x in P[np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) < size * dist]])
                score += int((d < 4.0).sum()) * 6
            score += sum(15 for poly in polys if poly is not target_poly and poly.intersects(sight))
            # the last stretch of the dive, low over the ground: keep it clear too
            path = LineString([loc0[:2] + (q - loc0[:2]) * 0.6, q])
            if len(P):
                score += int(sum(1 for x in P if path.distance(Point(x)) < 5.0)) * 3
            score += abs(math.remainder(a - a_come, 2 * math.pi)) * 8 + dist * 2
            if best is None or score < best[0]:
                best = (score, q)
    if best is None:
        u = (p[:2] - loc0[:2]) / (np.linalg.norm(p[:2] - loc0[:2]) or 1.0)
        q = p[:2] - u * size * 1.4
    else:
        q = best[1]
    end = np.r_[q, zat(*q) + height]
    endlook = np.r_[p[:2], p[2] + max(4.0, min(size * 0.25, 20.0))]
    return end, endlook


def resolve(layout: dict, views: list, target) -> tuple[np.ndarray, float]:
    """A target as (point on the ground, its size in metres: how far to stand back)."""
    zat = _ground(layout)
    x0, y0, x1, y1 = layout["frame"]
    if target in (None, "centre", "center"):
        p = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        return np.r_[p, zat(*p)], max(x1 - x0, y1 - y0) / 2
    if isinstance(target, dict) and "lonlat" in target:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{layout['epsg']}", always_xy=True)
        ox, oy = tr.transform(*layout["origin_lonlat"])
        x, y = tr.transform(*target["lonlat"])
        p = np.array([x - ox, y - oy])
        return np.r_[p, zat(*p)], 40.0
    if isinstance(target, (list, tuple)):
        p = np.array(target[:2], float)
        return np.r_[p, zat(*p)], 40.0
    t = str(target)
    for v in views:
        if v["name"] == t:
            p = np.array(v["look_at"][:2], float)
            return np.r_[p, zat(*p)], 40.0
    tl = t.lower()
    best = None
    for b in layout["buildings"]:
        names = [str(b.get("name") or ""), str((b.get("landmark") or {}).get("name") or ""), str(b.get("id"))]
        if any(tl and tl in n.lower() for n in names):
            poly = Polygon(b["footprint"])
            if best is None or poly.area > best.area:
                best = poly
    if best is not None:
        c = best.centroid
        r = math.sqrt(best.area / math.pi)
        return np.array([c.x, c.y, zat(c.x, c.y)]), max(r, 15.0)
    raise ValueError(f"no target called {target!r}: use 'centre', a view name, a building name, [x, y] or "
                     f"{{'lonlat': [lon, lat]}}")


def _ease(t, on=True):
    return t * t * (3 - 2 * t) if on else t


def _view(views, name):
    for v in views:
        if v["name"] == name:
            return v
    raise ValueError(f"no view called {name!r}; views: {', '.join(v['name'] for v in views)}")


def make_shot(layout: dict, views: list, spec: dict) -> dict:
    """Frames ({loc, look_at, lens}, in the place's metres, Z up) for a shot spec."""
    zat = _ground(layout)
    fps = float(spec.get("fps", 24))
    frames = []
    cam = None   # [loc, look_at, lens]

    def emit(fn, seconds, ease=True):
        n = max(1, int(round(seconds * fps)))
        for k in range(1, n + 1):
            t = _ease(k / n, ease)
            loc, look, lens = fn(t)
            frames.append({"loc": [round(float(v), 3) for v in loc],
                           "look_at": [round(float(v), 3) for v in look], "lens": round(float(lens), 2)})
        last = frames[-1]
        return [np.array(last["loc"]), np.array(last["look_at"]), last["lens"]]

    for mv in spec["moves"]:
        kind = mv.get("move")
        secs = float(mv.get("seconds", 3.0))
        ease = mv.get("ease", True)
        if kind == "start" or cam is None:
            if mv.get("at"):
                v = _view(views, mv["at"])
                cam = [np.array(v["loc"], float), np.array(v["look_at"], float), float(mv.get("lens", v.get("lens", 28)))]
            else:
                p, size = resolve(layout, views, mv.get("target", "centre"))
                h = float(mv.get("height", size * 1.5))
                loc = p + np.array([-size * 1.2, -size * 1.6, h])
                cam = [loc, p.copy(), float(mv.get("lens", 28))]
            frames.append({"loc": cam[0].round(3).tolist(), "look_at": cam[1].round(3).tolist(), "lens": cam[2]})
            if kind == "start":
                continue
        loc0, look0, lens0 = cam
        lens1 = float(mv.get("lens", lens0))
        if kind == "hold":
            cam = emit(lambda t: (loc0, look0, lens0), secs, False)
        elif kind == "rise":
            gz = zat(*loc0[:2])
            top = gz + float(mv.get("height", 200.0))
            fwd = look0[:2] - loc0[:2]
            fwd = fwd / (np.linalg.norm(fwd) or 1.0)
            reach = float(mv.get("look_ahead", 60.0))

            def f(t):
                z = loc0[2] + (top - loc0[2]) * t
                # the gaze slides from ahead to the ground just in front, so the view tips down
                ahead = (1 - t) * reach + t * max(20.0, (z - gz) * 1.1)   # ends about 40 degrees down
                look = np.r_[loc0[:2] + fwd * ahead, gz + (look0[2] - gz) * (1 - t)]
                return np.r_[loc0[:2], z], look, lens0 + (lens1 - lens0) * t
            cam = emit(f, secs, ease)
        elif kind == "fly_to":
            p, _ = resolve(layout, views, mv["target"])
            h = float(mv.get("height", loc0[2] - zat(*loc0[:2])))
            # stop short of the target so it is seen at an angle, not from straight above
            end = np.r_[p[:2] - (p[:2] - loc0[:2]) / (np.linalg.norm(p[:2] - loc0[:2]) or 1) * h * 0.9, p[2] + h]

            def f(t):
                loc = loc0 + (end - loc0) * t
                look = look0 + (p - look0) * t
                return loc, look, lens0 + (lens1 - lens0) * t
            cam = emit(f, secs, ease)
        elif kind == "orbit":
            p = resolve(layout, views, mv["target"])[0] if mv.get("target") else look0
            r0 = float(np.linalg.norm(loc0[:2] - p[:2])) or 100.0
            r1 = float(mv.get("radius", r0))
            h0 = loc0[2] - p[2]
            h1 = float(mv.get("height", h0))
            a0 = math.atan2(loc0[1] - p[1], loc0[0] - p[0])
            span = math.radians(float(mv.get("degrees", 360.0)))

            def f(t):
                a = a0 + span * t
                r = r0 + (r1 - r0) * t
                loc = np.array([p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2] + h0 + (h1 - h0) * t])
                look = look0 + (p - look0) * min(1.0, t * 4)
                return loc, look, lens0 + (lens1 - lens0) * t
            cam = emit(f, secs, ease)
        elif kind == "push":
            d = look0 - loc0
            dist = float(mv.get("distance", np.linalg.norm(d) * 0.5))
            u = d / (np.linalg.norm(d) or 1.0)
            cam = emit(lambda t: (loc0 + u * dist * t, look0, lens0 + (lens1 - lens0) * t), secs, ease)
        elif kind == "dive":
            if mv.get("to"):
                v = _view(views, mv["to"])
                end, endlook = np.array(v["loc"], float), np.array(v["look_at"], float)
                lens1 = float(mv.get("lens", v.get("lens", lens0)))
            else:
                p, size = resolve(layout, views, mv.get("target", "centre"))
                end, endlook = _landing(layout, p, size, loc0, float(mv.get("height", 6.0)), zat)

            def f(t):
                # come down fast at first and level out near the ground, like a drone landing
                tz = 1 - (1 - t) ** 2
                loc = np.r_[loc0[:2] + (end[:2] - loc0[:2]) * t, loc0[2] + (end[2] - loc0[2]) * tz]
                look = look0 + (endlook - look0) * t
                return loc, look, lens0 + (lens1 - lens0) * t
            cam = emit(f, secs, ease)
        elif kind == "along":
            line = None
            for rl in layout["road_lines"]:
                if str(rl.get("name") or "").lower() == str(mv.get("road", "")).lower():
                    g = LineString(rl["coords"])
                    line = g if line is None or g.length > line.length else line
            if line is None:
                raise ValueError(f"no road called {mv.get('road')!r}")
            x0, y0, x1, y1 = layout["frame"]
            inside = line.intersection(Polygon([(x0 + 30, y0 + 30), (x1 - 30, y0 + 30), (x1 - 30, y1 - 30), (x0 + 30, y1 - 30)]))
            parts = [g for g in getattr(inside, "geoms", [inside]) if g.geom_type == "LineString" and not g.is_empty]
            if not parts:
                raise ValueError(f"{mv.get('road')!r} does not run through the place")
            line = max(parts, key=lambda g: g.length)
            h = float(mv.get("height", 25.0))

            def f(t):
                q = line.interpolate(t * line.length)
                a = line.interpolate(min(line.length, t * line.length + 40))
                loc = np.array([q.x, q.y, zat(q.x, q.y) + h])
                look = np.array([a.x, a.y, zat(a.x, a.y) + h * 0.4])
                w = min(1.0, t / 0.15)   # ease from where the camera was onto the road
                return loc0 + (loc - loc0) * w, look0 + (look - look0) * w, lens0 + (lens1 - lens0) * t
            cam = emit(f, secs, ease)
        elif kind == "keys":
            keys = mv["keys"]
            pts = [loc0] + [np.array(k["loc"], float) for k in keys]
            looks = [look0] + [np.array(k["look_at"], float) for k in keys]
            lenses = [lens0] + [float(k.get("lens", lens0)) for k in keys]

            def f(t):
                u = t * (len(pts) - 1)
                i = min(int(u), len(pts) - 2)
                w = u - i
                return pts[i] + (pts[i + 1] - pts[i]) * w, looks[i] + (looks[i + 1] - looks[i]) * w, \
                    lenses[i] + (lenses[i + 1] - lenses[i]) * w
            cam = emit(f, secs, ease)
        else:
            raise ValueError(f"unknown move {kind!r}")
    # never under the ground
    for fr in frames:
        g = zat(fr["loc"][0], fr["loc"][1])
        fr["loc"][2] = max(fr["loc"][2], g + 1.2)
    return {"name": spec.get("name", "shot"), "fps": fps, "seconds": len(frames) / fps, "frames": frames}


def preset(name: str, layout: dict, views: list, target=None, seconds: float = 14.0) -> dict:
    """A ready shot by name."""
    x0, y0, x1, y1 = layout["frame"]
    R = max(x1 - x0, y1 - y0)
    if target is None:
        fronts = [v["name"] for v in views if v["name"].startswith("front_")]
        target = fronts[0] if fronts else "centre"
    street = next((v["name"] for v in views if v["name"].startswith("street_")), None)
    k = seconds / 14.0
    if name == "rise_and_dive":
        start = {"move": "start", "at": street} if street else {"move": "start", "target": "centre", "height": 2.0}
        moves = [start, {"move": "hold", "seconds": 0.8 * k},
                 {"move": "rise", "height": min(260.0, R * 0.45), "seconds": 4.0 * k, "lens": 24},
                 {"move": "fly_to", "target": target, "seconds": 4.0 * k},
                 {"move": "dive", "target": target, "seconds": 4.2 * k},
                 {"move": "hold", "seconds": 1.0 * k}]
    elif name == "orbit":
        moves = [{"move": "start", "target": target, "height": min(120.0, R * 0.2)},
                 {"move": "orbit", "degrees": 300, "seconds": seconds}]
    elif name == "reveal":
        start = {"move": "start", "at": street} if street else {"move": "start", "target": "centre", "height": 2.0}
        moves = [start, {"move": "rise", "height": R * 0.4, "seconds": seconds * 0.7, "lens": 22},
                 {"move": "push", "distance": -R * 0.2, "seconds": seconds * 0.3}]
    elif name == "flyover":
        main = [r for r in layout["road_lines"] if r.get("name") and r["class"] in ("motorway", "trunk", "primary", "secondary")]
        if not main:
            raise ValueError("no named main road for a flyover: try rise_and_dive or orbit")
        road = max(main, key=lambda r: LineString(r["coords"]).length)["name"]
        moves = [{"move": "start", "target": "centre", "height": 60.0},
                 {"move": "along", "road": road, "height": 30.0, "seconds": seconds}]
    else:
        raise ValueError(f"unknown preset {name!r}: rise_and_dive, orbit, reveal, flyover")
    return {"name": name, "fps": 24, "moves": moves}
