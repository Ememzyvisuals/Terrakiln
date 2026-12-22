"""The traffic rules every Terrakiln player runs, in plain Python (no numpy), so the same file
works inside Unreal's editor Python, in tests, and as the reference the Godot, Unity and three.js
players follow line for line.

Rules, per step:
  1. A vehicle wants its lane's speed (times its own factor, 0.8 to 1.0).
  2. It keeps a safe gap to whatever is ahead: the next vehicle on its lane, or on the lanes it will
     take next (looking up to 60 m ahead). Safe speed = (gap - 2 m) / 1.2 s.
  3. At a junction, the first vehicle at a stop line crosses when its path through the junction
     does not cross the path of anyone already crossing (traffic.json lists, for each junction
     lane, the junction lanes it crosses or merges with), when the road beyond has room for it and
     for everyone already heading there (so nobody is ever left standing inside a junction), and
     when nobody who has waited longer needs a crossing path (and has room to take it) or the same
     road beyond. Opposite straight-on flows and turns that do not cross go together; the longest
     wait goes next, so no road waits for ever.
  4. Vehicles pick their way at random, lane by lane; through a junction the whole way is picked
     before they cross. A lane with no next lanes is the edge of the place: the vehicle comes back
     in at a free lane start. Held at a stop line for 15 s, a driver may pick another way; held for
     two minutes (a jam closed in on itself), it leaves and comes back in at a free lane start.
  5. Trains run their line end to end, wait 20 s, and run back.
"""
from __future__ import annotations

import math
import random

GAP_MIN = 2.0          # metres kept to the vehicle ahead when stopped
HEADWAY = 1.2          # seconds of gap kept at speed
ACCEL = 2.5            # m/s^2
LOOK = 60.0            # metres looked ahead along the next lanes
STOP_ZONE = 18.0       # a vehicle this close to a stop line asks to cross
TRAIN_DWELL = 20.0
REPLAN_AFTER = 15.0    # seconds held at a stop line before a driver may pick another way
REPLAN_EVERY = 10.0    # ... about this often
GIVE_UP_AFTER = 120.0  # seconds held before a vehicle leaves and comes back in elsewhere


class Lane:
    __slots__ = ("id", "pts", "cum", "len", "speed", "next", "stop", "junction", "cls", "cars",
                 "conflicts")

    def __init__(self, d):
        p = d["pts"]
        self.id = d["id"]
        self.pts = [(p[i], p[i + 1], p[i + 2]) for i in range(0, len(p), 3)]
        self.cum = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[2] - a[2]))
        self.len = self.cum[-1]
        self.speed = d["speed"]
        self.next = list(d["next"])
        self.stop = d["stop"]
        self.junction = d["junction"]
        self.cls = d["class"]
        self.cars = []      # vehicles on this lane, any order
        self.conflicts = set(d.get("conflicts", ()))

    def at(self, s):
        """Position (glTF metres) and heading (radians about Y, 0 = +X) at s metres along."""
        s = min(max(s, 0.0), self.len)
        lo, hi = 0, len(self.cum) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            if self.cum[m] <= s:
                lo = m
            else:
                hi = m
        a, b = self.pts[lo], self.pts[hi]
        seg = self.cum[hi] - self.cum[lo] or 1.0
        t = (s - self.cum[lo]) / seg
        pos = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
        return pos, math.atan2(-(b[2] - a[2]), b[0] - a[0])


class Vehicle:
    __slots__ = ("model", "lane", "s", "v", "length", "factor", "route", "waiting", "granted")

    def __init__(self, model, lane, s, length, factor):
        self.model, self.lane, self.s, self.length, self.factor = model, lane, s, length, factor
        self.v = 0.0
        self.route = []         # the lanes it will take next, in order (through a junction: all of them)
        self.waiting = 0.0
        self.granted = False    # at a stop line and allowed to cross

    @property
    def plan(self):
        return self.route[0] if self.route else None


class Train:
    __slots__ = ("lane", "cars", "car_length", "speed", "s", "dir", "dwell", "v")

    def __init__(self, d):
        self.lane = Lane({"id": -1, "pts": d["pts"], "speed": d["speed"], "next": [], "stop": False,
                          "junction": -1, "class": "rail"})
        self.cars, self.car_length, self.speed = d["cars"], d["car_length"], d["speed"]
        span = len(self.cars) * (self.car_length + 0.6)
        self.s = min(max(d.get("s", 0.0), span), self.lane.len)
        self.dir, self.dwell, self.v = 1, 0.0, 0.0

    def poses(self):
        """(model, position, heading) of each car, the first car at s."""
        out = []
        for k, m in enumerate(self.cars):
            s = self.s - self.dir * (k + 0.5) * (self.car_length + 0.6)
            p, h = self.lane.at(s)
            out.append((m, p, h if self.dir > 0 else h + math.pi))
        return out


class Traffic:
    def __init__(self, doc: dict, seed: int = 7):
        self.rng = random.Random(seed)
        self.lanes = {d["id"]: Lane(d) for d in doc["lanes"]}
        self.cars = []
        for d in doc.get("vehicles", []):
            ln = self.lanes.get(d["lane"])
            if ln is None:
                continue
            v = Vehicle(d["model"], ln, d["s"], d["length"], 0.8 + 0.2 * self.rng.random())
            ln.cars.append(v)
            self._plan(v)
            self.cars.append(v)
        self.trains = [Train(t) for t in doc.get("trains", [])]
        self.starts = [ln for ln in self.lanes.values() if ln.cls != "connector" and ln.len > 15]
        self._claimed = set()     # junction lanes in use or promised this step
        self._reserved = {}       # exit lane id -> metres promised to vehicles crossing toward it
        self._urgent = []         # (waiting, path lane ids, vehicle) of the front vehicles waiting

    # ------------------------------------------------------------------
    def _plan(self, v):
        """Fill v.route: the next lane, and through a junction every lane up to the one beyond."""
        if v.route:
            return
        ln = v.lane
        for _ in range(12):
            if not ln.next:
                break
            ln = self.lanes[self.rng.choice(ln.next)]
            v.route.append(ln)
            if ln.junction < 0:
                break

    def _path(self, v):
        """The junction lanes v will cross next."""
        out = []
        for ln in v.route:
            if ln.junction < 0:
                break
            out.append(ln)
        return out

    def _exit_of(self, v):
        for ln in v.route:
            if ln.junction < 0:
                return ln
        return None

    def _ahead(self, v):
        """Distance from v's front to the back of whatever is ahead (or LOOK)."""
        best = LOOK
        front = v.s + v.length / 2
        for o in v.lane.cars:
            if o is not v and o.s > v.s:
                best = min(best, o.s - o.length / 2 - front)
        if best < LOOK:
            return best
        dist = v.lane.len - front
        for ln in v.route:
            if dist >= LOOK:
                break
            for o in ln.cars:
                best = min(best, dist + o.s - o.length / 2)
            if best < LOOK:
                return best
            dist += ln.len
        return best

    def _room_after(self, v):
        """Whether the road beyond the junction has room for v and for every vehicle already
        crossing toward it, so nobody is ever left standing inside a junction (no gridlock)."""
        ex = self._exit_of(v)
        if ex is None:
            return True
        need = self._reserved.get(ex.id, 0.0) + v.length + GAP_MIN
        free, d, ln, hops = LOOK, 0.0, ex, 0
        while ln is not None and d < need and hops < 6:
            for o in ln.cars:
                if o.lane.junction < 0:
                    free = min(free, d + o.s - o.length / 2)
            if free < LOOK:
                break
            d += ln.len
            ln = self.lanes[ln.next[0]] if ln.next and self.lanes[ln.next[0]].junction < 0 else None
            hops += 1
        return free >= need

    @staticmethod
    def _crosses(path, ids):
        return any(ln.conflicts & ids for ln in path)

    def _may_go(self, v):
        """Whether v, the front vehicle at its stop line, may cross the junction now."""
        if v.granted:
            return True
        path = self._path(v)
        if not path:
            return True
        if not self._room_after(v):
            return False
        if self._crosses(path, self._claimed):
            return False
        # whoever has waited longer goes first: before anyone whose path crosses theirs (when they
        # have room to go), and before anyone heading for the same road beyond (always)
        ex = self._exit_of(v)
        exid = ex.id if ex is not None else -1
        for w, uids, uex, uroom, u in self._urgent:
            if u is not v and w > v.waiting + 0.5 and ((uroom and self._crosses(path, uids)) or uex == exid):
                return False
        v.granted = True
        self._claimed |= {ln.id for ln in path}
        if ex is not None:
            self._reserved[ex.id] = self._reserved.get(ex.id, 0.0) + v.length + GAP_MIN
        return True

    def _at_line(self, v):
        """Whether v is the front vehicle near a stop line, about to enter a junction."""
        ln = v.lane
        if not ln.stop or ln.len - v.s > STOP_ZONE or not v.route or v.route[0].junction < 0:
            return False
        return not any(o is not v and o.s > v.s for o in ln.cars)

    def _respawn(self, v):
        for _ in range(20):
            ln = self.rng.choice(self.starts)
            if all(o.s - o.length / 2 > v.length + 6 for o in ln.cars):
                v.lane.cars.remove(v)
                v.lane, v.s, v.v, v.route, v.granted = ln, v.length / 2 + 0.5, ln.speed * 0.5, [], False
                ln.cars.append(v)
                self._plan(v)
                return True
        return False

    def step(self, dt: float):
        # what the junctions hold this step: lanes in use or promised, room promised beyond them,
        # and who is waiting at a stop line
        self._claimed, self._reserved, self._urgent = set(), {}, []
        for v in self.cars:
            inside = v.lane.junction >= 0
            if inside or v.granted:
                if inside:
                    self._claimed.add(v.lane.id)
                self._claimed |= {ln.id for ln in self._path(v)}
                ex = self._exit_of(v)
                if ex is not None:
                    self._reserved[ex.id] = self._reserved.get(ex.id, 0.0) + v.length + GAP_MIN
            elif self._at_line(v):
                ex = self._exit_of(v)
                self._urgent.append((v.waiting, {ln.id for ln in self._path(v)}, ex.id if ex else -1,
                                     self._room_after(v), v))
        for v in self.cars:
            gap = self._ahead(v)
            if self._at_line(v) and not self._may_go(v):
                gap = min(gap, v.lane.len - (v.s + v.length / 2))
                # a driver held up for long takes another way; one stuck for minutes (a jam closed
                # in on itself) leaves and comes back in elsewhere, so traffic never locks for good
                if v.waiting > REPLAN_AFTER and self.rng.random() < dt / REPLAN_EVERY:
                    v.route = []
                    self._plan(v)
                if v.waiting > GIVE_UP_AFTER and self._respawn(v):
                    v.waiting = 0.0
                    continue
            safe = max(0.0, gap - GAP_MIN) / HEADWAY
            v.v = max(0.0, min(v.v + ACCEL * dt, v.lane.speed * v.factor, safe))
            v.waiting = v.waiting + dt if v.v < 0.1 else 0.0
            v.s += v.v * dt
            if v.s >= v.lane.len:
                if not v.route:
                    if not self._respawn(v):
                        v.s, v.v = v.lane.len, 0.0
                    continue
                v.lane.cars.remove(v)
                v.s -= v.lane.len
                v.lane = v.route.pop(0)
                v.lane.cars.append(v)
                if v.lane.junction < 0:
                    v.granted = False
                self._plan(v)
        for t in self.trains:
            span = len(t.cars) * (t.car_length + 0.6)
            if t.dwell > 0:
                t.dwell -= dt
                if t.dwell <= 0:          # the back car leads the way back
                    t.s -= t.dir * span
                    t.dir = -t.dir
                continue
            t.v = min(t.v + 1.0 * dt, t.speed)
            t.s += t.dir * t.v * dt
            end = t.lane.len if t.dir > 0 else 0.0
            if (t.s - end) * t.dir >= 0:
                t.s, t.v, t.dwell = end, 0.0, TRAIN_DWELL

    def poses(self):
        """[(model, (x, y, z), heading)] for every vehicle and train car."""
        out = []
        for v in self.cars:
            p, h = v.lane.at(v.s)
            out.append((v.model, p, h))
        for t in self.trains:
            out += t.poses()
        return out
