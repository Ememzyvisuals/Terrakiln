// Moving traffic for three.js (and any JavaScript engine): cars, buses and trains driving the lanes
// in traffic.json. The same rules as terrakiln/traffic_sim.py, the reference every kit follows:
// keep a safe gap to the vehicle ahead; at a junction cross only when your path does not cross
// anyone already crossing, the road beyond has room, and nobody who waited longer needs the way;
// pick the way at random; come back in at a free lane start at the edge of the place. Trains run
// their line, wait and run back.
//
//   const traffic = new Traffic(await (await fetch('traffic.json')).json());
//   // every frame:
//   traffic.step(Math.min(dt, 0.05));
//   traffic.forEachPose((index, model, x, y, z, heading) => { ... });   // glTF metres, heading about +Y
//
// With three.js the glTF axes are three's own, so a mesh takes position (x, y, z) and
// rotation.y = heading directly.

const GAP_MIN = 2.0, HEADWAY = 1.2, ACCEL = 2.5, LOOK = 60.0, STOP_ZONE = 18.0, TRAIN_DWELL = 20.0;
const REPLAN_AFTER = 15.0, REPLAN_EVERY = 10.0, GIVE_UP_AFTER = 120.0;

class Lane {
  constructor(d) {
    this.id = d.id; this.speed = d.speed; this.next = d.next || []; this.stop = !!d.stop;
    this.junction = d.junction; this.cls = d.class; this.cars = [];
    this.conflicts = new Set(d.conflicts || []);
    const p = d.pts, n = p.length / 3;
    this.pts = new Float64Array(p);
    this.cum = new Float64Array(n);
    for (let i = 1; i < n; i++)
      this.cum[i] = this.cum[i - 1] + Math.hypot(p[3 * i] - p[3 * i - 3], p[3 * i + 2] - p[3 * i - 1]);
    this.length = n ? this.cum[n - 1] : 0;
  }
  // [x, y, z, heading] at s metres along
  at(s, out) {
    s = Math.min(Math.max(s, 0), this.length);
    const c = this.cum, p = this.pts;
    let lo = 0, hi = c.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (c[m] <= s) lo = m; else hi = m; }
    const seg = c[hi] - c[lo], t = seg > 0 ? (s - c[lo]) / seg : 0;
    const a = 3 * lo, b = 3 * hi;
    out[0] = p[a] + (p[b] - p[a]) * t;
    out[1] = p[a + 1] + (p[b + 1] - p[a + 1]) * t;
    out[2] = p[a + 2] + (p[b + 2] - p[a + 2]) * t;
    out[3] = Math.atan2(-(p[b + 2] - p[a + 2]), p[b] - p[a]);
    return out;
  }
}

function rng(seed) {   // small seeded random, so a place drives the same way each load
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

export class Traffic {
  constructor(doc, seed = 7) {
    this.rand = rng(seed);
    this.lanes = new Map();
    for (const d of doc.lanes) this.lanes.set(d.id, new Lane(d));
    this.starts = [...this.lanes.values()].filter(ln => ln.cls !== 'connector' && ln.length > 15);
    this.cars = [];
    for (const d of doc.vehicles || []) {
      const ln = this.lanes.get(d.lane);
      if (!ln) continue;
      const c = { m: d.m ?? 0, model: d.model, lane: ln, s: d.s, v: 0, length: d.length,
                  factor: 0.8 + 0.2 * this.rand(), route: [], waiting: 0, granted: false };
      ln.cars.push(c);
      this._plan(c);
      this.cars.push(c);
    }
    this.trains = (doc.trains || []).map(d => {
      const lane = new Lane({ id: -1, pts: d.pts, speed: d.speed, next: [], stop: false, junction: -1, class: 'rail' });
      const n = d.cars.length, span = n * (d.car_length + 0.6);
      return { lane, m: d.m ?? 0, model: d.cars[0], n, carLength: d.car_length, speed: d.speed,
               s: Math.min(Math.max(d.s || 0, span), lane.length), dir: 1, dwell: 0, v: 0 };
    });
    this.claimed = new Set();   // junction lanes in use or promised this step
    this.reserved = new Map();  // exit lane id -> metres promised to vehicles crossing toward it
    this.urgent = [];           // front vehicles waiting at stop lines
    this._tmp = [0, 0, 0, 0];
  }

  get count() { return this.cars.length + this.trains.reduce((k, t) => k + t.n, 0); }

  // fill c.route: the next lane, and through a junction every lane up to the one beyond
  _plan(c) {
    if (c.route.length) return;
    let ln = c.lane;
    for (let i = 0; i < 12 && ln.next.length; i++) {
      ln = this.lanes.get(ln.next[Math.floor(this.rand() * ln.next.length)]);
      c.route.push(ln);
      if (ln.junction < 0) break;
    }
  }

  _path(c) {
    const out = [];
    for (const ln of c.route) { if (ln.junction < 0) break; out.push(ln); }
    return out;
  }

  _exit(c) { return c.route.find(ln => ln.junction < 0) || null; }

  _ahead(c) {
    let best = LOOK;
    const front = c.s + c.length / 2;
    for (const o of c.lane.cars) if (o !== c && o.s > c.s) best = Math.min(best, o.s - o.length / 2 - front);
    if (best < LOOK) return best;
    let dist = c.lane.length - front;
    for (const ln of c.route) {
      if (dist >= LOOK) break;
      for (const o of ln.cars) best = Math.min(best, dist + o.s - o.length / 2);
      if (best < LOOK) return best;
      dist += ln.length;
    }
    return best;
  }

  // room beyond the junction for c and everyone already heading there (no gridlock)
  _roomAfter(c) {
    const ex = this._exit(c);
    if (!ex) return true;
    const need = (this.reserved.get(ex.id) || 0) + c.length + GAP_MIN;
    let free = LOOK, d = 0, ln = ex;
    for (let hops = 0; ln && d < need && hops < 6; hops++) {
      for (const o of ln.cars) if (o.lane.junction < 0) free = Math.min(free, d + o.s - o.length / 2);
      if (free < LOOK) break;
      d += ln.length;
      const nx = ln.next.length ? this.lanes.get(ln.next[0]) : null;
      ln = nx && nx.junction < 0 ? nx : null;
    }
    return free >= need;
  }

  _crosses(path, ids) {
    for (const ln of path) for (const x of ln.conflicts) if (ids.has(x)) return true;
    return false;
  }

  _atLine(c) {
    const ln = c.lane;
    if (!ln.stop || ln.length - c.s > STOP_ZONE || !c.route.length || c.route[0].junction < 0) return false;
    return !ln.cars.some(o => o !== c && o.s > c.s);
  }

  _mayGo(c) {
    if (c.granted) return true;
    const path = this._path(c);
    if (!path.length) return true;
    if (!this._roomAfter(c)) return false;
    if (this._crosses(path, this.claimed)) return false;
    const ex = this._exit(c), exid = ex ? ex.id : -1;
    // whoever waited longer goes first: before a crossing path (when they have room), before the same road beyond
    for (const u of this.urgent)
      if (u.c !== c && u.w > c.waiting + 0.5 && ((u.room && this._crosses(path, u.ids)) || u.exit === exid)) return false;
    c.granted = true;
    for (const ln of path) this.claimed.add(ln.id);
    if (ex) this.reserved.set(ex.id, (this.reserved.get(ex.id) || 0) + c.length + GAP_MIN);
    return true;
  }

  _respawn(c) {
    for (let i = 0; i < 20 && this.starts.length; i++) {
      const ln = this.starts[Math.floor(this.rand() * this.starts.length)];
      if (ln.cars.some(o => o.s - o.length / 2 <= c.length + 6)) continue;
      c.lane.cars.splice(c.lane.cars.indexOf(c), 1);
      c.lane = ln; c.s = c.length / 2 + 0.5; c.v = ln.speed * 0.5; c.route = []; c.granted = false;
      ln.cars.push(c);
      this._plan(c);
      return true;
    }
    return false;
  }

  step(dt) {
    this.claimed = new Set(); this.reserved = new Map(); this.urgent = [];
    for (const c of this.cars) {
      const inside = c.lane.junction >= 0;
      if (inside || c.granted) {
        if (inside) this.claimed.add(c.lane.id);
        for (const ln of this._path(c)) this.claimed.add(ln.id);
        const ex = this._exit(c);
        if (ex) this.reserved.set(ex.id, (this.reserved.get(ex.id) || 0) + c.length + GAP_MIN);
      } else if (this._atLine(c)) {
        const ex = this._exit(c);
        this.urgent.push({ c, w: c.waiting, ids: new Set(this._path(c).map(ln => ln.id)), exit: ex ? ex.id : -1, room: this._roomAfter(c) });
      }
    }
    for (const c of this.cars) {
      let gap = this._ahead(c);
      if (this._atLine(c) && !this._mayGo(c)) {
        gap = Math.min(gap, c.lane.length - (c.s + c.length / 2));
        // held up for long: another way; stuck for minutes: leave and come back in elsewhere
        if (c.waiting > REPLAN_AFTER && this.rand() < dt / REPLAN_EVERY) { c.route = []; this._plan(c); }
        if (c.waiting > GIVE_UP_AFTER && this._respawn(c)) { c.waiting = 0; continue; }
      }
      const safe = Math.max(0, gap - GAP_MIN) / HEADWAY;
      c.v = Math.max(0, Math.min(c.v + ACCEL * dt, c.lane.speed * c.factor, safe));
      c.waiting = c.v < 0.1 ? c.waiting + dt : 0;
      c.s += c.v * dt;
      if (c.s < c.lane.length) continue;
      if (!c.route.length) {
        if (!this._respawn(c)) { c.s = c.lane.length; c.v = 0; }
        continue;
      }
      c.lane.cars.splice(c.lane.cars.indexOf(c), 1);
      c.s -= c.lane.length;
      c.lane = c.route.shift();
      c.lane.cars.push(c);
      if (c.lane.junction < 0) c.granted = false;
      this._plan(c);
    }
    for (const t of this.trains) {
      const span = t.n * (t.carLength + 0.6);
      if (t.dwell > 0) {
        t.dwell -= dt;
        if (t.dwell <= 0) { t.s -= t.dir * span; t.dir = -t.dir; }   // the back car leads the way back
        continue;
      }
      t.v = Math.min(t.v + dt, t.speed);
      t.s += t.dir * t.v * dt;
      const end = t.dir > 0 ? t.lane.length : 0;
      if ((t.s - end) * t.dir >= 0) { t.s = end; t.v = 0; t.dwell = TRAIN_DWELL; }
    }
  }

  // cb(index, model index, x, y, z, heading) for every vehicle, then every train car
  forEachPose(cb) {
    const o = this._tmp;
    let k = 0;
    for (const c of this.cars) { c.lane.at(c.s, o); cb(k++, c.m, o[0], o[1], o[2], o[3]); }
    for (const t of this.trains)
      for (let i = 0; i < t.n; i++) {
        t.lane.at(t.s - t.dir * (i + 0.5) * (t.carLength + 0.6), o);
        cb(k++, t.m, o[0], o[1], o[2], t.dir > 0 ? o[3] : o[3] + Math.PI);
      }
  }
}
