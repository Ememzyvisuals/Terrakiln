// Moving traffic on a Terrakiln place: cars, buses and trains driving the lanes in traffic.json.
//
// The same rules as terrakiln/traffic_sim.py (the reference every kit follows): keep a safe gap
// to the vehicle ahead; at a junction cross only when your path does not cross anyone already
// crossing, the road beyond has room, and nobody who waited longer needs the way; pick the way at
// random; come back in at a free lane start at the edge of the place. Trains run their line, wait
// and run back.
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Terrakiln
{
    [Serializable]
    public class LaneData
    {
        public int id;
        public float[] pts;
        public float speed;
        public int[] next;
        public bool stop;
        public int junction;
        public string @class;
        public int[] conflicts;
    }

    [Serializable] public class VehicleData { public string model; public int lane; public float s; public float length; public int m; }

    [Serializable]
    public class TrainData
    {
        public float[] pts;
        public string[] cars;
        public float car_length;
        public float speed;
        public float s;
        public int m;
    }

    [Serializable]
    public class TrafficDoc
    {
        public string format;
        public string side;
        public LaneData[] lanes;
        public VehicleData[] vehicles;
        public TrainData[] trains;
    }

    public class TerrakilnTraffic : MonoBehaviour
    {
        const float GapMin = 2f, Headway = 1.2f, Accel = 2.5f, Look = 60f, StopZone = 18f, TrainDwell = 20f;
        const float ReplanAfter = 15f, ReplanEvery = 10f, GiveUpAfter = 120f;

        public bool driving = true;

        class Lane
        {
            public int id, junction;
            public Vector3[] pts;
            public float[] cum;
            public float length, speed;
            public int[] next;
            public bool stop;
            public string cls;
            public readonly List<Car> cars = new List<Car>();
            public readonly HashSet<int> conflicts = new HashSet<int>();

            public Lane(LaneData d)
            {
                id = d.id; speed = d.speed; next = d.next ?? new int[0]; stop = d.stop; junction = d.junction; cls = d.@class;
                if (d.conflicts != null) foreach (var x in d.conflicts) conflicts.Add(x);
                int n = d.pts.Length / 3;
                pts = new Vector3[n];
                cum = new float[n];
                for (int i = 0; i < n; i++)
                {
                    pts[i] = new Vector3(d.pts[3 * i], d.pts[3 * i + 1], d.pts[3 * i + 2]);
                    if (i > 0) cum[i] = cum[i - 1] + new Vector2(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z).magnitude;
                }
                length = n > 0 ? cum[n - 1] : 0f;
            }

            /// <summary>Position (glTF metres) and heading (radians about up, 0 = +X) at s metres along.</summary>
            public void At(float s, out Vector3 pos, out float heading)
            {
                s = Mathf.Clamp(s, 0f, length);
                int lo = 0, hi = cum.Length - 1;
                while (hi - lo > 1) { int m = (lo + hi) / 2; if (cum[m] <= s) lo = m; else hi = m; }
                var a = pts[lo]; var b = pts[hi];
                float seg = cum[hi] - cum[lo];
                pos = Vector3.Lerp(a, b, seg > 0 ? (s - cum[lo]) / seg : 0f);
                heading = Mathf.Atan2(-(b.z - a.z), b.x - a.x);
            }
        }

        class Car
        {
            public int m;
            public Lane lane;
            public readonly List<Lane> route = new List<Lane>();   // next lanes; through a junction all of them
            public float s, v, length, factor, waiting;
            public bool granted;
            public Transform t;
        }

        class Train
        {
            public Lane lane;
            public int m, n, dir = 1;
            public float carLength, speed, s, dwell, v;
            public Transform[] t;
        }

        class Waiter { public Car c; public float w; public HashSet<int> ids; public int exit; public bool room; }

        TerrakilnWorld _world;
        readonly Dictionary<int, Lane> _lanes = new Dictionary<int, Lane>();
        readonly List<Car> _cars = new List<Car>();
        readonly List<Train> _trains = new List<Train>();
        readonly List<Lane> _starts = new List<Lane>();
        readonly HashSet<int> _claimed = new HashSet<int>();           // junction lanes in use or promised
        readonly Dictionary<int, float> _reserved = new Dictionary<int, float>();   // room promised beyond
        readonly List<Waiter> _urgent = new List<Waiter>();
        System.Random _rng = new System.Random(7);
        bool _ready;

        IEnumerator Start()
        {
            _world = GetComponent<TerrakilnWorld>();
            if (_world == null) _world = FindFirstObjectByType<TerrakilnWorld>();
            if (_world == null) yield break;
            while (!_world.Ready) yield return null;
            if (string.IsNullOrEmpty(_world.Meta.traffic)) yield break;
            var task = TerrakilnWorld.ReadText(_world.Url(_world.Meta.traffic));
            while (!task.IsCompleted) yield return null;
            if (task.Result == null) yield break;
            Setup(JsonUtility.FromJson<TrafficDoc>(task.Result));
        }

        void Setup(TrafficDoc doc)
        {
            var holder = new GameObject("Traffic").transform;
            holder.SetParent(transform, false);
            foreach (var d in doc.lanes) _lanes[d.id] = new Lane(d);
            foreach (var ln in _lanes.Values) if (ln.cls != "connector" && ln.length > 15f) _starts.Add(ln);
            foreach (var d in doc.vehicles ?? new VehicleData[0])
            {
                if (!_lanes.TryGetValue(d.lane, out var ln) || !HasModel(d.m)) continue;
                var c = new Car { m = d.m, lane = ln, s = d.s, length = d.length, factor = 0.8f + 0.2f * (float)_rng.NextDouble() };
                c.t = Spawn(d.m, holder);
                ln.cars.Add(c);
                Plan(c);
                _cars.Add(c);
            }
            foreach (var d in doc.trains ?? new TrainData[0])
            {
                if (!HasModel(d.m)) continue;
                var tr = new Train
                {
                    lane = new Lane(new LaneData { id = -1, pts = d.pts, speed = d.speed, next = new int[0], junction = -1, @class = "rail" }),
                    m = d.m, n = d.cars.Length, carLength = d.car_length, speed = d.speed
                };
                tr.s = Mathf.Clamp(d.s, tr.n * (tr.carLength + 0.6f), tr.lane.length);
                tr.t = new Transform[tr.n];
                for (int i = 0; i < tr.n; i++) tr.t[i] = Spawn(d.m, holder);
                _trains.Add(tr);
            }
            _ready = true;
            Debug.Log($"Terrakiln traffic: {_lanes.Count} lanes, {_cars.Count} vehicles, {_trains.Count} trains");
        }

        bool HasModel(int m) => m >= 0 && m < _world.Templates.Length && _world.Templates[m] != null;

        Transform Spawn(int m, Transform parent)
        {
            var go = Instantiate(_world.Templates[m], parent);
            go.SetActive(true);
            return go.transform;
        }

        // the next lane, and through a junction every lane up to the one beyond
        void Plan(Car c)
        {
            if (c.route.Count > 0) return;
            var ln = c.lane;
            for (int i = 0; i < 12 && ln.next.Length > 0; i++)
            {
                ln = _lanes[ln.next[_rng.Next(ln.next.Length)]];
                c.route.Add(ln);
                if (ln.junction < 0) break;
            }
        }

        List<Lane> Path(Car c)
        {
            var o = new List<Lane>();
            foreach (var ln in c.route) { if (ln.junction < 0) break; o.Add(ln); }
            return o;
        }

        Lane Exit(Car c)
        {
            foreach (var ln in c.route) if (ln.junction < 0) return ln;
            return null;
        }

        float Ahead(Car c)
        {
            float best = Look, front = c.s + c.length / 2f;
            foreach (var o in c.lane.cars)
                if (o != c && o.s > c.s) best = Mathf.Min(best, o.s - o.length / 2f - front);
            if (best < Look) return best;
            float dist = c.lane.length - front;
            foreach (var ln in c.route)
            {
                if (dist >= Look) break;
                foreach (var o in ln.cars) best = Mathf.Min(best, dist + o.s - o.length / 2f);
                if (best < Look) return best;
                dist += ln.length;
            }
            return best;
        }

        // room beyond the junction for c and everyone already heading there (no gridlock)
        bool RoomAfter(Car c)
        {
            var ex = Exit(c);
            if (ex == null) return true;
            _reserved.TryGetValue(ex.id, out var r);
            float need = r + c.length + GapMin, free = Look, d = 0f;
            var ln = ex;
            for (int hops = 0; ln != null && d < need && hops < 6; hops++)
            {
                foreach (var o in ln.cars) if (o.lane.junction < 0) free = Mathf.Min(free, d + o.s - o.length / 2f);
                if (free < Look) break;
                d += ln.length;
                var nx = ln.next.Length > 0 ? _lanes[ln.next[0]] : null;
                ln = nx != null && nx.junction < 0 ? nx : null;
            }
            return free >= need;
        }

        static bool Crosses(List<Lane> path, HashSet<int> ids)
        {
            foreach (var ln in path) foreach (var x in ln.conflicts) if (ids.Contains(x)) return true;
            return false;
        }

        bool AtLine(Car c)
        {
            var ln = c.lane;
            if (!ln.stop || ln.length - c.s > StopZone || c.route.Count == 0 || c.route[0].junction < 0) return false;
            foreach (var o in ln.cars) if (o != c && o.s > c.s) return false;
            return true;
        }

        bool MayGo(Car c)
        {
            if (c.granted) return true;
            var path = Path(c);
            if (path.Count == 0) return true;
            if (!RoomAfter(c)) return false;
            if (Crosses(path, _claimed)) return false;
            var ex = Exit(c);
            int exid = ex != null ? ex.id : -1;
            // whoever waited longer goes first: before a crossing path (when they have room), before the same road beyond
            foreach (var u in _urgent)
                if (u.c != c && u.w > c.waiting + 0.5f && ((u.room && Crosses(path, u.ids)) || u.exit == exid)) return false;
            c.granted = true;
            foreach (var ln in path) _claimed.Add(ln.id);
            if (ex != null) { _reserved.TryGetValue(ex.id, out var r); _reserved[ex.id] = r + c.length + GapMin; }
            return true;
        }

        bool Respawn(Car c)
        {
            if (_starts.Count == 0) return false;
            for (int i = 0; i < 20; i++)
            {
                var ln = _starts[_rng.Next(_starts.Count)];
                bool free = true;
                foreach (var o in ln.cars) if (o.s - o.length / 2f <= c.length + 6f) free = false;
                if (!free) continue;
                c.lane.cars.Remove(c);
                c.lane = ln;
                c.s = c.length / 2f + 0.5f;
                c.v = ln.speed * 0.5f;
                c.route.Clear();
                c.granted = false;
                ln.cars.Add(c);
                Plan(c);
                return true;
            }
            return false;
        }

        public void Step(float dt)
        {
            _claimed.Clear(); _reserved.Clear(); _urgent.Clear();
            foreach (var c in _cars)
            {
                bool inside = c.lane.junction >= 0;
                if (inside || c.granted)
                {
                    if (inside) _claimed.Add(c.lane.id);
                    foreach (var ln in Path(c)) _claimed.Add(ln.id);
                    var ex = Exit(c);
                    if (ex != null) { _reserved.TryGetValue(ex.id, out var r); _reserved[ex.id] = r + c.length + GapMin; }
                }
                else if (AtLine(c))
                {
                    var ids = new HashSet<int>();
                    foreach (var ln in Path(c)) ids.Add(ln.id);
                    var ex = Exit(c);
                    _urgent.Add(new Waiter { c = c, w = c.waiting, ids = ids, exit = ex != null ? ex.id : -1, room = RoomAfter(c) });
                }
            }
            foreach (var c in _cars)
            {
                float gap = Ahead(c);
                if (AtLine(c) && !MayGo(c))
                {
                    gap = Mathf.Min(gap, c.lane.length - (c.s + c.length / 2f));
                    // held up for long: another way; stuck for minutes: leave and come back in elsewhere
                    if (c.waiting > ReplanAfter && _rng.NextDouble() < dt / ReplanEvery) { c.route.Clear(); Plan(c); }
                    if (c.waiting > GiveUpAfter && Respawn(c)) { c.waiting = 0f; continue; }
                }
                float safe = Mathf.Max(0f, gap - GapMin) / Headway;
                c.v = Mathf.Max(0f, Mathf.Min(Mathf.Min(c.v + Accel * dt, c.lane.speed * c.factor), safe));
                c.waiting = c.v < 0.1f ? c.waiting + dt : 0f;
                c.s += c.v * dt;
                if (c.s < c.lane.length) continue;
                if (c.route.Count == 0)
                {
                    if (!Respawn(c)) { c.s = c.lane.length; c.v = 0f; }
                    continue;
                }
                c.lane.cars.Remove(c);
                c.s -= c.lane.length;
                c.lane = c.route[0];
                c.route.RemoveAt(0);
                c.lane.cars.Add(c);
                if (c.lane.junction < 0) c.granted = false;
                Plan(c);
            }
            foreach (var t in _trains)
            {
                float span = t.n * (t.carLength + 0.6f);
                if (t.dwell > 0f)
                {
                    t.dwell -= dt;
                    if (t.dwell <= 0f) { t.s -= t.dir * span; t.dir = -t.dir; }   // the back car leads the way back
                    continue;
                }
                t.v = Mathf.Min(t.v + dt, t.speed);
                t.s += t.dir * t.v * dt;
                float end = t.dir > 0 ? t.lane.length : 0f;
                if ((t.s - end) * t.dir >= 0f) { t.s = end; t.v = 0f; t.dwell = TrainDwell; }
            }
        }

        void Put(Transform tr, Vector3 p, float heading)
        {
            tr.position = _world.ToUnity(new[] { p.x, p.y + 0.05f, p.z });
            // glTF up is +Y; the heading turns +X toward -Z (north)
            tr.rotation = _world.ToUnity(new Quaternion(0f, Mathf.Sin(heading / 2f), 0f, Mathf.Cos(heading / 2f)));
        }

        void Update()
        {
            if (!_ready || !driving) return;
            Step(Mathf.Min(Time.deltaTime, 0.05f));
            foreach (var c in _cars)
            {
                c.lane.At(c.s, out var p, out var h);
                Put(c.t, p, h);
            }
            foreach (var t in _trains)
                for (int i = 0; i < t.n; i++)
                {
                    t.lane.At(t.s - t.dir * (i + 0.5f) * (t.carLength + 0.6f), out var p, out var h);
                    Put(t.t[i], p, t.dir > 0 ? h : h + Mathf.PI);
                }
        }
    }
}
