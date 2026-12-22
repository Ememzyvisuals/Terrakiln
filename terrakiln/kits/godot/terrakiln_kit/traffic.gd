extends Node3D
## Moving traffic on a Terrakiln place: cars, buses and trains driving the lanes in traffic.json.
##
## The same rules as terrakiln/traffic_sim.py (the reference every kit follows): keep a safe gap
## to the vehicle ahead; at a junction cross only when your path does not cross anyone already
## crossing, the road beyond has room, and nobody who waited longer needs the way; pick the way at
## random; come back in at a free lane start at the edge of the place. Trains run their line, wait
## and run back.
## Every model is one MultiMesh, so hundreds of vehicles cost a few draw calls.

const GAP_MIN := 2.0
const HEADWAY := 1.2
const ACCEL := 2.5
const LOOK := 60.0
const STOP_ZONE := 18.0
const TRAIN_DWELL := 20.0
const REPLAN_AFTER := 15.0
const REPLAN_EVERY := 10.0
const GIVE_UP_AFTER := 120.0

@export var enabled := true


class Lane:
	var id := 0
	var pts: Array[Vector3] = []
	var cum: Array[float] = [0.0]
	var length := 0.0
	var speed := 8.0
	var next: Array[int] = []
	var stop := false
	var junction := -1
	var cls := ""
	var cars: Array = []
	var conflicts := {}

	func _init(d: Dictionary) -> void:
		id = int(d["id"])
		var p: Array = d["pts"]
		for i in range(0, p.size(), 3):
			pts.append(Vector3(p[i], p[i + 1], p[i + 2]))
		for i in range(1, pts.size()):
			cum.append(cum[-1] + Vector2(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z).length())
		length = cum[-1]
		speed = float(d["speed"])
		for n in d["next"]:
			next.append(int(n))
		stop = bool(d["stop"])
		junction = int(d["junction"])
		cls = str(d["class"])
		for x in d.get("conflicts", []):
			conflicts[int(x)] = true

	## [position (glTF metres), heading (radians about up, 0 = +X)] at s metres along.
	func at(s: float) -> Array:
		s = clampf(s, 0.0, length)
		var lo := 0
		var hi := cum.size() - 1
		while hi - lo > 1:
			var m := (lo + hi) / 2
			if cum[m] <= s:
				lo = m
			else:
				hi = m
		var a := pts[lo]
		var b := pts[hi]
		var seg := cum[hi] - cum[lo]
		var t := (s - cum[lo]) / seg if seg > 0.0 else 0.0
		return [a.lerp(b, t), atan2(-(b.z - a.z), b.x - a.x)]


class Car:
	var m := 0
	var lane: Lane
	var s := 0.0
	var v := 0.0
	var length := 4.8
	var factor := 1.0
	var route: Array[Lane] = []   # next lanes; through a junction all of them, up to the road beyond
	var waiting := 0.0
	var granted := false


class Train:
	var lane: Lane
	var m := 0
	var n := 4
	var car_length := 19.5
	var speed := 12.0
	var s := 0.0
	var dir := 1
	var dwell := 0.0
	var v := 0.0


var world: Node3D
var lanes := {}          # id -> Lane
var cars: Array[Car] = []
var trains: Array[Train] = []
var starts: Array[Lane] = []
var claimed := {}        # junction lanes in use or promised this step
var reserved := {}       # exit lane id -> metres promised to vehicles crossing toward it
var urgent := []         # [waiting, path ids, exit id, has room, car] of front vehicles at stop lines
var _mm := {}            # model index -> MultiMeshInstance3D
var _rng := RandomNumberGenerator.new()


func setup(w: Node3D, doc: Dictionary) -> void:
	world = w
	_rng.seed = 7
	for d in doc["lanes"]:
		var ln := Lane.new(d)
		lanes[ln.id] = ln
	for ln: Lane in lanes.values():
		if ln.cls != "connector" and ln.length > 15.0:
			starts.append(ln)
	for d in doc.get("vehicles", []):
		if not lanes.has(int(d["lane"])):
			continue
		var c := Car.new()
		c.m = int(d["m"])
		c.lane = lanes[int(d["lane"])]
		c.s = float(d["s"])
		c.length = float(d["length"])
		c.factor = 0.8 + 0.2 * _rng.randf()
		c.lane.cars.append(c)
		_plan(c)
		cars.append(c)
	for d in doc.get("trains", []):
		var t := Train.new()
		t.lane = Lane.new({"id": -1, "pts": d["pts"], "speed": d["speed"], "next": [], "stop": false,
				"junction": -1, "class": "rail"})
		t.m = int(d["m"])
		t.n = d["cars"].size()
		t.car_length = float(d["car_length"])
		t.speed = float(d["speed"])
		t.s = clampf(float(d.get("s", 0.0)), t.n * (t.car_length + 0.6), t.lane.length)
		trains.append(t)
	_make_multimeshes()
	print("Terrakiln traffic: %d lanes, %d vehicles, %d trains" % [lanes.size(), cars.size(), trains.size()])


## Fill c.route: the next lane, and through a junction every lane up to the one beyond.
func _plan(c: Car) -> void:
	if not c.route.is_empty():
		return
	var ln := c.lane
	for _i in 12:
		if ln.next.is_empty():
			break
		ln = lanes[ln.next[_rng.randi() % ln.next.size()]]
		c.route.append(ln)
		if ln.junction < 0:
			break


func _path(c: Car) -> Array[Lane]:
	var out: Array[Lane] = []
	for ln in c.route:
		if ln.junction < 0:
			break
		out.append(ln)
	return out


func _exit(c: Car) -> Lane:
	for ln in c.route:
		if ln.junction < 0:
			return ln
	return null


func _ahead(c: Car) -> float:
	var best := LOOK
	var front := c.s + c.length / 2.0
	for o: Car in c.lane.cars:
		if o != c and o.s > c.s:
			best = minf(best, o.s - o.length / 2.0 - front)
	if best < LOOK:
		return best
	var dist := c.lane.length - front
	for ln in c.route:
		if dist >= LOOK:
			break
		for o: Car in ln.cars:
			best = minf(best, dist + o.s - o.length / 2.0)
		if best < LOOK:
			return best
		dist += ln.length
	return best


## Room beyond the junction for c and everyone already heading there (no gridlock).
func _room_after(c: Car) -> bool:
	var ex := _exit(c)
	if ex == null:
		return true
	var need: float = reserved.get(ex.id, 0.0) + c.length + GAP_MIN
	var free := LOOK
	var d := 0.0
	var ln := ex
	var hops := 0
	while ln != null and d < need and hops < 6:
		for o: Car in ln.cars:
			if o.lane.junction < 0:
				free = minf(free, d + o.s - o.length / 2.0)
		if free < LOOK:
			break
		d += ln.length
		var nx: Lane = lanes[ln.next[0]] if not ln.next.is_empty() else null
		ln = nx if nx != null and nx.junction < 0 else null
		hops += 1
	return free >= need


func _crosses(path: Array[Lane], ids: Dictionary) -> bool:
	for ln in path:
		for x in ln.conflicts:
			if ids.has(x):
				return true
	return false


func _at_line(c: Car) -> bool:
	var ln := c.lane
	if not ln.stop or ln.length - c.s > STOP_ZONE or c.route.is_empty() or c.route[0].junction < 0:
		return false
	for o: Car in ln.cars:
		if o != c and o.s > c.s:
			return false
	return true


func _may_go(c: Car) -> bool:
	if c.granted:
		return true
	var path := _path(c)
	if path.is_empty():
		return true
	if not _room_after(c):
		return false
	if _crosses(path, claimed):
		return false
	var ex := _exit(c)
	var exid := ex.id if ex != null else -1
	# whoever waited longer goes first: before a crossing path (when they have room), before the same road beyond
	for u in urgent:
		if u[4] != c and u[0] > c.waiting + 0.5 and ((u[3] and _crosses(path, u[1])) or u[2] == exid):
			return false
	c.granted = true
	for ln in path:
		claimed[ln.id] = true
	if ex != null:
		reserved[ex.id] = reserved.get(ex.id, 0.0) + c.length + GAP_MIN
	return true


func _respawn(c: Car) -> bool:
	if starts.is_empty():
		return false
	for _i in 20:
		var ln := starts[_rng.randi() % starts.size()]
		var free := true
		for o: Car in ln.cars:
			if o.s - o.length / 2.0 <= c.length + 6.0:
				free = false
		if free:
			c.lane.cars.erase(c)
			c.lane = ln
			c.s = c.length / 2.0 + 0.5
			c.v = ln.speed * 0.5
			c.route.clear()
			c.granted = false
			ln.cars.append(c)
			_plan(c)
			return true
	return false


func step(dt: float) -> void:
	claimed = {}
	reserved = {}
	urgent = []
	for c in cars:
		var inside := c.lane.junction >= 0
		if inside or c.granted:
			if inside:
				claimed[c.lane.id] = true
			for ln in _path(c):
				claimed[ln.id] = true
			var ex := _exit(c)
			if ex != null:
				reserved[ex.id] = reserved.get(ex.id, 0.0) + c.length + GAP_MIN
		elif _at_line(c):
			var ids := {}
			for ln in _path(c):
				ids[ln.id] = true
			var ex := _exit(c)
			urgent.append([c.waiting, ids, ex.id if ex != null else -1, _room_after(c), c])
	for c in cars:
		var gap := _ahead(c)
		if _at_line(c) and not _may_go(c):
			gap = minf(gap, c.lane.length - (c.s + c.length / 2.0))
			# held up for long: another way; stuck for minutes: leave and come back in elsewhere
			if c.waiting > REPLAN_AFTER and _rng.randf() < dt / REPLAN_EVERY:
				c.route.clear()
				_plan(c)
			if c.waiting > GIVE_UP_AFTER and _respawn(c):
				c.waiting = 0.0
				continue
		var safe := maxf(0.0, gap - GAP_MIN) / HEADWAY
		c.v = maxf(0.0, minf(minf(c.v + ACCEL * dt, c.lane.speed * c.factor), safe))
		c.waiting = c.waiting + dt if c.v < 0.1 else 0.0
		c.s += c.v * dt
		if c.s < c.lane.length:
			continue
		if c.route.is_empty():
			if not _respawn(c):
				c.s = c.lane.length
				c.v = 0.0
			continue
		c.lane.cars.erase(c)
		c.s -= c.lane.length
		c.lane = c.route.pop_front()
		c.lane.cars.append(c)
		if c.lane.junction < 0:
			c.granted = false
		_plan(c)
	for t in trains:
		var span := t.n * (t.car_length + 0.6)
		if t.dwell > 0.0:
			t.dwell -= dt
			if t.dwell <= 0.0:   # the back car leads the way back
				t.s -= t.dir * span
				t.dir = -t.dir
			continue
		t.v = minf(t.v + dt, t.speed)
		t.s += t.dir * t.v * dt
		var end := t.lane.length if t.dir > 0 else 0.0
		if (t.s - end) * t.dir >= 0.0:
			t.s = end
			t.v = 0.0
			t.dwell = TRAIN_DWELL


func _make_multimeshes() -> void:
	var count := {}
	for c in cars:
		count[c.m] = count.get(c.m, 0) + 1
	for t in trains:
		count[t.m] = count.get(t.m, 0) + t.n
	for m in count:
		var mesh: Mesh = world._meshes[m] if m < world._meshes.size() else null
		if mesh == null:
			continue
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = mesh
		mm.instance_count = count[m]
		var mi := MultiMeshInstance3D.new()
		mi.multimesh = mm
		mi.name = "traffic_" + str(world.meta["models"][m]["file"]).get_file().get_basename()
		add_child(mi)
		_mm[m] = mi


func _xf(pos: Vector3, heading: float) -> Transform3D:
	var r := Basis(Vector3.UP, heading)   # glTF up is +Y, heading turns +X toward -Z (north)
	return Transform3D(world._rot * r * world._rot.transposed(), world.to_engine([pos.x, pos.y + 0.05, pos.z]))


func _place_all() -> void:
	var used := {}
	for c in cars:
		if not _mm.has(c.m):
			continue
		var p := c.lane.at(c.s)
		var k: int = used.get(c.m, 0)
		_mm[c.m].multimesh.set_instance_transform(k, _xf(p[0], p[1]))
		used[c.m] = k + 1
	for t in trains:
		if not _mm.has(t.m):
			continue
		for i in t.n:
			var p := t.lane.at(t.s - t.dir * (i + 0.5) * (t.car_length + 0.6))
			var h: float = p[1] if t.dir > 0 else p[1] + PI
			var k: int = used.get(t.m, 0)
			_mm[t.m].multimesh.set_instance_transform(k, _xf(p[0], h))
			used[t.m] = k + 1


func _process(delta: float) -> void:
	if not enabled:
		return
	step(minf(delta, 0.05))
	_place_all()
