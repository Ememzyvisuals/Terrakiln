extends Node3D
## Streams a Terrakiln place into the scene.
##
## Every chunk comes in four levels of detail: lod0 full, lod1 simple, lod2 plain, lod3 blocks.
## lod1 to lod3 stand everywhere from the start and take over from each other by distance with a
## dithered fade (visibility ranges). Full-detail chunks (lod0) load in the background as the
## camera comes near, fade in over lod1 and unload behind it. Far walls draw their windows with
## facade.gdshader: each window its own picture from the atlas and a room in depth behind it. Every prop is a GPU instance: one
## MultiMesh per model per chunk, so a district with 40,000 props stays smooth. Full-detail chunks
## get trimesh collisions, so a player or a car can stand on the roads and hit the walls.

@export_dir var data_root := "res://terrakiln"
## Which place to load (a folder under data_root). Empty: the newest one in areas.json.
@export var area := ""
@export var camera_path: NodePath
@export var sun_path: NodePath
## Full-detail chunks load inside this distance (metres) and unload past 1.25 times it.
@export var near_radius := 380.0
## Where lod1 gives way to lod2, and lod2 to lod3 (metres). lod0 gives way to lod1 at 0.7 times
## near_radius, so a loaded chunk has faded in before it is needed.
@export var far_ranges := PackedFloat32Array([600.0, 1300.0])
## Night: the far walls light a share of their windows.
@export var night := false:
	set(v):
		night = v
		for sm in _facade_mats.values():
			sm.set_shader_parameter("night", 1.0 if v else 0.0)
## Small props (stall goods, bins, grass) show inside this distance.
@export var prop_radius := 320.0
## Trees, poles, vehicles and other big props show inside this distance.
@export var far_prop_radius := 1400.0
@export var collisions := true
## Cars, buses and trains drive the place (traffic.json), following terrakiln/traffic_sim.py.
@export var traffic := true
## Put the camera over the middle of the place when the scene starts.
@export var start_over_area := true

var meta := {}
var area_dir := ""
## glTF axes to this engine's axes, measured from axes.glb (identity in Godot).
var axes := Basis.IDENTITY
var _rot := Basis.IDENTITY
var _absrot := Basis.IDENTITY
var _chunks := []
var _meshes := []
var _cam: Node3D
var _tick := 0.0
var _facade_mats := {}   # one window shader per atlas picture, shared by every far wall that uses it
const FADE_MARGIN := 40.0


func _ready() -> void:
	var sun := get_node_or_null(sun_path) as Node3D
	if sun:
		sun.rotation_degrees = Vector3(-52.0, 35.0, 0.0)
	if area == "":
		var idx = _read_json(data_root.path_join("areas.json"))
		if idx == null or idx.get("areas", []).is_empty():
			push_error("Terrakiln: no place in %s. Run `terrakiln kit <slug> godot --out <this project>`." % data_root)
			return
		area = idx["areas"][0]
	area_dir = data_root.path_join(area)
	meta = _read_json(area_dir.path_join("area.json"))
	if meta == null:
		push_error("Terrakiln: %s/area.json is missing" % area_dir)
		return
	_cam = get_node_or_null(camera_path) as Node3D
	_measure_axes()
	for m in meta["models"]:
		_meshes.append(_first_mesh(area_dir.path_join(m["file"])))
	for c in meta["chunks"]:
		var root := Node3D.new()
		root.name = c["id"]
		add_child(root)
		var ch := {"data": c, "root": root, "centre": to_engine(c["centre"]), "near": null,
				"far": null, "loading": ""}
		var ends := [far_ranges[0], far_ranges[1], 0.0]
		var begin := 0.0
		for k in [1, 2, 3]:
			if not c.has("lod%d" % k):
				break
			var n := _spawn(area_dir.path_join(c["lod%d" % k]), root)
			if n == null:
				continue
			_facades(n)
			var last: bool = k == 3 or not c.has("lod%d" % (k + 1))
			_set_range(n, begin, 0.0 if last else ends[k - 1])
			begin = ends[k - 1]
			if k == 1:
				ch["far"] = n
		_add_props(ch)
		_chunks.append(ch)
	if traffic and meta.has("traffic"):
		var doc = _read_json(area_dir.path_join(meta["traffic"]))
		if doc != null:
			var t := preload("traffic.gd").new()
			t.name = "Traffic"
			add_child(t)
			t.setup(self, doc)
	if start_over_area and _cam and not _chunks.is_empty():
		var mid := Vector3.ZERO
		for ch in _chunks:
			mid += ch["centre"]
		mid /= _chunks.size()
		_cam.global_position = mid + Vector3(0, 90, 160)
		_cam.look_at(mid, Vector3.UP)
	print("Terrakiln: %s, %d chunks, %d prop models" % [area, _chunks.size(), _meshes.size()])


func _process(delta: float) -> void:
	if _cam == null or meta.is_empty():
		return
	_tick -= delta
	if _tick > 0.0:
		return
	_tick = 0.25
	var p := _cam.global_position
	for ch in _chunks:
		var d := Vector2(p.x - ch["centre"].x, p.z - ch["centre"].z).length()
		var c: Dictionary = ch["data"]
		if d < near_radius and ch["near"] == null and ch["loading"] == "" and c.has("lod0"):
			ch["loading"] = area_dir.path_join(c["lod0"])
			ResourceLoader.load_threaded_request(ch["loading"])
		elif d > near_radius * 1.25 and ch["near"] != null:
			ch["near"].queue_free()
			ch["near"] = null
			if ch["far"]:
				_set_range(ch["far"], 0.0, -1.0)   # lod1 again from the camera out
		if ch["loading"] != "":
			var st := ResourceLoader.load_threaded_get_status(ch["loading"])
			if st == ResourceLoader.THREAD_LOAD_LOADED:
				var scene := ResourceLoader.load_threaded_get(ch["loading"]) as PackedScene
				ch["loading"] = ""
				if d < near_radius * 1.25 and scene:
					var n := scene.instantiate() as Node3D
					ch["root"].add_child(n)
					ch["near"] = n
					if collisions:
						_collide(n)
					# full detail near, fading into lod1 at 0.7 near_radius
					_set_range(n, 0.0, near_radius * 0.7)
					if ch["far"]:
						_set_range(ch["far"], near_radius * 0.7, -1.0)
			elif st == ResourceLoader.THREAD_LOAD_FAILED or st == ResourceLoader.THREAD_LOAD_INVALID_RESOURCE:
				push_warning("Terrakiln: could not load " + ch["loading"])
				ch["loading"] = ""


## A point or direction in glTF metres (area.json, traffic.json) in this engine's space.
func to_engine(v) -> Vector3:
	return axes * Vector3(v[0], v[1], v[2])


## A placement {p, q, s} from area.json as a transform in this engine's space.
func placement(pl: Dictionary) -> Transform3D:
	var q: Array = pl["q"]
	var r := Basis(Quaternion(q[0], q[1], q[2], q[3]))
	var rot := _rot * r * _rot.transposed()
	var s: Array = pl.get("s", [1, 1, 1])
	var sc := (_absrot * Vector3(s[0], s[1], s[2])).abs()
	return Transform3D(rot * Basis.from_scale(sc), to_engine(pl["p"]))


func _measure_axes() -> void:
	var probe := _first_mesh_node(area_dir.path_join(meta.get("axes", "axes.glb")))
	if probe.is_empty():
		push_warning("Terrakiln: axes.glb missing, assuming glTF axes")
		return
	var mesh: Mesh = probe["mesh"]
	var xf: Transform3D = probe["xform"]
	var verts: PackedVector3Array = mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	var pts := []
	for v in verts:
		var w: Vector3 = xf * v
		if w.length() < 0.01:
			continue
		var seen := false
		for q in pts:   # importers split vertices by normal: each corner comes several times
			if q.distance_to(w) < 0.001 * max(1.0, w.length()):
				seen = true
		if not seen:
			pts.append(w)
	pts.sort_custom(func(a, b): return a.length() < b.length())
	if pts.size() < 3:
		return
	axes = Basis(pts[0] / 1.0, pts[1] / 2.0, pts[2] / 3.0)
	var k := pts[0].length()
	_rot = Basis(pts[0] / pts[0].length(), pts[1] / pts[1].length(), pts[2] / pts[2].length())
	_absrot = Basis(_rot.x.abs(), _rot.y.abs(), _rot.z.abs())
	if abs(k - 1.0) > 0.01:
		print("Terrakiln: importer scale %.3f per metre" % k)


func _add_props(ch: Dictionary) -> void:
	var groups := {}
	var centre: Vector3 = ch["centre"]
	for pl in ch["data"]["props"]:
		if pl.get("moving", false):
			continue   # cars, buses and trains the traffic player drives
		var key := "%d|%s" % [pl["m"], "f" if pl.get("far", false) else "n"]
		if not groups.has(key):
			groups[key] = []
		var t := placement(pl)
		t.origin -= centre
		groups[key].append(t)
	for key in groups:
		var m := int(key.split("|")[0])
		if m >= _meshes.size() or _meshes[m] == null:
			continue
		var list: Array = groups[key]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = _meshes[m]
		mm.instance_count = list.size()
		for i in list.size():
			mm.set_instance_transform(i, list[i])
		var mi := MultiMeshInstance3D.new()
		mi.multimesh = mm
		mi.name = "%s_%s" % [meta["models"][m]["file"].get_file().get_basename(), key.split("|")[1]]
		mi.position = centre
		mi.visibility_range_end = far_prop_radius if key.ends_with("f") else prop_radius
		mi.visibility_range_end_margin = 30.0
		mi.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
		ch["root"].add_child(mi)


## Visibility range of every mesh under n (metres from the camera to the mesh's box centre);
## end 0 is no end, end -1 keeps the end it has. The margins fade one level into the next.
func _set_range(n: Node, begin: float, end: float) -> void:
	if n is GeometryInstance3D:
		var g := n as GeometryInstance3D
		g.visibility_range_begin = begin
		g.visibility_range_begin_margin = FADE_MARGIN if begin > 0.0 else 0.0
		if end >= 0.0:
			g.visibility_range_end = end
			g.visibility_range_end_margin = FADE_MARGIN if end > 0.0 else 0.0
		g.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
	for c in n.get_children():
		_set_range(c, begin, end)


## Far walls (materials named facade_*) get the window shader, with their own atlas picture.
func _facades(n: Node) -> void:
	if n is MeshInstance3D and (n as MeshInstance3D).mesh:
		var mi := n as MeshInstance3D
		for i in mi.mesh.get_surface_count():
			var m := mi.mesh.surface_get_material(i)
			if m == null or not m.resource_name.begins_with("facade_") or not m is BaseMaterial3D:
				continue
			var tex: Texture2D = (m as BaseMaterial3D).albedo_texture
			if not _facade_mats.has(tex):
				var sm := ShaderMaterial.new()
				sm.shader = preload("facade.gdshader")
				sm.set_shader_parameter("atlas", tex)
				sm.set_shader_parameter("night", 1.0 if night else 0.0)
				_facade_mats[tex] = sm
			mi.set_surface_override_material(i, _facade_mats[tex])
	for c in n.get_children():
		_facades(c)


func _spawn(path: String, parent: Node) -> Node3D:
	var scene := load(path) as PackedScene
	if scene == null:
		push_warning("Terrakiln: could not load " + path)
		return null
	var n := scene.instantiate() as Node3D
	parent.add_child(n)
	return n


func _collide(n: Node) -> void:
	for c in n.get_children():
		if c is MeshInstance3D:
			(c as MeshInstance3D).create_trimesh_collision()
		_collide(c)


func _first_mesh(path: String) -> Mesh:
	var got := _first_mesh_node(path)
	return got.get("mesh") if not got.is_empty() else null


func _first_mesh_node(path: String) -> Dictionary:
	var scene := load(path) as PackedScene
	if scene == null:
		return {}
	var inst := scene.instantiate()
	var found := _find_mesh(inst, Transform3D.IDENTITY)
	inst.free()
	return found


func _find_mesh(n: Node, xf: Transform3D) -> Dictionary:
	var here := xf
	if n is Node3D:
		here = xf * (n as Node3D).transform
	if n is MeshInstance3D and (n as MeshInstance3D).mesh:
		return {"mesh": (n as MeshInstance3D).mesh, "xform": here}
	for c in n.get_children():
		var got := _find_mesh(c, here)
		if not got.is_empty():
			return got
	return {}


func _read_json(path: String):
	if not FileAccess.file_exists(path):
		return null
	return JSON.parse_string(FileAccess.get_file_as_string(path))
