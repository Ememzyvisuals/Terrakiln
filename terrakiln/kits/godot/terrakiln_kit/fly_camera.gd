extends Camera3D
## Free camera: right mouse button to look, W A S D to move, Q and E down and up, Shift for speed.

@export var speed := 30.0
@export var sensitivity := 0.003

var _yaw := 0.0
var _pitch := 0.0


func _ready() -> void:
	_sync()


func _sync() -> void:
	_yaw = rotation.y
	_pitch = rotation.x


func _unhandled_input(e: InputEvent) -> void:
	if e is InputEventMouseButton and e.button_index == MOUSE_BUTTON_RIGHT:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED if e.pressed else Input.MOUSE_MODE_VISIBLE
		_sync()
	elif e is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		_yaw -= e.relative.x * sensitivity
		_pitch = clamp(_pitch - e.relative.y * sensitivity, -1.5, 1.5)
		rotation = Vector3(_pitch, _yaw, 0)


func _process(delta: float) -> void:
	var d := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): d -= transform.basis.z
	if Input.is_key_pressed(KEY_S): d += transform.basis.z
	if Input.is_key_pressed(KEY_A): d -= transform.basis.x
	if Input.is_key_pressed(KEY_D): d += transform.basis.x
	if Input.is_key_pressed(KEY_E): d += Vector3.UP
	if Input.is_key_pressed(KEY_Q): d -= Vector3.UP
	var s := speed * (4.0 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
	if d != Vector3.ZERO:
		global_position += d.normalized() * s * delta
