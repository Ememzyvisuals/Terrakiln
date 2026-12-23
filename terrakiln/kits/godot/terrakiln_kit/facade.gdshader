// Far walls of a Terrakiln place (materials named facade_*): the windows are drawn here.
// UV counts window bays and floors divided by 4, so floor(4 UV) is one window. Each window takes
// its own picture from the 4 x 4 atlas of Terrakiln's close-up windows, the wall paint (vertex
// colour) tints the wall and frames, and behind the glass there is a box room seen in depth
// (interior mapping). At night a share of each building's rooms is lit: the vertex colour's
// alpha is that share to 1/20 (the same as its near walls) plus a number of the building's own.
shader_type spatial;

uniform sampler2D atlas : source_color, filter_linear_mipmap, repeat_enable;
uniform float night = 0.0;

float tk_hash(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

vec3 tk_room(vec2 f, vec3 d, float id, float lit, out float depth) {
	vec3 p0 = vec3(f, 0.0);
	float tx = d.x > 0.0 ? (1.0 - f.x) / d.x : -f.x / min(d.x, -1e-4);
	float ty = d.y > 0.0 ? (1.0 - f.y) / d.y : -f.y / min(d.y, -1e-4);
	float tz = 4.0 / max(d.z, 1e-4);
	float t = min(tz, min(tx, ty));
	vec3 h = p0 + d * t;
	depth = h.z / 4.0;
	vec3 paint = mix(vec3(0.82, 0.78, 0.70), vec3(0.70, 0.78, 0.80), tk_hash(vec2(id, 3.1)));
	paint = mix(paint, vec3(0.86, 0.70, 0.60), step(0.75, tk_hash(vec2(id, 7.7))));
	vec3 c;
	if (t == tz) {
		c = paint;
		float fx0 = 0.15 + 0.3 * tk_hash(vec2(id, 2.2));
		if (tk_hash(vec2(id, 1.3)) > 0.35 && h.x > fx0 && h.x < fx0 + 0.45 && h.y < 0.32)
			c = mix(vec3(0.20, 0.14, 0.10), vec3(0.35, 0.28, 0.40), tk_hash(vec2(id, 4.4)));
		if (h.x > 0.62 && h.x < 0.8 && h.y > 0.5 && h.y < 0.68)
			c = vec3(0.25, 0.22, 0.18);
	} else if (t == ty) {
		c = d.y < 0.0 ? mix(vec3(0.36, 0.25, 0.16), vec3(0.55, 0.52, 0.48), tk_hash(vec2(id, 5.5))) : vec3(0.92);
	} else {
		c = paint * 0.85;
	}
	vec3 light = mix(vec3(1.0, 0.74, 0.45), vec3(0.86, 0.93, 1.0), step(0.45, tk_hash(vec2(id, 9.9))));
	return c * mix(1.0, 0.55, depth) * mix(vec3(0.32), light * 1.25, lit);
}

void fragment() {
	// the UV runs bottom-up on the wall; Godot's importer flips V, so undo that for the floors
	vec2 uv = vec2(UV.x, 1.0 - UV.y);
	vec2 cuv = uv * 4.0;
	vec2 cell = floor(cuv), f = fract(cuv);
	float b = COLOR.a;
	float id = tk_hash(cell + vec2(b * 97.0, b * 31.0));
	float a = floor(id * 16.0);
	vec2 auv = (vec2(mod(a, 4.0), floor(a / 4.0)) + f) / 4.0;
	auv.y = 1.0 - auv.y;
	vec4 tex = textureGrad(atlas, auv, dFdx(UV) , dFdy(UV));
	vec3 wall = tex.rgb * mix(vec3(1.0), COLOR.rgb, tex.a);
	// the view ray in (bays, floors, metres into the wall), from the screen derivatives
	vec3 p = VERTEX, n = normalize(NORMAL);
	vec3 dp1 = dFdx(p), dp2 = dFdy(p);
	vec2 du1 = dFdx(cuv), du2 = dFdy(cuv);
	vec3 q2 = cross(dp2, n), q1 = cross(n, dp1);
	float det = dot(dp1, q2);
	vec3 gu = (q2 * du1.x + q1 * du2.x) / det, gv = (q2 * du1.y + q1 * du2.y) / det;
	vec3 v = normalize(p);
	float lit = night * step(tk_hash(cell + vec2(b * 53.0, 11.0)), floor(b * 20.0) / 20.0);
	float depth;
	vec3 room = tk_room(f, vec3(dot(gu, v), dot(gv, v), dot(-n, v)), id, lit, depth);
	float glass = 1.0 - tex.a;
	ALBEDO = mix(wall, mix(tex.rgb, room, mix(0.45, 0.9, lit)), glass);
	ROUGHNESS = mix(0.85, 0.12, glass);
	SPECULAR = mix(0.3, 0.6, glass);
	EMISSION = room * lit * glass * 1.6;
}
