"""An animated camera as a small GLB, written without Blender: one camera node with a translation
and a rotation track, so Blender, Godot, Unity, Unreal and three.js can all play a shot."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np


def _quat_look(eye, target):
    """glTF rotation (x, y, z, w) of a camera at eye looking at target (it looks down -Z, up +Y)."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f) or 1.0
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(f, up))) > 0.999:
        up = np.array([0.0, 0.0, -1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r) or 1.0
    u = np.cross(r, f)
    m = np.column_stack([r, u, -f])          # camera axes in world space
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return q


def gl(p):
    """The place's metres (X east, Y north, Z up) to glTF metres (X east, Y up, Z south)."""
    return [p[0], p[2], -p[1]]


def camera_poses(shot: dict) -> list[dict]:
    """Per frame: time, position and rotation in glTF metres, and vertical field of view."""
    out = []
    prev = None
    for i, fr in enumerate(shot["frames"]):
        q = _quat_look(gl(fr["loc"]), gl(fr["look_at"]))
        if prev is not None and sum(a * b for a, b in zip(q, prev)) < 0:
            q = [-v for v in q]   # keep the quaternion on one side, so playback never spins
        prev = q
        # a 36 x 20.25 mm (16:9) sensor, as the renders use
        yfov = 2 * math.atan(20.25 / 2 / fr["lens"])
        out.append({"t": round(i / shot["fps"], 4), "p": [round(v, 3) for v in gl(fr["loc"])],
                    "q": [round(v, 6) for v in q], "yfov": round(yfov, 5)})
    return out


def write_camera_glb(shot: dict, path: Path) -> Path:
    poses = camera_poses(shot)
    times = np.array([p["t"] for p in poses], np.float32)
    trans = np.array([p["p"] for p in poses], np.float32)
    rots = np.array([p["q"] for p in poses], np.float32)
    blob = times.tobytes() + trans.tobytes() + rots.tobytes()
    n = len(poses)
    doc = {
        "asset": {"version": "2.0", "generator": "Terrakiln shot"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": f"Shot {shot['name']}", "camera": 0, "translation": poses[0]["p"], "rotation": poses[0]["q"]}],
        "cameras": [{"type": "perspective", "name": shot["name"],
                     "perspective": {"yfov": poses[0]["yfov"], "znear": 0.5, "zfar": 6000.0, "aspectRatio": 16 / 9}}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": times.nbytes},
                        {"buffer": 0, "byteOffset": times.nbytes, "byteLength": trans.nbytes},
                        {"buffer": 0, "byteOffset": times.nbytes + trans.nbytes, "byteLength": rots.nbytes}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "SCALAR",
                       "min": [float(times.min())], "max": [float(times.max())]},
                      {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
                      {"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC4"}],
        "animations": [{"name": shot["name"],
                        "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"},
                                     {"input": 0, "output": 2, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}},
                                     {"sampler": 1, "target": {"node": 0, "path": "rotation"}}]}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    path = Path(path)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path
