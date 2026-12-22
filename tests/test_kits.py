"""Engine kit maths: a prop placed with the probe's axis map lands exactly where the chunk mesh
around it does, for any importer axis rule (Godot's, glTFast's, Unreal's)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "terrakiln_math", Path(__file__).parents[1] / "terrakiln/kits/unreal/Content/Python/terrakiln_math.py")
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

RULES = {
    "godot": np.eye(3),
    "unity_gltfast": np.diag([-1.0, 1.0, 1.0]),
    "unreal": np.array(tm.FALLBACK),
}


def _quat(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    s = math.sin(ang / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(ang / 2)]


def test_probe_reads_back_rule():
    for M in RULES.values():
        corners = [M @ v for v in ([0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3])]
        got = np.array(tm.axes_from_probe([list(c) for c in corners[::-1]]))
        assert np.allclose(got, M)


def test_props_line_up_with_meshes():
    rng = np.random.default_rng(3)
    verts = rng.normal(size=(20, 3))          # a prop model, glTF metres
    for name, M in RULES.items():
        for _ in range(10):
            q = _quat(rng.normal(size=3), rng.uniform(-3, 3))
            pl = {"p": list(rng.uniform(-300, 300, 3)), "q": q, "s": list(rng.uniform(0.5, 2, 3))}
            R = np.array(tm.quat_matrix(q))
            want = (M @ (R @ (verts * pl["s"]).T + np.array(pl["p"])[:, None])).T   # baked in glTF, then imported
            loc, xa, za, sc = tm.place(M.tolist(), pl)
            xa, za = np.array(xa), np.array(za)
            ya = np.cross(za, xa)
            E = np.column_stack([xa, ya, za]) @ np.diag(sc)
            got = (E @ (M @ verts.T)).T + np.array(loc)                              # engine instance
            assert np.allclose(got, want, atol=1e-6), name


def test_probe_with_split_vertices():
    M = np.array(tm.FALLBACK)
    corners = [M @ np.array(v, float) for v in ([0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3])]
    pts = [list(c) for c in corners for _ in range(3)]     # each corner three times, as importers do
    assert np.allclose(np.array(tm.axes_from_probe(pts)), M)
