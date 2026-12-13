import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon

from terrakiln.geometry import Buf, cap_polygon, flat
from terrakiln.photos import rectify
from terrakiln.recipes import RecipeError, validate


def test_recipe_validation_clamps_and_rejects():
    r = validate({"floors": 99, "roof": "hipped_zinc", "wall_color": "e8d9a8"})
    assert r["floors"] <= 40 and r["wall_color"].startswith("#")
    with pytest.raises(RecipeError):
        validate({"roof": "dome"})


def test_cap_polygon_faces_up_and_keeps_holes():
    buf = Buf()
    sq = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]])
    cap_polygon(buf, "concrete", sq, flat(1.0), np.array([1, 1, 1, 1.0]))
    v = np.concatenate(buf.v["concrete"]); t = np.concatenate(buf.t["concrete"])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    nz = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    assert (nz > 0).all()
    assert abs(nz.sum() / 2 - 96) < 1e-6  # 100 m2 minus the 4 m2 hole


def test_rectify_makes_wall_sized_texture(tmp_path):
    src = tmp_path / "p.jpg"
    Image.new("RGB", (400, 300), "red").save(src)
    out = rectify(src, [[50, 40], [350, 60], [340, 280], [60, 260]], tmp_path / "w.jpg", 10, 6, px_per_m=20)
    assert Image.open(out).size == (200, 120)


def test_landmark_template_matches_by_name(tmp_path):
    import json
    from terrakiln.landmarks import load_templates, apply
    import numpy as np
    lm = tmp_path / "landmarks"
    lm.mkdir()
    (lm / "hall.glb").write_bytes(b"glTF")
    (lm / "hall.json").write_text(json.dumps({"name": "Test Hall", "match": {"names": ["test hall"]},
                                               "mode": "model", "model": "hall.glb", "fit": "none"}))
    bs = [{"id": "a", "name": "Old Test Hall", "area": 600.0,
           "footprint": [[0, 0], [30, 0], [30, 20], [0, 20]]},
          {"id": "b", "name": None, "area": 50.0, "footprint": [[40, 0], [45, 0], [45, 10], [40, 10]]}]
    props = {}
    ts = [t for t in load_templates(tmp_path) if t["name"] == "Test Hall"]
    apply(ts, bs, props, lambda x, y: np.zeros(len(x)), log=lambda *a: None)
    assert bs[0]["landmark"]["name"] == "Test Hall" and "landmark" not in bs[1]
    assert props["landmark"][0]["x"] == 15.0
