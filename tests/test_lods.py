"""Four levels of detail, shared window parts and window panels on far walls."""
import numpy as np
import shapely
from shapely.geometry import Polygon

from terrakiln import geometry as G
from terrakiln.stylepack import load_stylepack


def _building(window_style="glass_bars"):
    pack = load_stylepack("lagos")
    rng = np.random.default_rng(3)
    s = pack.default_style(150.0, 4, 0, True, 1.0, rng)
    s.update(window_style=window_style, ground_floor="residential", roof="flat_parapet", seed=42)
    fp = [[0, 0], [15, 0], [15, 10], [0, 10]]
    return {"id": "b1", "footprint": fp, "base_z": 0.0, "floors": 4, "fronts": [True, False, False, False],
            "style": s}


def _make(detail, b):
    fps = [Polygon(b["footprint"])]
    mk = G.BuildingMaker({"street_rules": {}}, shapely.STRtree(fps), fps, detail=detail)
    buf = G.Buf()
    mk.make(b, 0, buf)
    return mk, buf


def test_near_windows_are_shared_parts():
    G.PARTS.clear()
    b = _building()
    mk, buf = _make(0, b)
    spots = [p for p in mk.kit_spots if p["kind"] == "win_part"]
    assert spots, "close-up windows place shared parts"
    # one part per distinct window: far fewer parts than windows
    assert 0 < len(G.PARTS) < len(spots)
    assert "frame" not in buf.v   # window frames live in the parts
    for p in spots:
        assert p["file"].startswith("parts/win_") and p["file"][6:-4] in G.PARTS


def test_far_walls_are_window_panels_and_levels_get_lighter():
    b = _building()
    tris = []
    for d in range(G.LODS):
        G.PARTS.clear()
        mk, buf = _make(d, b)
        tris.append(buf.tri_count())
        if d >= 1:
            assert any(m.startswith("facade_") for m in buf.v), f"LOD{d} walls draw their windows"
            fac = [m for m in buf.v if m.startswith("facade_")][0]
            cols = np.concatenate(buf.c[fac])
            assert np.all(cols[:, 3] < 1.0)   # alpha carries the building's number
    assert tris[0] > tris[1] >= tris[2] >= tris[3] > 0
    assert tris[3] < 60
