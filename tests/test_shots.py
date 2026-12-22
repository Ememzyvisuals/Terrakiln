"""Camera shots and the animated camera file."""
import json
import math
import struct

import numpy as np

from terrakiln.gltf_camera import _quat_look, write_camera_glb
from terrakiln.layout import _road_rules
from terrakiln.shots import make_shot


def _layout():
    n = 21
    return {"frame": [-200, -200, 200, 200], "epsg": 32631, "origin_lonlat": [3.4, 6.5],
            "terrain_grid": {"x0": -220, "y0": -220, "step": 22.0, "z": [[0.0] * n for _ in range(n)]},
            "buildings": [{"id": "b1", "name": "Town Hall", "footprint": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}],
            "road_lines": [{"class": "primary", "name": "Main Road", "width": 10, "coords": [[-300, 50], [300, 50]]}]}


VIEWS = [{"name": "street_1", "loc": [-150, -150, 1.7], "look_at": [-100, -100, 1.7], "lens": 24},
         {"name": "front_town_hall", "loc": [0, -40, 2.0], "look_at": [0, 0, 4], "lens": 28}]


def test_rise_then_dive_goes_up_and_comes_down_where_asked():
    spec = {"name": "t", "fps": 10, "moves": [
        {"move": "start", "at": "street_1"},
        {"move": "rise", "height": 200, "seconds": 3},
        {"move": "fly_to", "target": "Town Hall", "seconds": 3},
        {"move": "dive", "to": "front_town_hall", "seconds": 3}]}
    shot = make_shot(_layout(), VIEWS, spec)
    f = shot["frames"]
    assert len(f) == 1 + 90
    assert f[0]["loc"] == [-150, -150, 1.7]
    assert max(x["loc"][2] for x in f) > 195          # it went up
    assert f[-1]["loc"] == [0, -40, 2.0]              # and came down onto the front view
    for a, b in zip(f, f[1:]):                         # smooth: no jumps between frames
        assert math.dist(a["loc"], b["loc"]) < 30


def test_orbit_keeps_its_distance_and_follow_a_road_stays_on_it():
    shot = make_shot(_layout(), VIEWS, {"name": "o", "fps": 10, "moves": [
        {"move": "start", "target": "Town Hall", "height": 80},
        {"move": "orbit", "radius": 120, "degrees": 180, "seconds": 4, "ease": False}]})
    d = [math.hypot(x["loc"][0], x["loc"][1]) for x in shot["frames"][1:]]
    assert abs(d[-1] - 120) < 1
    shot = make_shot(_layout(), VIEWS, {"name": "a", "fps": 10, "moves": [
        {"move": "along", "road": "Main Road", "height": 20, "seconds": 4}]})
    assert all(abs(x["loc"][1] - 50) < 1 for x in shot["frames"][10:])


def test_camera_glb_points_where_the_shot_looks(tmp_path):
    shot = make_shot(_layout(), VIEWS, {"name": "c", "fps": 10, "moves": [
        {"move": "start", "at": "street_1"}, {"move": "rise", "height": 100, "seconds": 2}]})
    p = write_camera_glb(shot, tmp_path / "camera.glb")
    b = p.read_bytes()
    assert struct.unpack("<I", b[:4])[0] == 0x46546C67
    n = struct.unpack("<I", b[12:16])[0]
    doc = json.loads(b[20:20 + n])
    assert doc["animations"][0]["channels"][1]["target"]["path"] == "rotation"
    # a camera at the origin looking north (glTF -Z) needs no turn
    q = _quat_look([0, 0, 0], [0, 0, -10])
    assert np.allclose(q, [0, 0, 0, 1], atol=1e-6)


def test_map_one_way_speed_and_width():
    r = {"access_restrictions": [{"access_type": "denied", "when": {"heading": "forward"}, "between": None}],
         "speed_limits": [{"max_speed": {"value": 30, "unit": "mph"}}], "width_rules": [{"value": 9.0}]}
    assert _road_rules(r) == {"oneway": -1, "speed": 13.41, "width": 9.0}
    # a restriction for buses only, or for part of the road, is not a one-way street
    r = {"access_restrictions": [{"access_type": "denied", "when": {"heading": "backward", "mode": ["bus"]}}]}
    assert _road_rules(r) == {}


def test_tunnels_cut_and_bridge_heights():
    import numpy as np
    from shapely.geometry import LineString, box
    from terrakiln.layout import _open_air_pieces, _settle_heights, LEVEL_HEIGHT
    line = LineString([(x, 0) for x in range(0, 101, 5)])
    pieces = list(_open_air_pieces(line, [{"value": -1, "between": [0.4, 0.6]}], None))
    assert len(pieces) == 2 and all(p.length < 45 for p, _ in pieces)
    # a short level-1 span over a river stays low; a layer-3 viaduct over a street is one clearance up
    river = box(40, -20, 60, 20)
    bridge = {"coords": [[x, 0] for x in range(30, 71, 5)], "z": [0] + [LEVEL_HEIGHT] * 7 + [0]}
    viaduct = {"coords": [[0, y] for y in range(-50, 51, 5)], "z": [3 * LEVEL_HEIGHT] * 21}
    street = {"class": "primary", "line": LineString([(-30, 30), (30, 30)])}
    _settle_heights([bridge, viaduct], [street], [], river)
    assert max(bridge["z"]) < 3
    assert abs(max(viaduct["z"]) - LEVEL_HEIGHT) < 1e-6
