"""The traffic network and the rules every kit's player follows."""
import json
import math

from terrakiln.geometry import TerrainField
from terrakiln.network import road_network, write_traffic
from terrakiln.traffic_sim import Traffic


def _grid_layout(side="right"):
    """Three streets each way 120 m apart, one T junction drawn without a shared point, and a
    flyover with ramps over the middle street."""
    roads = []
    for k in range(3):
        y = -120 + 120 * k
        roads.append({"class": "secondary", "width": 10.0, "coords": [[-200, y], [-120, y], [0, y], [120, y], [200, y]]})
        x = -120 + 120 * k
        roads.append({"class": "residential", "width": 7.0, "coords": [[x, -200], [x, -120], [x, 0], [x, 120], [x, 200]]})
    # T junction: this road ends on the side of the y=120 street, with no shared point
    roads.append({"class": "residential", "width": 7.0, "coords": [[60, 120.8], [60, 180]]})
    xs = list(range(-200, 201, 4))   # map lines come with a point every few metres
    zs = [max(0.0, min(7.0, (100 - abs(x)) * 7 / 60)) for x in xs]
    flyover = {"kind": "road", "class": "primary", "width": 10.0, "coords": [[x, 60] for x in xs], "z": zs}
    n = 41
    traffic = []
    for k, x in enumerate(range(-180, 181, 40)):
        traffic.append({"file": "car_a.glb", "x": float(x), "y": -122.5 if side == "right" else -117.5,
                        "z": 0.0, "heading": 0.0, "scale": 1.0})
    return {"frame": [-200, -200, 200, 200], "street_rules": {"traffic": {"side": side}},
            "terrain_grid": {"x0": -220, "y0": -220, "step": 11.0, "z": [[0.0] * n for _ in range(n)]},
            "road_lines": roads, "elevated": [flyover], "rail_lines": [], "props": {"traffic": traffic}}


def test_lanes_keep_to_the_side_the_country_drives():
    for side, sign in (("right", -1), ("left", 1)):
        lay = _grid_layout(side)
        net = road_network(lay, TerrainField(lay))
        east = [l for l in net["lanes"] if l["class"] == "secondary" and l["c"][-1, 0] - l["c"][0, 0] > 20
                and abs(l["c"][0, 1] + 120) < 8]
        assert east, "no eastbound lane on the south street"
        for l in east:   # eastbound: to the right of the line is south (y below -120)
            assert sign * (l["c"][len(l["c"]) // 2, 1] + 120) > 0.5, side


def test_network_is_connected_and_reaches_the_flyover(tmp_path):
    lay = _grid_layout()
    p = write_traffic(lay, TerrainField(lay), tmp_path)
    doc = json.loads(p.read_text())
    lanes = {l["id"]: l for l in doc["lanes"]}
    # every lane inside the place leads somewhere (edges turn round)
    assert all(l["next"] for l in lanes.values())
    # the T junction was joined: a lane on the short road leads into the y=120 street
    short = [l for l in lanes.values() if l["class"] == "residential" and abs(l["pts"][0] - 60) < 5]
    assert short and all(l["next"] for l in short)
    # the flyover deck is a lane up at deck height
    deck = [l for l in lanes.values() if l["class"] == "primary" and max(l["pts"][1::3]) > 6.5]
    assert deck
    assert doc["vehicles"], "the parked traffic was not put on its lanes"


def test_half_an_hour_of_traffic_without_crashes_or_jams(tmp_path):
    lay = _grid_layout()
    doc = json.loads(write_traffic(lay, TerrainField(lay), tmp_path).read_text())
    t = Traffic(doc)
    longest = 0.0
    for k in range(18000):
        t.step(0.1)
        if k % 10:
            continue
        for ln in t.lanes.values():
            cs = sorted(ln.cars, key=lambda c: c.s)
            for a, b in zip(cs, cs[1:]):
                assert b.s - b.length / 2 >= a.s + a.length / 2 - 0.3, "two vehicles overlap on a lane"
        longest = max(longest, max(c.waiting for c in t.cars))
    assert longest < 120, f"a vehicle waited {longest:.0f} s"
    assert sum(c.v > 0.5 for c in t.cars) > len(t.cars) // 3


def test_train_runs_the_line_and_back():
    pts = []
    for i in range(0, 501, 5):
        pts += [float(i), 0.7, 0.0]
    t = Traffic({"lanes": [], "trains": [{"pts": pts, "cars": ["metro_car"] * 4, "car_length": 19.5,
                                           "speed": 12.0, "s": 100.0}]})
    seen_back = False
    for _ in range(3000):
        t.step(0.1)
        if t.trains[0].dir < 0:
            seen_back = True
        for _, p, _h in t.poses():
            assert -1.0 <= p[0] <= 501.0
    assert seen_back
