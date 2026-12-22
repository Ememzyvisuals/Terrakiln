# Moving traffic: traffic.json

Every build writes `build/traffic.json`: the place's road network as lanes a game can drive, the cars, buses, danfos, kekes and taxis standing on it, and a train on each railway line long enough for one. The engine kits read it and set everything moving. You can read it from your own code too.

## The network

- **Lanes run in the direction of travel.** One or more lanes each way by road class, on the left or right as the country drives (the style pack says which). Divided roads, where each carriageway is its own map line, run one way per carriageway.
- **Flyovers, bridges and ramps are lanes like any other**, at their deck height, so cars climb the ramp, cross the bridge and come down the other side.
- **Junctions join lanes with curved connectors.** A lane that ends at a junction has a stop line. A few junction points close together (a roundabout, a staggered crossing) count as one junction. Where two lanes merge away from a junction, the merge point counts as a small junction too.
- **Dead ends turn round.** At a cul-de-sac, or the edge of the place, the lane joins the lane coming back.

## The format

All positions are glTF metres: X east, Y up, Z south, with the origin at the area centre, the same as every chunk and `area.json`.

```jsonc
{
  "format": "terrakiln-traffic/1",
  "side": "right",                      // or "left"
  "lanes": [
    { "id": 12,
      "pts": [x, y, z, x, y, z, ...],   // a point every few metres, in the direction of travel
      "len": 84.2,                      // metres
      "speed": 12.0,                    // metres per second
      "next": [40, 41],                 // lanes a vehicle can take at the end
      "stop": true,                     // gives way at its end
      "junction": -1,                   // a connector or a lane inside a junction: its junction id
      "class": "secondary",             // the road class, or "connector"
      "conflicts": [41, 57] }           // junction lanes only: the lanes in the same junction it crosses or merges with
  ],
  "vehicles": [ { "model": "danfo", "lane": 12, "s": 30.5, "length": 5.4, "m": 7 } ],
  "trains":   [ { "pts": [...], "len": 940.0, "cars": ["metro_car", "metro_car", "metro_car"],
                  "car_length": 19.5, "speed": 12.0, "s": 210.0, "m": 3 } ]
}
```

`s` is metres along the lane (or line) from its start. In a kit, `m` is the prop model each vehicle uses, and the placed cars it replaces are marked `"moving": true` in `area.json`, so nothing is drawn twice.

## The rules

Every player follows the same rules, written once in plain Python in `terrakiln/traffic_sim.py`:

1. A vehicle wants its lane's speed, times its own factor (0.8 to 1.0), so traffic is not in lockstep.
2. It keeps a safe gap to whatever is ahead on its lane or on the lanes it will take next: safe speed is (gap minus 2 m) over 1.2 s.
3. At a junction, the first vehicle at the stop line crosses when its way through does not cross the way of anyone already crossing (each junction lane lists the lanes it crosses or merges with, in `conflicts`), when the road beyond has room for it and for everyone already heading there, and when nobody who has waited longer needs a crossing way or the same road beyond. Flows that do not cross, like the two straight-on directions, go together, and the longest wait goes next, so no road waits for ever and no junction locks up.
4. Vehicles pick their way at random, the whole way through a junction before they cross. A lane with nowhere to go sends the vehicle back in at a free lane start. A driver held at a stop line for 15 s may pick another way, and one held for two minutes (a jam that closed in on itself) leaves and comes back in at a free lane start, so traffic never locks for good.
5. Trains run their line to the end, wait 20 s and run back.

| Player | Where |
|---|---|
| Godot | `terrakiln_kit/traffic.gd`: one MultiMesh per model |
| Unity | `TerrakilnTraffic` component: moves copies of the prop models |
| Unreal | `terrakiln_traffic.py` runs the rules in the editor and bakes a looping Level Sequence |
| three.js and the web | `viewer/traffic.js`: `step(dt)` then `forEachPose(...)` |
| Python | `terrakiln/traffic_sim.py`: `Traffic(doc).step(dt)`, `poses()` |

The tests drive a real place for half an hour of traffic and check that no vehicle runs into another and none waits for ever.
