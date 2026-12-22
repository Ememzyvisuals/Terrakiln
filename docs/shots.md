# Camera shots for films and explainer animations

A shot is a camera move over a built place: start on the street, rise high above it, cross to a
landmark and drop down to its front, circle a building, follow a road. Terrakiln turns a few lines
of JSON into a smooth move, renders it to video, and saves the camera so you can keep working on it
in Blender or play it in a game engine.

```bash
terrakiln build lagos-national-theatre                  # once, as usual
terrakiln shot lagos-national-theatre rise_and_dive --target "National Theatre"
terrakiln shot lagos-national-theatre orbit --target "National Theatre" --seconds 20
terrakiln shot lagos-national-theatre my_shot.json --blend
```

Everything lands in `build/shots/<name>/`:

| File | What it is |
|---|---|
| `<slug>_<name>.mp4` | the rendered video (needs ffmpeg) |
| `camera.glb` | the camera with its move as a glTF animation: import it into Blender, Godot, Unity, Unreal or three.js |
| `camera.json` | position, rotation and field of view for every frame, in glTF metres (X east, Y up, Z south) |
| `shot.json` | the same frames in the place's own metres (X east, Y north, Z up), and the spec that made them |

With `--blend`, `district.blend` gets the camera too, keyed on every frame and set as the scene camera, with the scene's frame rate and range set to the shot. Open it and press Play, or change the keys. `--no-render` writes only the camera files, in a second.

## Presets

| Preset | The move |
|---|---|
| `rise_and_dive` | starts on a street, rises high over the place, crosses to the target and dives down in front of it |
| `orbit` | circles the target from above |
| `reveal` | rises from the street until the whole place is in view, then pulls back |
| `flyover` | follows the longest main road at rooftop height |

`--target` is a building or landmark name, a preview view's name (as in `build/views.json`), or `x,y` in the place's metres. `--seconds` sets the length.

## Writing a shot

```json
{ "name": "theatre_drop", "fps": 24,
  "moves": [
    { "move": "start", "at": "street_1" },
    { "move": "rise", "height": 220, "seconds": 4, "lens": 24 },
    { "move": "fly_to", "target": "National Theatre", "seconds": 4 },
    { "move": "orbit", "degrees": 120, "radius": 160, "seconds": 5 },
    { "move": "dive", "to": "front_national_theatre_iganmu", "seconds": 4 },
    { "move": "hold", "seconds": 1.5 } ] }
```

Each move starts where the last one ended, takes `seconds`, eases in and out (`"ease": false` keeps a steady speed) and can change the lens (`"lens"` in mm).

| Move | Settings |
|---|---|
| `start` | `at`: a view's name, or `target` and `height` |
| `hold` | stay put |
| `rise` | `height` above the ground; the view tips down as the camera climbs |
| `fly_to` | `target`, optional `height`: cross until the target is just ahead and below |
| `orbit` | `degrees`, `radius`, `height`, optional `target` (default: what the camera looks at) |
| `push` | `distance` toward what the camera looks at (negative pulls back) |
| `dive` | `to` a view, or `target` and `height` (6 m): comes down fast and levels out on a clear spot in front of the target, with no tree, lamp or building in the way |
| `along` | `road` (its name) and `height`: follows the road, looking ahead |
| `keys` | `keys`: your own `[{"loc": [x, y, z], "look_at": [x, y, z], "lens": 28}]` |

Targets are `"centre"`, a view's name, part of a building's or landmark's name, `[x, y]` in the place's metres, or `{"lonlat": [lon, lat]}`. The camera never goes below the ground.

The camera GLB holds the position and the aim; a glTF camera cannot animate its lens, so a shot that zooms keeps the lens of its first frame there, and `camera.json` has the field of view for every frame.
