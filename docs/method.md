# How Terrakiln builds a place

The same steps run for any place on earth. Only the style pack (facades, props, signs, people)
changes from region to region.

## 1. Data first, guesses last

1. Footprints and roads: Overture (OSM), then Google Open Buildings outlines where the map has
   none, then cells cut from Google's 2.5D building-presence raster for whatever is still empty.
2. Heights: Google Open Buildings 2.5D, then GHSL.
3. Ground: the satellite photo decides grass, bare earth and tree crowns. Trees stand where the
   photo shows crowns; their size comes from the Meta canopy-height map where it is good.
4. Use: land use sets the facade type (shops on commercial fronts, plain sheds on industrial
   plots, glass and louvres on institutions).
5. Every object keeps its source, so a game or an agent can tell measured from estimated.

## 2. Street level reads as real, or nothing does

What a camera at eye height has to find, taken from street photos and from the best city
rebuilds we have studied:

- Walls and gates: one street photo projected onto simple boxes (pillars, wall panels, gate
  leaves, kerb) looks real at once. Keep the stains, the painted plinth, the dirt line.
- Ground: bare earth with tyre ruts, sand drifts on the asphalt edge, grass tufts at the base of
  walls, broken kerb stones with worn black and white paint. Never one flat colour.
- Shop fronts: an awning or canopy, warm light inside, goods and bags spilling out front,
  stacked crates, a signboard in the local language, plants in pots, a chair or bench outside.
- Street furniture by road type: bus stops with a sign and timetable on main roads, lamp posts,
  bollards, billboards; little or none on lanes.
- People: real rigged characters posed with motion-captured clips (standing, on the phone,
  holding a bag), dressed and toned for the region.
- Density: built plots are full. Open ground only where the satellite photo shows it.

## 3. Landmarks

Each landmark gets its own template, matched to photos: shape, colours, name signs mounted on
the wall surface, entrance, roof details, and its grounds (forecourt, lawn, parking, fence).

## 4. Water and coast

Water reflects the sky and the buildings. Each stretch of shore is classified from map tags and
the satellite photo: beach sand with a shallow, lighter band and foam; seawall or rock armour
next to roads and buildings; mud and mangrove roots where the photo shows dark vegetation at
the water. Boats with wakes where the water is used.

## 5. Light: three looks

- Day: physical sky, sun with crisp shadows, glass that reflects the sky, haze in the distance.
- Golden hour: low warm sun, long shadows, facades lit on one side.
- Night: lit windows (some off), street lamps that light the road, glowing signs and billboards,
  car head and tail lights, floodlit landmarks, reflections in water and wet asphalt, and a soft
  bloom round every light.

## 6. Out to a game engine

Chunks export as glTF with two levels of detail, lights and spawn points as markers, and
materials that carry their night state. The same files go into Godot, Unity or Unreal, where
the engine can add its own scattering and traffic on top.

## 7. Check before showing

Look at every region of every render, at full size, against the satellite photo and street
photos. A render is shown only when it is better than the last one everywhere.

## 8. Targets: what good looks like

These are the bars each part of a build is judged against. A render is not shown until it meets the target for its part.

- **Lagos residential street (the main bar).** A Gbagada street made in Blender from phone photos: simple boxes with real photo textures. What makes it read as Lagos:
  - a compound wall around every plot, with pillars, a coloured base band, coping, and one steel gate (sliding or double leaf) per plot
  - the same fence kit, cut from one photo, repeated around every plot with small changes, so a whole street comes from a few photos
  - two to four storey blocks behind the walls, with hip roofs in grey long-span sheet, balconies with railings, burglary-proof window bars, AC units on the walls and pipes down the face
  - open concrete drains on both sides of the road, with slabs over them at each gate
  - a dirt or broken road with ruts, sand, patchy grass along the edges and in the middle, and grass tufts at wall bases
  - Method: project one photo per wall face, split it into wall, pillar and gate pieces, and instance those per plot edge. Our facade library and gate kit should work the same way.
- **Edinburgh Old Town (Blender, 14 shots, one editable scene).** Dense old stone streets as one scene a person can edit and film. The target is the finish: every roof, chimney and window carries detail, and the whole place reads as one city, not a set of separate models.
- **isometric.nyc.** A whole city as a pixel-art isometric map, made with an image model plus coding agents. The target is a second output style: once a place is built, render it as a clean isometric map in tiles you can pan and zoom.
- **Istanbul metro in 3D.** Stations you can walk through and ride between. The target is that transport (rail, BRT, ferry routes) is part of a place, with stations as landmarks.
- **Riyadh Isometric.** A city district as a stylised isometric model cut out on a white ground. The target is a clean "diorama" export of any area, for posters and social posts.
- **Shanghai UE5 city (earlier video).** Facades built from rules, shop fronts with signs and goods, three times of day, and a night light show. The target for light and shop fronts.
