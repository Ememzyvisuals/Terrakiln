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
