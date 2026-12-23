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

Chunks export as glTF with four levels of detail, lights and spawn points as markers, and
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

## 9. What the best city builders do, and what we take

- **isometric.nyc (Andy Coenen).** First tried NYC's open CityGML buildings, but they did not line up with the satellite view and the image model made things up to fill the gap. Final pipeline: render each tile of a real 3D model from an orthographic camera at 1024 px, then restyle it with an image-edit model fine-tuned on about 40 before and after pairs. Tiles are made in 2 by 2 blocks with part of the input masked, so each new tile is painted to match its neighbours and no seams appear. Water and trees needed their own fixes and a person still checked every seam. Viewer: deep-zoom tiles in OpenSeaDragon.
  - What we take: an `isometric` export that renders our own built model tile by tile from a fixed orthographic camera, with overlapping tiles so seams can be blended. A style pass by an image model is optional and comes after, never in place of real geometry. His source tiles came from a paid map API; ours come from our own build, so the whole chain stays free.
- **World Explorer (open source, three.js, whole planet).** Streams 1 km chunks from free vector tiles and terrain tiles in a background worker, and hides the world edge with a 120 km low-detail horizon ring. Each region has a style table: bay width, floor height, ground floor height, roof type, setbacks and a colour palette per building type, with facades put together from small tiles by rules. Lit windows at night show a fake room behind the glass (interior parallax).
  - What we take: a horizon ring in place of our flat dark context plane; the style-table shape for every region's style pack; interior parallax for lit windows at night.
- **VoxCity (open source research tool).** Lists the free worldwide layers a city model can draw on: building heights from OSM, Overture, Google 2.5D (Global South) and UT-GLOBUS (1,200 cities); land cover from OSM then ESA WorldCover; tree heights from Meta's 1 m canopy map; ground height from FABDEM and, on coasts, DeltaDTM.
  - What we take: add ESA WorldCover as the land-cover fallback and FABDEM or DeltaDTM for ground height, so any country gets the same quality as Lagos.
- **Istanbul metro 3D, Riyadh Isometric, Edinburgh Old Town.** I could not find their source code. What they show: rail lines and stations as part of a city, a cut-out diorama view of a district, and a finished hand-made street scene as the quality bar.
- **GRIDLOCK '02 (open source, one C++ file, Midtown Manhattan).** Every street, building, sign and sound is made by code at start-up. Far walls are one quad each and the shader draws a whole wall of windows on it: each window has its own hash that picks lights on or off, blinds or curtains, an air conditioner, and a box room seen in depth behind the glass. Tiles are built on worker threads with a full look near and a light look far, and the two cross-fade instead of popping.
  - What we take: far walls as window panels with per-window variety and interior mapping (`facade_*` materials, the viewer and `facade.gdshader`), and levels of detail that fade into each other.
- **Malé, Maldives in Unreal Engine 5.9 (Daniel Vogel).** About 11,000 buildings and 880,000 instanced objects from about 1,450 shapes in 3,670 shape and material variants, all made at load time and 24 MB on disk. The lesson is reuse: a few hundred shapes, recoloured, cover a whole city.
  - What we take: shared window parts. Every distinct frame, set of bars or louvre is built once and placed as a copy.
- **New York's own open 3D city model (CityGML, every building).** Some cities publish real 3D buildings. Where a city does, use it before any rule-made shape, and check it against satellite imagery first, as isometric.nyc learned.

## 10. Nigerian buildings by type and region

Each style pack is a table of these types, with how often each appears in each kind of area.

| Type | Share of city homes (Guardian estimate) | How it looks | Where |
|---|---|---|---|
| Face-me-I-face-you (rooming house) | 35 to 45% | One or two storeys, a long block of single rooms off a central corridor that opens to the street, shared kitchen and toilets at the back, sandcrete block, zinc roof, often a shop in front | Mushin, Ajegunle, Oshodi, older parts of every southern city |
| Block of flats | 20 to 25% | Two to four storeys, stair core, balconies with railings, window bars, AC units, hip roof in long-span sheet, behind a compound wall with a sliding steel gate (the Gbagada street) | Gbagada, Surulere, Yaba, Ikeja, estates |
| Bungalow | 15 to 20% | One storey, hip roof, front veranda, compound wall and gate, a yard of concrete or sand | Everywhere, more at the city edge |
| Duplex | 8 to 12% | Two storeys, often with a boys' quarters at the back, bigger walls, gatehouse | Lekki, Magodo, GRAs, Abuja |
| Gated estate house | under 5% | Same as duplex, but a single estate wall and gate on the road, inner streets paved | Lekki, Ajah, Abuja |
| Afro-Brazilian house | few, protected | Stucco, arched windows and doors, ornate plaster, wrought iron, one or two storeys | Lagos Island (Campos, Popo Aguda) |
| Hausa compound | north | Earth walls in ochre and red laterite, flat roofs with spouts, decorated entrance (zaure), high plain outer wall | Kano, Zaria, Katsina old cities |
| Market and plaza block | all cities | Three to six storeys of lock-up shops, painted signs, goods outside, open stairs | Balogun, Onitsha, Aba, Kano |

Fences and gates: block walls 2.1 to 2.7 m with piers every 3 m, a painted base band, moulded lines, coping, solid steel gates (sliding or double leaf) more than open grilles, razor wire or broken glass on top in some areas, a small pedestrian door in the gate, and a concrete apron with a slab over the drain at each gate.

Regional packs to make after Lagos: Abuja (planned, wide roads, duplexes and estates, less clutter), Kano (earth compounds, ochre, flat roofs, Hausa signage), Onitsha and Aba (dense markets), Port Harcourt (creeks, waterfront shacks on stilts).

Sources: guardian.ng "What kind of house do most Nigerians live in?", Wikipedia "Architecture of Nigeria" and "Face-me-I-face-you", cannoneyed.com/projects/isometric-nyc, github.com/axieyangb/world-explorer, arxiv.org/abs/2504.13934 (VoxCity).

## 11. Any place looks like itself: region packs

Terrakiln builds any place on earth, so nothing Nigerian may leak into Dubai, New York or Edinburgh, and nothing American into Lagos. Every regional choice lives in a style pack, not in code.

- **What a pack holds:** building types and floor counts by footprint, roof rules and roof kinds, wall, trim and shutter colours, window, awning and balcony choices, scanned surfaces (walls, roofs, pavements, roads, ground), street rules (open drains, potholes, sand on the road edge, compound walls and their colours, pavement tones), props (vehicles, stalls, poles and wires, street lights, street trees, palms), people (how busy the pavements are, whether people walk in the road), and which photo facades and stock models it may use.
- **Packs extend packs:** a pack names its parent with `extends` and says only what differs. A null switches a part off (`"okada": null`). Textures and props come from the nearest pack in the chain that has them, so a region pack can be a few kilobytes plus the scans it swaps in.
- **The chain today:** `lagos` (the full Nigerian street kit) → `global` (plain fallback: no Nigerian vehicles, stalls, wires, drains or photo facades) → `gulf` (sand and white stucco villas behind tall plain walls, flat roofs, date palms along the roads, few people on foot), `nyc` (red brick and brownstone rows, flat roofs, sash windows, fabric awnings, flag pavements, street trees in pits, parked cars both sides), `uk_oldtown` (sandstone tenements, slate gable roofs, stone flags, worn asphalt; materials from the Edinburgh Through the Lens list).
- **Photos and models are tagged by region:** a facade or goods photo carries `region` ("lagos" when unset) and a pack lists the regions it may draw from; a pack can also limit the stock building models (`building_models`).
- **How a place picks its pack:** the area's centre is looked up in a bundled table of country outlines (Natural Earth), then `stylepacks/regions.json` is tried in order: a city box (New York, Dubai, Abu Dhabi, Edinburgh, Lagos, and Abuja and Kano once their packs exist), then the country, then the part of the world (West Africa → lagos, Western Asia → gulf), then `global`. A pack that is not built yet falls through. `--pack` still overrides.
- **What we took from Edinburgh Through the Lens (MIT code, CC BY assets):** real-place research over a generic national style; detail along the camera routes with simple far buildings that keep the skyline; weathering worked out from the geometry (soot in the rain shadow, damp ledges, oxidised metal) instead of photos; coursed stone, slate and puddle modules; its 23 Poly Haven scans. Next: port its weathering and puddle passes into the Blender stage for wet northern streets.
- **What we took from Istanbul Metro 3D:** a place can be a network seen from inside (stations, platforms, tunnels), not only streets seen from above; a later pack kind for transit interiors.
- **Next packs and parts:** yellow cabs, hydrants, fire escapes and rooftop water towers for New York; date palms, villa gates and mashrabiya screens for the Gulf; chimneys and dormers for the old town; Abuja, Kano and Port Harcourt packs for Nigeria; a regional people cast.
