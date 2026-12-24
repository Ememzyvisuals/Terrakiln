# Terrakiln Studio

Terrakiln in the browser. Pick any place on Earth, build it in 3D and download it as a GLB for Blender, Godot, Unreal or Unity. Everything runs on your own computer, in the browser tab: no server, no account, no upload.

## What it does

- Search a place, paste coordinates or draw a box on the map, up to 2.5 km across.
- Builds the place from OpenStreetMap and open elevation data, with Terrakiln's style packs, roofs, real window openings, burglar bars, shop shutters, photo textures and street models (danfo, taxis, keke, poles, palms, water tanks).
- Day, sunset and night light, with lit windows at night.
- Film: fly the camera along a path and record an MP4, with an optional voiceover from your own PlotWeaver key or an audio file. The key stays in your browser and goes only to PlotWeaver.
- Export: one GLB with every layer, in metres, centred on the origin. Shared models use EXT_mesh_gpu_instancing, so open it in Blender 3.6 or newer.

## Moving around

Drag to turn, right drag to slide, scroll or pinch to zoom. W, A, S, D or the arrow keys move, Q and E turn, R and F go up and down, Shift goes faster.

## Run it

```
npm install
npm run dev
```

`npm run build` makes a static site in `dist/` that any static host (Vercel, Netlify, GitHub Pages) can serve.

## Style packs

`public/stylepacks` is made from Terrakiln's own packs. After changing a pack, run this from the `studio` folder:

```
python3 scripts/packs.py ../terrakiln/stylepacks public/stylepacks
```
