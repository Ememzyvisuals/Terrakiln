// Terrakiln engine check: how heavy is an exported district for a three.js (WebGL) game?
// Reads every chunk with gltf-transform (the same data three.js's GLTFLoader gets) and reports
// download size, parse time, draw calls and triangles per level of detail, then what a street
// camera would draw with the LOD switch distance the viewer uses.
//   npm install three @gltf-transform/core @gltf-transform/extensions meshoptimizer
//   node engine_test.mjs <build folder> [switch distance m]
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';
import fs from 'node:fs';
import path from 'node:path';

await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const dir = process.argv[2];
const SWITCH = Number(process.argv[3] || 220);
const res = JSON.parse(fs.readFileSync(path.join(dir, 'build_result.json')));
const chunks = res.chunks;
const seenTex = new Map();
const per = {};
for (const c of chunks) {
  const f = path.join(dir, c.file);
  const t0 = performance.now();
  const doc = await io.read(f);
  const ms = performance.now() - t0;
  const root = doc.getRoot();
  let draws = 0, tris = 0, trisInst = 0;
  const meshTris = new Map();
  for (const m of root.listMeshes()) {
    let t = 0;
    for (const p of m.listPrimitives()) { const i = p.getIndices(); t += (i ? i.getCount() : p.getAttribute('POSITION').getCount()) / 3; }
    meshTris.set(m, t);
  }
  for (const n of root.listNodes()) {
    const m = n.getMesh(); if (!m) continue;
    draws += m.listPrimitives().length;          // instanced: one draw per primitive for all copies
    const inst = n.getExtension('EXT_mesh_gpu_instancing');
    const count = inst ? inst.getAttribute('TRANSLATION')?.getCount() || 1 : 1;
    tris += meshTris.get(m); trisInst += meshTris.get(m) * count;
  }
  let bytes = fs.statSync(f).size;
  const bin = f.replace(/\.gltf$/, '.bin');
  if (f.endsWith('.gltf') && fs.existsSync(bin)) bytes += fs.statSync(bin).size;
  for (const tex of root.listTextures()) {
    const uri = tex.getURI() || `${c.file}#${tex.getName()}`;
    seenTex.set(uri, tex.getImage()?.byteLength || 0);
  }
  per[`${c.id}_${c.lod}`] = { ...c, ms, draws, tris: trisInst, uniqueTris: tris, geomBytes: bytes };
}
const sum = (lod, k) => chunks.filter(c => c.lod === lod).reduce((a, c) => a + per[`${c.id}_${lod}`][k], 0);
const texMB = [...seenTex.values()].reduce((a, b) => a + b, 0) / 1e6;
console.log(`chunks: ${chunks.length / 2}, LOD switch at ${SWITCH} m`);
for (const lod of [0, 1]) {
  console.log(`LOD${lod}: files ${(sum(lod, 'geomBytes') / 1e6).toFixed(1)} MB, parse ${sum(lod, 'ms').toFixed(0)} ms, ` +
    `draw calls ${sum(lod, 'draws')}, triangles ${(sum(lod, 'tris') / 1e6).toFixed(2)} M`);
}
console.log(`textures (each counted once): ${seenTex.size} files, ${texMB.toFixed(1)} MB`);
// a street-level camera in the middle of the district
const ids = [...new Set(chunks.map(c => c.id))];
const b = ids.map(id => chunks.find(c => c.id === id).bounds);
const cx = (Math.min(...b.map(x => x[0])) + Math.max(...b.map(x => x[2]))) / 2;
const cy = (Math.min(...b.map(x => x[1])) + Math.max(...b.map(x => x[3]))) / 2;
let draws = 0, tris = 0, near = 0;
for (const id of ids) {
  const bb = chunks.find(c => c.id === id).bounds;
  const dx = Math.max(bb[0] - cx, 0, cx - bb[2]), dy = Math.max(bb[1] - cy, 0, cy - bb[3]);
  const lod = Math.hypot(dx, dy) < SWITCH ? 0 : 1;
  if (!lod) near++;
  draws += per[`${id}_${lod}`].draws; tris += per[`${id}_${lod}`].tris;
}
console.log(`street camera in the middle: ${near} chunks at LOD0, ${ids.length - near} at LOD1, ` +
  `${draws} draw calls, ${(tris / 1e6).toFixed(2)} M triangles before frustum culling`);
