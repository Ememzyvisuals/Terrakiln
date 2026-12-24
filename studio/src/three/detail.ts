import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { OPEN_STRIDE, type Pack } from '../worker/build';

// ---------------------------------------------------------------- style pack photo textures
const texCache = new Map<string, THREE.Texture>();
const loader = new THREE.TextureLoader();
function tex(file: string | null | undefined, srgb: boolean, repeat: number) {
  if (!file) return null;
  const key = `${file}:${repeat}`;
  let t = texCache.get(key);
  if (!t) {
    t = loader.load(`/stylepacks/tex/${file}`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.repeat.set(repeat, repeat);
    texCache.set(key, t);
  }
  return t;
}

/** Which pack texture each scene material uses, and how many metres one tile of it covers. */
const SLOTS: Record<string, [string, number]> = {
  wall: ['plaster', 3], roof_rust: ['zinc_rust', 2.5], roof_galv: ['zinc_galv', 2.5], roof_flat: ['roofdeck', 4],
  road: ['asphalt', 6], ground: ['ground', 12], green: ['grass', 6], sand: ['sand', 6], paved: ['paving', 3], plain: ['concrete', 3],
};

export function applyPackTextures(mats: Record<string, THREE.MeshStandardMaterial>, pack: Pack | null) {
  for (const [slot, [kind, metres]] of Object.entries(SLOTS)) {
    const m = mats[slot]; if (!m) continue;
    const t = pack?.textures?.[kind];
    m.map = tex(t?.c, true, 1 / metres);
    m.normalMap = tex(t?.n, false, 1 / metres);
    if (m.normalMap) m.normalScale.set(0.8, 0.8);
    m.needsUpdate = true;
  }
}

// ---------------------------------------------------------------- window and shop openings
function box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) {
  const g = new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - z0);
  g.translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  return g;
}
const D = 0.2; // reveal depth in metres
/** A unit opening, 1 x 1, centred on the wall face; +z points out of the wall. */
function openingParts() {
  // the reveal: four inward faces, tinted per instance with the wall colour
  const rv: THREE.BufferGeometry[] = [];
  const q = (w: number, h: number, rx: number, ry: number, x: number, y: number, z: number) => {
    const p = new THREE.PlaneGeometry(w, h); p.rotateX(rx); p.rotateY(ry); p.translate(x, y, z); rv.push(p);
  };
  q(D, 1, 0, Math.PI / 2, -0.5, 0, -D / 2); q(D, 1, 0, -Math.PI / 2, 0.5, 0, -D / 2);
  q(1, D, -Math.PI / 2, 0, 0, 0.5, -D / 2); q(1, D, Math.PI / 2, 0, 0, -0.5, -D / 2);
  const reveal = mergeGeometries(rv);
  const glass = new THREE.PlaneGeometry(0.98, 0.98); glass.translate(0, 0, -D + 0.04);
  const t = 0.05;
  const frame = mergeGeometries([
    box(-0.5, -0.5 + t, -0.5, 0.5, -D + 0.02, -D + 0.09), box(0.5 - t, 0.5, -0.5, 0.5, -D + 0.02, -D + 0.09),
    box(-0.5, 0.5, 0.5 - t, 0.5, -D + 0.02, -D + 0.09), box(-0.5, 0.5, -0.5, -0.5 + t, -D + 0.02, -D + 0.09),
    box(-0.015, 0.015, -0.5, 0.5, -D + 0.03, -D + 0.08), box(-0.5, 0.5, 0.18, 0.2, -D + 0.03, -D + 0.08),
  ]);
  const sill = box(-0.58, 0.58, -0.56, -0.5, -0.02, 0.11);
  const barList: THREE.BufferGeometry[] = [];
  for (let k = 1; k < 8; k++) barList.push(box(-0.5 + k / 8 - 0.008, -0.5 + k / 8 + 0.008, -0.5, 0.5, 0.02, 0.035));
  for (const y of [-0.25, 0.25]) barList.push(box(-0.5, 0.5, y - 0.01, y + 0.01, 0.035, 0.05));
  barList.push(box(-0.52, 0.52, -0.52, -0.49, 0.01, 0.05), box(-0.52, 0.52, 0.49, 0.52, 0.01, 0.05), box(-0.52, -0.49, -0.52, 0.52, 0.01, 0.05), box(0.49, 0.52, -0.52, 0.52, 0.01, 0.05));
  const bars = mergeGeometries(barList);
  const shutter = new THREE.PlaneGeometry(1, 1); shutter.translate(0, 0, -D + 0.05);
  const box2 = box(-0.5, 0.5, 0.47, 0.5, -D, 0.02); // the shutter's roll box at the top
  return { reveal, glass, frame, sill, bars, shutter, rollbox: box2 };
}

let shutterTex: THREE.Texture | null = null;
export interface OpeningSet { group: THREE.Group; litGlass: THREE.MeshStandardMaterial; update: (eye: THREE.Vector3) => void; full: () => THREE.Group }

/** Far off, a window frame and its bars are a flat card with holes (as Terrakiln's own far LOD);
 * near the camera they swap for real bars and frames. */
function cardTexture(kind: 'frame' | 'bars') {
  const S = 256, c = document.createElement('canvas'); c.width = c.height = S;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, S, S);
  if (kind === 'frame') {
    g.fillStyle = '#d9dadb'; const t = 12;
    g.fillRect(0, 0, S, t); g.fillRect(0, S - t, S, t); g.fillRect(0, 0, t, S); g.fillRect(S - t, 0, t, S);
    g.fillRect(S / 2 - 3, 0, 6, S); g.fillRect(0, S * 0.3 - 3, S, 5);
  } else {
    g.fillStyle = '#1b1c1e';
    for (let k = 1; k < 8; k++) g.fillRect((k / 8) * S - 2, 0, 4, S);
    for (const y of [0.25, 0.75]) g.fillRect(0, y * S - 3, S, 6);
    g.lineWidth = 8; g.strokeStyle = '#1b1c1e'; g.strokeRect(4, 4, S - 8, S - 8);
  }
  const tx = new THREE.CanvasTexture(c); tx.colorSpace = THREE.SRGBColorSpace; tx.anisotropy = 4;
  return tx;
}
let frameCard: THREE.Texture | null = null, barsCard: THREE.Texture | null = null;
const NEAR = 2500; // real frames and bars for the nearest windows

export function makeOpenings(o: Float32Array, pack: Pack | null): OpeningSet | null {
  const n = o.length / OPEN_STRIDE;
  if (!n) return null;
  const parts = openingParts();
  const win: number[] = [], shop: number[] = [], barred: number[] = [], lit: number[] = [], dark: number[] = [];
  for (let i = 0; i < n; i++) {
    const k = o[i * OPEN_STRIDE + 8];
    if (k === 1) shop.push(i); else { win.push(i); if (o[i * OPEN_STRIDE + 7]) barred.push(i); (o[i * OPEN_STRIDE + 6] ? lit : dark).push(i); }
  }
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), c = new THREE.Color();
  const group = new THREE.Group(); group.name = 'Windows';
  const inst = (g: THREE.BufferGeometry, mat: THREE.Material, ids: number[], name: string, tint = false, shadow = false) => {
    if (!ids.length) return;
    const im = new THREE.InstancedMesh(g, mat, ids.length); im.name = name;
    ids.forEach((i, j) => {
      const b = i * OPEN_STRIDE;
      p.set(o[b], o[b + 1], o[b + 2]); q.setFromAxisAngle(up, o[b + 3]); s.set(o[b + 4], o[b + 5], 1);
      m4.compose(p, q, s); im.setMatrixAt(j, m4);
      if (tint) { c.setRGB(o[b + 9], o[b + 10], o[b + 11], THREE.LinearSRGBColorSpace); im.setColorAt(j, c); }
    });
    im.castShadow = shadow; im.receiveShadow = true;
    im.computeBoundingSphere();
    group.add(im);
  };
  frameCard ??= cardTexture('frame'); barsCard ??= cardTexture('bars');
  const cardG = new THREE.PlaneGeometry(1, 1);
  const frameCardG = cardG.clone(); frameCardG.translate(0, 0, -D + 0.07);
  const barsCardG = cardG.clone(); barsCardG.translate(0, 0, 0.035);
  const reveal = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 });
  const glass = new THREE.MeshStandardMaterial({ color: 0x2b3640, roughness: 0.06, metalness: 0.6, envMapIntensity: 1.3 });
  const litGlass = new THREE.MeshStandardMaterial({ color: 0x2b3640, roughness: 0.06, metalness: 0.6, envMapIntensity: 1.3, emissive: new THREE.Color(0xffc37a), emissiveIntensity: 0 });
  const frame = new THREE.MeshStandardMaterial({ color: 0xd9dadb, roughness: 0.35, metalness: 0.65 });
  const sill = new THREE.MeshStandardMaterial({ color: 0xe6e2da, roughness: 0.85 });
  const iron = new THREE.MeshStandardMaterial({ color: 0x1b1c1e, roughness: 0.55, metalness: 0.5 });
  shutterTex ??= (() => {
    const t = pack?.textures?.shutter?.c ? new THREE.TextureLoader().load(`/stylepacks/tex/${pack.textures.shutter.c}`) : null;
    if (t) { t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(2, 1.4); }
    return t;
  })();
  const shutter = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, metalness: 0.55, map: shutterTex });
  inst(parts.reveal, reveal, [...win, ...shop], 'Reveals', true);
  inst(parts.glass, glass, dark, 'Glass');
  inst(parts.glass, litGlass, lit, 'Glass lit');
  const frameCardM = new THREE.MeshStandardMaterial({ map: frameCard, alphaTest: 0.5, roughness: 0.35, metalness: 0.6 });
  const barsCardM = new THREE.MeshStandardMaterial({ map: barsCard, alphaTest: 0.5, roughness: 0.55, metalness: 0.5, side: THREE.DoubleSide });
  inst(frameCardG, frameCardM, win, 'Frames far');
  inst(barsCardG, barsCardM, barred, 'Bars far');
  inst(parts.sill, sill, win, 'Sills');
  // near set: real 3D frames and bars, refilled as the camera moves
  const nearFrame = new THREE.InstancedMesh(parts.frame, frame, NEAR); nearFrame.name = 'Frames';
  const nearBars = new THREE.InstancedMesh(parts.bars, iron, NEAR); nearBars.name = 'Burglar bars';
  nearFrame.count = 0; nearBars.count = 0; nearFrame.frustumCulled = nearBars.frustumCulled = false;
  group.add(nearFrame, nearBars);
  const farFrame = group.getObjectByName('Frames far') as THREE.InstancedMesh | undefined;
  const farBars = group.getObjectByName('Bars far') as THREE.InstancedMesh | undefined;
  const winIdx = new Map(win.map((i, j) => [i, j])), barIdx = new Map(barred.map((i, j) => [i, j]));
  const matOf = (i: number, out: THREE.Matrix4) => {
    const b = i * OPEN_STRIDE; p.set(o[b], o[b + 1], o[b + 2]); q.setFromAxisAngle(up, o[b + 3]); s.set(o[b + 4], o[b + 5], 1); return out.compose(p, q, s);
  };
  const zero = new THREE.Matrix4().makeScale(0, 0, 0);
  let shown: number[] = [];
  const last = new THREE.Vector3(1e9, 0, 0);
  const update = (eye: THREE.Vector3) => {
    if (eye.distanceToSquared(last) < 64) return;
    last.copy(eye);
    // put the old near ones back on their cards
    for (const i of shown) {
      const wj = winIdx.get(i); if (wj !== undefined && farFrame) farFrame.setMatrixAt(wj, matOf(i, m4));
      const bj = barIdx.get(i); if (bj !== undefined && farBars) farBars.setMatrixAt(bj, matOf(i, m4));
    }
    const R2 = 160 * 160;
    const near: [number, number][] = [];
    for (const i of win) {
      const b = i * OPEN_STRIDE, dx = o[b] - eye.x, dy = o[b + 1] - eye.y, dz = o[b + 2] - eye.z, d = dx * dx + dy * dy + dz * dz;
      if (d < R2) near.push([d, i]);
    }
    near.sort((a, b2) => a[0] - b2[0]);
    shown = near.slice(0, NEAR).map((x) => x[1]);
    let nb = 0;
    shown.forEach((i, j) => {
      matOf(i, m4); nearFrame.setMatrixAt(j, m4);
      const wj = winIdx.get(i); if (wj !== undefined && farFrame) farFrame.setMatrixAt(wj, zero);
      const bj = barIdx.get(i);
      if (bj !== undefined) { nearBars.setMatrixAt(nb++, m4); farBars?.setMatrixAt(bj, zero); }
    });
    nearFrame.count = shown.length; nearBars.count = nb;
    for (const x of [nearFrame, nearBars, farFrame, farBars]) if (x) x.instanceMatrix.needsUpdate = true;
  };
  inst(parts.shutter, shutter, shop, 'Shop shutters', true);
  inst(parts.rollbox, shutter, shop, 'Shutter boxes', true);
  /** For the download: every window gets its real frame and bars, not the far cards. */
  const full = () => {
    const g = new THREE.Group(); g.name = 'Windows';
    for (const c of group.children) if (!['Frames far', 'Bars far', 'Frames', 'Burglar bars'].includes(c.name)) g.add(c.clone());
    const all = (geo: THREE.BufferGeometry, mat: THREE.Material, ids: number[], name: string) => {
      if (!ids.length) return;
      const im = new THREE.InstancedMesh(geo, mat, ids.length); im.name = name;
      ids.forEach((i, j) => im.setMatrixAt(j, matOf(i, m4)));
      g.add(im);
    };
    all(parts.frame, frame, win, 'Frames'); all(parts.bars, iron, barred, 'Burglar bars');
    return g;
  };
  return { group, litGlass, update, full };
}

// ---------------------------------------------------------------- Terrakiln models
const gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const modelCache = new Map<string, Promise<{ geo: THREE.BufferGeometry; mat: THREE.Material }[]>>();
function loadModel(file: string) {
  let pr = modelCache.get(file);
  if (!pr) {
    pr = gltf.loadAsync(`/props/${file}`).then((g) => {
      const out: { geo: THREE.BufferGeometry; mat: THREE.Material }[] = [];
      g.scene.updateMatrixWorld(true);
      g.scene.traverse((ob) => {
        const me = ob as THREE.Mesh;
        if (!me.isMesh) return;
        // meshopt files keep positions as small normalised integers; turn them back into floats
        // before baking the node transform in, or the shape is crushed
        const src = me.geometry, geo = new THREE.BufferGeometry();
        for (const k of ['position', 'normal', 'uv']) {
          const a = src.getAttribute(k) as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined; if (!a) continue;
          const f = new Float32Array(a.count * a.itemSize);
          for (let i = 0; i < a.count; i++) for (let c = 0; c < a.itemSize; c++) f[i * a.itemSize + c] = a.getComponent(i, c);
          geo.setAttribute(k, new THREE.BufferAttribute(f, a.itemSize));
        }
        if (src.index) geo.setIndex(src.index.clone());
        geo.applyMatrix4(me.matrixWorld);
        out.push({ geo, mat: me.material as THREE.Material });
      });
      return out;
    });
    modelCache.set(file, pr);
  }
  return pr;
}

const PROP_NAME: [RegExp, string][] = [[/car_|taxi/, 'Cars'], [/danfo|bus/, 'Buses'], [/keke|okada/, 'Keke and okada'], [/pole|streetlight/, 'Poles and lights'],
  [/tree|palm/, 'Trees'], [/tank/, 'Water tanks'], [/ac_unit|generator/, 'AC units'], [/stall|parasol|kiosk/, 'Stalls']];

/** Instanced Terrakiln models: one draw per model part. Each kind shows within its own range of the
 * camera, refilled as the camera moves, so a busy place stays smooth (Terrakiln's LODs, in the browser). */
export async function makeProps(props: Record<string, Float32Array>) {
  const groups = new Map<string, THREE.Group>();
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  const sets: { t: Float32Array; meshes: THREE.InstancedMesh[]; range: number }[] = [];
  await Promise.all(Object.entries(props).map(async ([file, t]) => {
    const parts = await loadModel(file).catch(() => null);
    if (!parts) return;
    const name = PROP_NAME.find(([r]) => r.test(file))?.[1] || 'Props';
    const grp = groups.get(name) || (groups.set(name, new THREE.Group()), groups.get(name)!);
    grp.name = name;
    const n = t.length / 5;
    const range = /pole|streetlight/.test(file) ? 900 : /tree|palm/.test(file) ? 550 : /tank/.test(file) ? 450 : /ac_unit/.test(file) ? 220 : 420;
    const meshes: THREE.InstancedMesh[] = [];
    for (const part of parts) {
      const im = new THREE.InstancedMesh(part.geo, part.mat, n);
      im.name = file.replace('.glb', '');
      im.count = 0; im.frustumCulled = false;
      im.castShadow = /tree|palm|danfo|bus|tank|pole/.test(file); im.receiveShadow = true;
      im.userData.all = t;
      meshes.push(im); grp.add(im);
    }
    sets.push({ t, meshes, range });
  }));
  const last = new THREE.Vector3(1e9, 0, 0);
  const update = (eye: THREE.Vector3, force = false) => {
    if (!force && eye.distanceToSquared(last) < 64) return;
    last.copy(eye);
    for (const st of sets) {
      const t = st.t, n = t.length / 5, R2 = st.range * st.range;
      let k = 0;
      for (let i = 0; i < n; i++) {
        const dx = t[i * 5] - eye.x, dz = t[i * 5 + 2] - eye.z, dy = (t[i * 5 + 1] - eye.y) * 0.5;
        if (dx * dx + dz * dz + dy * dy > R2) continue;
        p.set(t[i * 5], t[i * 5 + 1], t[i * 5 + 2]); q.setFromAxisAngle(up, t[i * 5 + 3]); s.setScalar(t[i * 5 + 4]);
        m4.compose(p, q, s);
        for (const im of st.meshes) im.setMatrixAt(k, m4);
        k++;
      }
      for (const im of st.meshes) { im.count = k; im.instanceMatrix.needsUpdate = true; }
    }
  };
  /** Every model at once, for the download. */
  const full = (g: THREE.Object3D) => {
    const out = new THREE.Group(); out.name = g.name;
    for (const c of g.children) {
      const im = c as THREE.InstancedMesh; const t = im.userData.all as Float32Array; if (!t) continue;
      const n = t.length / 5;
      const all = new THREE.InstancedMesh(im.geometry, im.material, n); all.name = im.name;
      for (let i = 0; i < n; i++) { p.set(t[i * 5], t[i * 5 + 1], t[i * 5 + 2]); q.setFromAxisAngle(up, t[i * 5 + 3]); s.setScalar(t[i * 5 + 4]); all.setMatrixAt(i, m4.compose(p, q, s)); }
      out.add(all);
    }
    return out;
  };
  return { groups: [...groups.values()], update, full };
}
