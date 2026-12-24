// Turns map features, ground heights and a style pack into meshes. Runs in a worker.
import earcut from 'earcut';
import { MeshBuilder, hex, pick, rand, shade, type MeshOut, type RGB, type V2, type V3 } from './mesh';
import { area, centroid, clipLine, clipRing, orientedBox, pointInRing } from './poly';
import type { BBox, Feature, Terrain } from '../lib/types';

export interface Pack {
  name: string;
  floor_height?: number;
  ground_height?: number;
  floors_by_area?: [number, number[]][];
  wall_colors: string[];
  base_colors?: string[];
  roof_rules?: { kiosk_area?: number; flat_from_floors?: number; hipped_min_rectangularity?: number };
  style_options?: { roof_colors?: string[] };
  street_rules?: { sidewalk_tones?: string[] };
  trim_colors?: string[];
  shutter_colors?: string[];
  shop_ground_chance_on_front?: number;
  props?: Record<string, null | { file?: string; files?: string[]; per_100m?: Record<string, number>; spacing?: number; classes?: string[] }>;
  textures?: Record<string, { c: string; n: string | null }>;
}

/** Terrakiln models the web build ships (public/props). */
export const WEB_PROPS = ['car_camry_white', 'car_camry_silver', 'car_camry_black', 'car_corolla_red', 'car_corolla_blue', 'car_corolla_grey',
  'car_lexus_ls', 'taxi_camry', 'danfo_crafter', 'bus_crafter', 'keke', 'cargo_keke', 'okada', 'electric_pole', 'streetlight', 'water_tank',
  'ac_unit', 'ac_unit_rusted', 'generator', 'tree_a', 'tree_b', 'tree_c', 'tree_young', 'palm_a', 'palm_b', 'palm_c', 'stall_c', 'parasol_a', 'container_kiosk'];
const BARS_PACKS = ['lagos', 'accra', 'east_africa', 'nairobi', 'sahel', 'north_africa', 'cairo', 'johannesburg', 'south_asia'];

export interface BuildInput {
  bbox: BBox;
  features: Feature[];
  terrain: Terrain | null;
  pack: Pack;
  options: { base: boolean; trees: boolean; heightScale: number };
}

export type MatKind = 'ground' | 'wall' | 'roof' | 'roof_rust' | 'roof_galv' | 'roof_flat' | 'road' | 'water' | 'green' | 'sand' | 'base' | 'rail' | 'paved' | 'plain';
export interface Layer { name: string; mesh: MeshOut; material: MatKind }
/** One wall opening: x, y, z (centre on the wall face), yaw, width, height, lit, bars, kind (0 window, 1 shop shutter), r, g, b (reveal / shutter tint). */
export const OPEN_STRIDE = 12;
export interface BuildOutput {
  layers: Layer[];
  openings: Float32Array;
  /** Terrakiln models placed in the scene: file name to x, y, z, yaw, scale. */
  props: Record<string, Float32Array>;
  trees: Float32Array; // x, y, z, scale per tree
  size: [number, number];
  stats: { buildings: number; roads: number; trees: number; triangles: number; minH: number; maxH: number };
}

class Proj {
  kx: number; ky: number; lon0: number; lat0: number;
  constructor(b: BBox) {
    this.lon0 = (b[0] + b[2]) / 2; this.lat0 = (b[1] + b[3]) / 2;
    const lat = (this.lat0 * Math.PI) / 180;
    this.ky = 111132.92 - 559.82 * Math.cos(2 * lat) + 1.175 * Math.cos(4 * lat);
    this.kx = 111412.84 * Math.cos(lat) - 93.5 * Math.cos(3 * lat);
  }
  p(ll: [number, number]): V2 { return [(ll[0] - this.lon0) * this.kx, -(ll[1] - this.lat0) * this.ky]; }
}

const ROAD_W: Record<string, number> = {
  motorway: 14, trunk: 12, primary: 10, secondary: 9, tertiary: 8, unclassified: 6, residential: 6,
  living_street: 5, service: 4, pedestrian: 5, track: 3, footway: 2, path: 1.6, cycleway: 2, steps: 2,
  motorway_link: 6, trunk_link: 6, primary_link: 6, secondary_link: 6, tertiary_link: 5, busway: 7,
};
const ROAD_RANK: Record<string, number> = { motorway: 9, trunk: 8, primary: 7, secondary: 6, tertiary: 5, unclassified: 4, residential: 4, living_street: 3, service: 2, pedestrian: 2 };
const ROOF_TONES: Record<string, string[]> = {
  rusty: ['#7f4a32', '#8d5a3a', '#6f4430', '#9a6646', '#7a5541'],
  galvanised: ['#9ea6a8', '#8f979a', '#b0b5b4', '#a3a9a6'],
};
const FLAT_ROOF = ['#8c877e', '#7f7a72', '#96918a', '#6f6b66', '#9b948a', '#857a6e', '#7a7f80'];

export function build(input: BuildInput): BuildOutput {
  acCount.n = 0;
  const { bbox, features, terrain, pack, options } = input;
  const P = new Proj(bbox);
  const [x0, y0] = P.p([bbox[0], bbox[3]]);
  const [x1, y1] = P.p([bbox[2], bbox[1]]);
  const W = x1 - x0, H = y1 - y0;

  // ground height at a point, from the terrain grid
  const h0 = terrain ? terrain.min : 0;
  const ground = (x: number, y: number) => {
    if (!terrain) return 0;
    const fx = ((x - x0) / W) * (terrain.cols - 1), fy = ((y - y0) / H) * (terrain.rows - 1);
    const c0 = Math.max(0, Math.min(terrain.cols - 2, Math.floor(fx))), r0 = Math.max(0, Math.min(terrain.rows - 2, Math.floor(fy)));
    const tx = Math.min(1, Math.max(0, fx - c0)), ty = Math.min(1, Math.max(0, fy - r0));
    const t = terrain.heights, C = terrain.cols;
    const a = t[r0 * C + c0] * (1 - tx) + t[r0 * C + c0 + 1] * tx;
    const b = t[(r0 + 1) * C + c0] * (1 - tx) + t[(r0 + 1) * C + c0 + 1] * tx;
    return (a * (1 - ty) + b * ty - h0) * options.heightScale;
  };

  const layers: Layer[] = [];
  const stats = { buildings: 0, roads: 0, trees: 0, triangles: 0, minH: 0, maxH: 0 };

  // ---- ground
  const groundMesh = new MeshBuilder();
  const baseMesh = new MeshBuilder();
  const n = terrain ? terrain.cols : 2;
  const gTone = hex('#f2efe9');
  const gp = (c: number, r: number): V3 => {
    const x = x0 + (W * c) / (n - 1), y = y0 + (H * r) / (n - 1);
    return [x, ground(x, y), y];
  };
  for (let r = 0; r < n - 1; r++) for (let c = 0; c < n - 1; c++) {
    const a = gp(c, r), b = gp(c + 1, r), d = gp(c, r + 1), e = gp(c + 1, r + 1);
    const tone = shade(gTone, 0.9 + 0.14 * rand(`${c},${r}`));
    groundMesh.tri(a, d, b, tone, [a[0], a[2]], [d[0], d[2]], [b[0], b[2]]);
    groundMesh.tri(b, d, e, tone, [b[0], b[2]], [d[0], d[2]], [e[0], e[2]]);
  }
  let minY = Infinity;
  if (terrain) for (let i = 0; i < terrain.heights.length; i++) minY = Math.min(minY, (terrain.heights[i] - h0) * options.heightScale);
  else minY = 0;
  if (options.base) {
    const bottom = minY - 12;
    const side = hex('#2a2521');
    const edge = (pts: V3[]) => {
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1];
        baseMesh.quad([a[0], bottom, a[2]], [b[0], bottom, b[2]], b, a, side);
      }
    };
    const N: V3[] = [], S: V3[] = [], E: V3[] = [], Wv: V3[] = [];
    for (let i = 0; i < n; i++) { N.push(gp(i, 0)); S.push(gp(n - 1 - i, n - 1)); E.push(gp(n - 1, i)); Wv.push(gp(0, n - 1 - i)); }
    edge(N.slice().reverse()); edge(E.slice().reverse()); edge(S.slice().reverse()); edge(Wv.slice().reverse());
    baseMesh.quad([x0, bottom, y0], [x1, bottom, y0], [x1, bottom, y1], [x0, bottom, y1], shade(side, 0.6));
  }
  layers.push({ name: 'Ground', mesh: groundMesh.out(), material: 'ground' });

  // ---- flat areas draped on the ground
  const water = new MeshBuilder(), green = new MeshBuilder(), paved = new MeshBuilder(), sand = new MeshBuilder();
  const props: Record<string, number[]> = {};
  const addProp = (file: string, x: number, y: number, z: number, yaw: number, sc = 1) => { (props[file] ||= []).push(x, y, z, yaw, sc); };
  const have = new Set(WEB_PROPS.map((f) => f + '.glb'));
  const filesOf = (k: string): string[] => {
    const d = pack.props?.[k];
    const list = d ? (d.files || (d.file ? [d.file] : [])) : [];
    return list.filter((f) => have.has(f));
  };
  const drape = (m: MeshBuilder, f: Feature, lift: number, tone: RGB, flatAt?: number) => {
    for (const rings of [f.rings!]) {
      const rs = rings.map((r) => clipRing(r.map((q) => P.p(q)), x0, y0, x1, y1)).filter((r) => r.length >= 3);
      if (!rs.length || Math.abs(area(rs[0])) < 1) continue;
      const flat: number[] = [], holes: number[] = [];
      rs.forEach((r, i) => { if (i) holes.push(flat.length / 2); for (const p of r) flat.push(p[0], p[1]); });
      const tri = earcut(flat, holes);
      const v = (i: number): V3 => {
        const x = flat[i * 2], y = flat[i * 2 + 1];
        return [x, flatAt ?? ground(x, y) + lift, y];
      };
      for (let i = 0; i < tri.length; i += 3) {
        let a = v(tri[i]), b = v(tri[i + 1]), c = v(tri[i + 2]);
        if ((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]) > 0) [b, c] = [c, b];
        m.tri(a, b, c, tone, [a[0], a[2]], [b[0], b[2]], [c[0], c[2]]);
      }
    }
  };
  const waterTone = hex('#3d6f7d');
  for (const f of features) {
    if (f.kind === 'water' && f.rings) {
      const pts = f.rings[0].map((q) => P.p(q)).filter((p) => p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1);
      let lvl = Infinity; for (const p of pts) lvl = Math.min(lvl, ground(p[0], p[1]));
      drape(water, f, 0, waterTone, (isFinite(lvl) ? lvl : 0) + 0.05);
    } else if (f.kind === 'green' && f.rings) drape(green, f, 0.06, shade(hex(f.tags.landuse === 'forest' || f.tags.natural === 'wood' ? '#b9c9a8' : '#e4ecd6'), 0.85 + 0.15 * rand(f.id)));
    else if (f.kind === 'sand' && f.rings) drape(sand, f, 0.05, hex('#f4efe6'));
    else if (f.kind === 'paved' && f.rings) drape(paved, f, 0.1, shade(hex('#f0ede6'), 0.9 + 0.1 * rand(f.id)));
  }
  // sea: terrain below sea level reads as open water
  const seaLevel = terrain && terrain.min < -1 ? (0 - h0) * options.heightScale : null;
  if (seaLevel !== null) {
    const lvl = seaLevel;
    water.quad([x0, lvl, y0], [x0, lvl, y1], [x1, lvl, y1], [x1, lvl, y0], waterTone);
  }

  // ---- lines: roads, rail, waterways
  const roads = new MeshBuilder(), rail = new MeshBuilder();
  const asphalt = hex('#d8d8d8'), foot = hex('#a8a49b'), railTone = hex('#5a4b40');
  // road sample points on a coarse grid, to find which walls face a street
  const roadGrid = new Map<string, [number, number, number][]>();
  const gkey = (x: number, y: number) => `${Math.floor(x / 20)},${Math.floor(y / 20)}`;
  const nearRoad = (x: number, y: number, r: number) => {
    const gx = Math.floor(x / 20), gy = Math.floor(y / 20);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
      for (const p of roadGrid.get(`${gx + i},${gy + j}`) || []) if (Math.hypot(p[0] - x, p[1] - y) < r + p[2] / 2) return true;
    }
    return false;
  };
  let nCars = 0;
  const ribbon = (m: MeshBuilder, line: V2[], w: number, tone: RGB, lift: number, heightAt?: (i: number, t: number) => number) => {
    const pts = line;
    const L: V3[] = [], R: V3[] = [];
    let along = 0;
    const us: number[] = [];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
      let dx = b[0] - a[0], dy = b[1] - a[1];
      const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
      const nx = -dy * w / 2, ny = dx * w / 2;
      if (i) along += Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]);
      const y = heightAt ? heightAt(i, along) : ground(p[0], p[1]) + lift;
      L.push([p[0] + nx, heightAt ? y : ground(p[0] + nx, p[1] + ny) + lift, p[1] + ny]);
      R.push([p[0] - nx, heightAt ? y : ground(p[0] - nx, p[1] - ny) + lift, p[1] - ny]);
      us.push(along);
    }
    for (let i = 0; i < pts.length - 1; i++) {
      let a = L[i], b = R[i], c = R[i + 1], d = L[i + 1];
      const ua: V2 = [0, us[i]], ub: V2 = [w, us[i]], uc: V2 = [w, us[i + 1]], ud: V2 = [0, us[i + 1]];
      const up = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]) < 0;
      if (up) m.quad(a, b, c, d, tone, ua, ub, uc, ud); else m.quad(a, d, c, b, tone, ua, ud, uc, ub);
    }
    return { L, R };
  };
  const lineFeatures = features.filter((f) => f.line && (f.kind === 'road' || f.kind === 'rail' || f.kind === 'waterway'));
  lineFeatures.sort((a, b) => (ROAD_RANK[a.tags.highway] || 0) - (ROAD_RANK[b.tags.highway] || 0));
  for (const f of lineFeatures) {
    if (f.tags.tunnel === 'yes' || f.tags.layer?.startsWith('-')) continue;
    if (f.tags.highway === 'proposed' || f.tags.highway === 'construction') continue;
    const pieces = clipLine(f.line!.map((q) => P.p(q)), x0, y0, x1, y1);
    for (const line of pieces) {
      if (line.length < 2) continue;
      const bridge = f.tags.bridge && f.tags.bridge !== 'no';
      let heightAt: ((i: number, t: number) => number) | undefined;
      if (bridge) {
        let total = 0; for (let i = 1; i < line.length; i++) total += Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]);
        const ha = ground(line[0][0], line[0][1]), hb = ground(line[line.length - 1][0], line[line.length - 1][1]);
        const deck = Math.max(ha, hb, seaLevel !== null ? seaLevel + 4 : -Infinity);
        heightAt = (_i, t) => deck + 0.6 + Math.sin(Math.PI * (t / (total || 1))) * Math.min(3, total * 0.01);
      }
      if (f.kind === 'waterway') {
        const w = f.tags.waterway === 'river' ? 14 : f.tags.waterway === 'canal' ? 9 : 2.5;
        ribbon(water, line, w, waterTone, 0.04);
      } else if (f.kind === 'rail') {
        ribbon(rail, line, 3.2, railTone, 0.22, heightAt);
      } else {
        const hw = f.tags.highway;
        const w = (f.tags.width && parseFloat(f.tags.width)) || ROAD_W[hw] || 5;
        const isFoot = ['footway', 'path', 'cycleway', 'steps', 'track', 'bridleway'].includes(hw);
        if (isFoot && !bridge && w < 2.5) { ribbon(roads, line, w, foot, 0.14); continue; }
        const lift = 0.16 + (ROAD_RANK[hw] || 1) * 0.005;
        const { L, R } = ribbon(roads, line, w, isFoot ? foot : asphalt, lift, heightAt);
        stats.roads++;
        if (!isFoot) {
          // samples for the street-front test, and street life: parked and passing vehicles, poles, lights
          let acc = 0;
          for (let i = 0; i < line.length - 1; i++) {
            const a = line[i], b = line[i + 1];
            const l = Math.hypot(b[0] - a[0], b[1] - a[1]); if (l < 0.01) continue;
            const ux = (b[0] - a[0]) / l, uy = (b[1] - a[1]) / l;
            for (let t = 0; t < l; t += 4) { const x = a[0] + ux * t, y = a[1] + uy * t; const k = gkey(x, y); (roadGrid.get(k) || roadGrid.set(k, []).get(k)!).push([x, y, w]); }
            if (bridge) { acc += l; continue; }
            const yaw = Math.atan2(-uy, ux);
            for (const kind of ['car', 'taxi', 'danfo', 'bus', 'keke', 'okada']) {
              let files = filesOf(kind);
              if (kind === 'car' && !files.length && pack.props?.car !== null) files = ['car_camry_white.glb', 'car_corolla_grey.glb', 'car_camry_silver.glb', 'car_corolla_blue.glb'];
              const rate = pack.props?.[kind]?.per_100m?.[hw] ?? (kind === 'car' && !pack.props?.car ? ({ residential: 0.8, tertiary: 0.6, secondary: 0.6, primary: 0.6, unclassified: 0.6 } as Record<string, number>)[hw] : 0);
              if (!files.length || !rate || nCars > 520) continue;
              const n = Math.floor((l / 100) * rate * 1.4 + rand(f.id, i * 31 + kind.length));
              for (let k = 0; k < n; k++) {
                const t = l * rand(f.id, i * 977 + k * 13 + kind.length);
                const side = rand(f.id, i * 53 + k * 7) < 0.5 ? 1 : -1;
                const off = side * Math.max(1.2, w / 2 - (kind === 'okada' ? 0.8 : 1.4));
                const x = a[0] + ux * t - uy * off, y = a[1] + uy * t + ux * off;
                const file = pick(files, f.id + kind, i * 101 + k);
                addProp(file, x, ground(x, y) + lift + 0.02, y, side > 0 ? yaw : yaw + Math.PI); nCars++;
              }
            }
            for (const kind of ['pole', 'streetlight']) {
              const d = pack.props?.[kind]; const files = filesOf(kind);
              if (!d || !files.length || !(d.classes || []).includes(hw)) continue;
              const sp = d.spacing || 34;
              for (let t = (sp - (acc % sp)) % sp; t < l; t += sp) {
                const side = kind === 'pole' ? 1 : -1;
                const off = side * (w / 2 + 0.9);
                const x = a[0] + ux * t - uy * off, y = a[1] + uy * t + ux * off;
                addProp(files[0], x, ground(x, y), y, yaw + (side > 0 ? Math.PI / 2 : -Math.PI / 2));
              }
            }
            acc += l;
          }
        }
        if (bridge) {
          // deck sides and underside
          const t = 0.9, side = hex('#8d8a83');
          for (let i = 0; i < L.length - 1; i++) {
            const dl = (p: V3): V3 => [p[0], p[1] - t, p[2]];
            roads.quad(L[i], dl(L[i]), dl(L[i + 1]), L[i + 1], side);
            roads.quad(R[i + 1], dl(R[i + 1]), dl(R[i]), R[i], side);
            roads.quad(dl(L[i]), dl(R[i]), dl(R[i + 1]), dl(L[i + 1]), shade(side, 0.7));
          }
        }
      }
    }
  }

  // ---- buildings
  const walls = new MeshBuilder(), roofs = new MeshBuilder(), roofsRust = new MeshBuilder(), roofsGalv = new MeshBuilder(), roofsFlat = new MeshBuilder(), plainParts = new MeshBuilder();
  const open: number[] = [];
  const bars = BARS_PACKS.includes(pack.name);
  const tanks = pack.name === 'lagos' || pack.name === 'accra' || pack.name === 'east_africa' || pack.name === 'nairobi' || pack.name === 'sahel';
  const acs = bars;
  const shopChance = pack.shop_ground_chance_on_front ?? 0;
  const fh = pack.floor_height ?? 3.0, gh = pack.ground_height ?? fh;
  const rules = pack.roof_rules || {};
  const roofColors = pack.style_options?.roof_colors || (rules.hipped_min_rectangularity ? ['rusty', 'rusty', 'galvanised'] : ['galvanised']);
  const parts = features.filter((f) => f.kind === 'building' && f.tags['building:part'] && f.rings);
  const partCentres = parts.map((f) => P.p(f.rings![0][0]));
  for (const f of features) {
    if (f.kind !== 'building' || !f.rings) continue;
    const ring0 = f.rings[0].map((q) => P.p(q));
    const c = centroid(ring0);
    if (c[0] < x0 || c[0] > x1 || c[1] < y0 || c[1] > y1) continue;
    if (!f.tags['building:part'] && parts.length && partCentres.some((p) => pointInRing(p, ring0))) {
      if (!f.tags.height && !f.tags['building:levels']) continue; // its parts draw it
    }
    if (f.tags.building === 'roof' || f.tags.building === 'construction' && !f.tags.height) { /* canopy or site: low */ }
    const rings = f.rings.map((r) => dedupe(r.map((q) => P.p(q)))).filter((r) => r.length >= 3);
    if (!rings.length) continue;
    const footArea = Math.abs(area(rings[0]));
    if (footArea < 4) continue;
    // height
    const num = (s?: string) => (s ? parseFloat(s.replace(',', '.')) : NaN);
    let levels = num(f.tags['building:levels']);
    let height = num(f.tags.height);
    if (!(levels > 0)) {
      const table = pack.floors_by_area || [[100000, [1, 2, 2, 3]]];
      const row = table.find((t) => footArea <= t[0]) || table[table.length - 1];
      levels = pick(row[1], f.id, 7);
    }
    if (!(height > 0)) height = gh + Math.max(0, levels - 1) * fh + (f.tags.building === 'roof' ? 0 : 0.6);
    if (f.tags.building === 'roof') height = Math.max(height, 3.5);
    let minH = num(f.tags.min_height);
    if (!(minH >= 0)) minH = num(f.tags['building:min_level']) > 0 ? num(f.tags['building:min_level']) * fh : 0;
    let gmin = Infinity, gmax = -Infinity;
    for (const p of rings[0]) { const g = ground(p[0], p[1]); gmin = Math.min(gmin, g); gmax = Math.max(gmax, g); }
    const baseY = gmin + minH;
    // roof
    let shape = (f.tags['roof:shape'] || '').toLowerCase();
    const obb = orientedBox(rings[0]);
    const rect = footArea / (obb.hl * obb.hw * 4);
    if (!shape) {
      if (rules.hipped_min_rectangularity && levels < (rules.flat_from_floors ?? 3) && rings.length === 1) {
        shape = rect >= (rules.hipped_min_rectangularity ?? 0.82) ? (footArea < (rules.kiosk_area ?? 30) ? 'skillion' : (rand(f.id, 3) < 0.75 ? 'hipped' : 'gabled')) : 'flat';
      } else shape = 'flat';
    }
    const pitched = shape !== 'flat' && rings.length === 1 && obb.hw > 1.2;
    let rise = num(f.tags['roof:height']);
    if (!(rise > 0)) rise = pitched ? Math.min(4, obb.hw * (shape === 'dome' || shape === 'onion' ? 1 : shape === 'skillion' ? 0.25 : 0.45)) : 0;
    const eave = gmax + Math.max(2.4, height - (pitched && f.tags.height ? rise : 0)) - (minH > 0 ? 0 : 0) + (minH > 0 ? 0 : 0);
    const top = Math.max(baseY + 2.2, gmin + Math.max(2.4, height) - (pitched && f.tags.height ? rise : 0));
    void eave;
    stats.buildings++;
    stats.maxH = Math.max(stats.maxH, top + rise);
    const wall = hex(pick(pack.wall_colors, f.id, 1));
    const plinth = pack.base_colors ? hex(pick(pack.base_colors, f.id, 2)) : shade(wall, 0.72);
    const bottom = minH > 0 ? baseY : gmin - 0.8;
    const floors = Math.max(1, Math.round(levels));
    const tower = floors >= 9 || f.tags['building:material'] === 'glass';
    const shopsHere = minH === 0 && floors <= 6 && (f.tags.shop !== undefined || ['retail', 'commercial', 'kiosk'].includes(f.tags.building) || rand(f.id, 21) < shopChance * 0.7);
    const trimTone = hex(pick(pack.trim_colors || ['#e8e4dc'], f.id, 9));
    const shutterTone = hex(pick(pack.shutter_colors || ['#8d969c', '#6d6f73'], f.id, 10));
    for (const r of rings) {
      if (r === rings[0] && minH === 0 && f.tags.building !== 'roof' && top - gmin > 2.4) {
        detailedWalls(walls, r, bottom, top, gmin + 0.75, wall, plinth, gmin, gh, fh, floors, {
          id: f.id, tower, bars: bars && floors <= 6, shops: shopsHere, ac: acs, trim: trimTone, shutter: shutterTone,
          nearRoad, open, addProp,
        });
      } else wallsFor(walls, r, rings[0] === r, bottom, top, minH > 0 ? null : gmin + 0.75, wall, plinth, fh, gmin);
    }
    const roofKind = pick(roofColors, f.id, 4);
    const roofMesh = pitched || shape === 'skillion' ? (roofKind === 'rusty' ? roofsRust : roofKind === 'galvanised' ? roofsGalv : roofs) : roofsFlat;
    const roofTone = roofMesh === roofs ? hex(pick(ROOF_TONES[roofKind] || [roofKind], f.id, 5))
      : shade(hex('#ffffff'), roofMesh === roofsFlat ? 0.5 + 0.22 * rand(f.id, 6) : 0.85 + 0.15 * rand(f.id, 5));
    void FLAT_ROOF;
    if (pitched) roofFor(roofMesh, walls, rings[0], obb, top, rise, shape, roofTone, wall);
    else {
      flatTop(roofMesh, rings, top, roofTone, minH > 0);
      if (tanks && minH === 0 && footArea > 45 && floors >= 2 && rand(f.id, 31) < 0.7) {
        // black water tanks on the roof, as on most Lagos blocks
        const cc = centroid(rings[0]); const nT = footArea > 200 && rand(f.id, 32) < 0.5 ? 2 : 1;
        for (let k = 0; k < nT; k++) {
          const p: V2 = [cc[0] + (rand(f.id, 33 + k) - 0.5) * Math.min(6, obb.hl), cc[1] + (rand(f.id, 35 + k) - 0.5) * Math.min(4, obb.hw)];
          if (pointInRing(p, rings[0])) addProp('water_tank.glb', p[0], top, p[1], rand(f.id, 37 + k) * 6.28, 0.8 + 0.2 * rand(f.id, 39));
        }
      }
      if (footArea > 60 && minH === 0) {
        // a parapet: the walls carry on a little past the roof, inside and out
        wallsFor(walls, rings[0], true, top, top + 0.7, null, shade(wall, 0.96), plinth, fh, gmin, true);
        wallsFor(walls, rings[0], false, top - 0.05, top + 0.7, null, shade(wall, 0.8), plinth, fh, gmin, true);
      }
    }
  }
  for (const [name, m, mat] of [
    ['Water', water, 'water'], ['Green', green, 'green'], ['Sand', sand, 'sand'], ['Paved', paved, 'paved'],
    ['Roads', roads, 'road'], ['Rail', rail, 'rail'], ['Walls', walls, 'wall'], ['Roofs', roofs, 'roof'], ['Roofs', roofsRust, 'roof_rust'],
    ['Roofs', roofsGalv, 'roof_galv'], ['Roofs', roofsFlat, 'roof_flat'], ['Walls', plainParts, 'plain'], ['Base', baseMesh, 'base'],
  ] as const) {
    if (m.triangles) layers.push({ name, mesh: m.out(), material: mat });
  }

  // ---- trees: OSM trees, plus a scatter in parks and woods
  const tr: number[] = [];
  if (options.trees) {
    for (const f of features) {
      if (f.kind === 'tree' && f.point) {
        const p = P.p(f.point);
        if (p[0] < x0 || p[0] > x1 || p[1] < y0 || p[1] > y1) continue;
        tr.push(p[0], ground(p[0], p[1]), p[1], 0.8 + 0.5 * rand(f.id));
      } else if (f.kind === 'green' && f.rings && !['grass', 'pitch', 'golf_course', 'cemetery', 'farmland', 'meadow', 'track', 'playground', 'stadium'].includes(f.tags.landuse || f.tags.leisure || '')) {
        const ring = clipRing(f.rings[0].map((q) => P.p(q)), x0, y0, x1, y1);
        if (ring.length < 3) continue;
        const a = Math.abs(area(ring));
        const dense = f.tags.natural === 'wood' || f.tags.landuse === 'forest' ? 1 / 60 : 1 / 260;
        const count = Math.min(1500, Math.floor(a * dense));
        let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
        for (const p of ring) { minx = Math.min(minx, p[0]); maxx = Math.max(maxx, p[0]); miny = Math.min(miny, p[1]); maxy = Math.max(maxy, p[1]); }
        let placed = 0;
        for (let k = 0; k < count * 4 && placed < count; k++) {
          const p: V2 = [minx + (maxx - minx) * rand(f.id, k * 2 + 11), miny + (maxy - miny) * rand(f.id, k * 2 + 12)];
          if (!pointInRing(p, ring)) continue;
          tr.push(p[0], ground(p[0], p[1]), p[1], 0.7 + 0.6 * rand(f.id, k + 999)); placed++;
        }
      }
    }
  }
  stats.trees = tr.length / 4;
  for (const l of layers) stats.triangles += l.mesh.positions.length / 9;
  stats.minH = minY;
  // trees as Terrakiln models: palms mixed in where the pack has them
  const treeFiles = filesOf('tree'), palmFiles = filesOf('palm');
  if (treeFiles.length) {
    for (let i = 0; i < tr.length; i += 4) {
      const id = `t${Math.round(tr[i])},${Math.round(tr[i + 2])}`;
      const file = palmFiles.length && rand(id, 1) < 0.45 ? pick(palmFiles, id, 2) : pick(treeFiles, id, 3);
      addProp(file, tr[i], tr[i + 1], tr[i + 2], rand(id, 4) * 6.28, tr[i + 3] * 1.1);
    }
  }
  const propOut: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(props)) propOut[k] = new Float32Array(v);
  stats.triangles += open.length / OPEN_STRIDE * 40;
  return { layers, openings: new Float32Array(open), props: propOut, trees: treeFiles.length ? new Float32Array(0) : new Float32Array(tr), size: [W, H], stats };
}

function dedupe(r: V2[]): V2[] {
  const out: V2[] = [];
  for (const p of r) { const q = out[out.length - 1]; if (!q || Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.05) out.push(p); }
  if (out.length > 2 && Math.hypot(out[0][0] - out[out.length - 1][0], out[0][1] - out[out.length - 1][1]) < 0.05) out.pop();
  return out;
}

function wallsFor(m: MeshBuilder, r: V2[], outer: boolean, bottom: number, top: number, band: number | null, wall: RGB, plinth: RGB, fh: number, floor0: number, plain = false) {
  const ccw = area(r) > 0; // in x, z(south) space positive area means clockwise seen from above
  let u = 0;
  for (let i = 0; i < r.length; i++) {
    const a = r[i], b = r[(i + 1) % r.length];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    // outward side: walk the ring so walls face out on the outer ring and in on holes
    const flip = ccw !== outer;
    const A = flip ? b : a, B = flip ? a : b;
    const u0 = u, u1 = u + len;
    const seg = (y0: number, y1: number, c: RGB) => {
      if (y1 <= y0) return;
      const v0 = y0 / 3, v1 = y1 / 3, s0 = u0 / 3, s1 = u1 / 3;
      void plain; void floor0; void fh;
      m.quad([A[0], y0, A[1]], [B[0], y0, B[1]], [B[0], y1, B[1]], [A[0], y1, A[1]], c, [s0, v0], [s1, v0], [s1, v1], [s0, v1]);
    };
    if (band !== null && band > bottom && band < top) { seg(bottom, band, plinth); seg(band, top, wall); } else seg(bottom, top, wall);
    u = u1;
  }
}

interface WallCtx {
  id: string; tower: boolean; bars: boolean; shops: boolean; ac: boolean; trim: RGB; shutter: RGB;
  nearRoad: (x: number, y: number, r: number) => boolean; open: number[];
  addProp: (file: string, x: number, y: number, z: number, yaw: number, sc?: number) => void;
}

/** Outer walls with real openings: windows on every floor, shop shutters on a street front. The wall
 * is cut around each opening; the frame, glass, sill and bars come in as instanced parts. */
const acCount = { n: 0 };
function detailedWalls(m: MeshBuilder, r: V2[], bottom: number, top: number, band: number, wall: RGB, plinth: RGB, floor0: number, gh: number, fh: number, floors: number, c: WallCtx) {
  const ccw = area(r) > 0;
  let U = 0;
  for (let i = 0; i < r.length; i++) {
    const a0 = r[i], b0 = r[(i + 1) % r.length];
    const A = ccw ? b0 : a0, B = ccw ? a0 : b0;
    const len = Math.hypot(B[0] - A[0], B[1] - A[1]);
    if (len < 0.05) continue;
    const ux = (B[0] - A[0]) / len, uz = (B[1] - A[1]) / len;
    const nx = -uz, nz = ux; // outward
    const yaw = Math.atan2(nx, nz);
    const P = (u: number, y: number): V3 => [A[0] + ux * u, y, A[1] + uz * u];
    const holes: [number, number, number, number][] = [];
    const mid: V2 = [A[0] + ux * len / 2 + nx * 5, A[1] + uz * len / 2 + nz * 5];
    const front = len > 3.5 && c.nearRoad(mid[0], mid[1], 6);
    // ground floor shop bays on a street front
    let shopFloor = false;
    if (c.shops && front && len >= 3.4) {
      shopFloor = true;
      const nb = Math.max(1, Math.floor(len / 3.4)), bw = len / nb;
      for (let k = 0; k < nb; k++) {
        const x0 = k * bw + 0.35, x1 = (k + 1) * bw - 0.35, z0 = floor0 + 0.12, z1 = floor0 + Math.min(2.7, gh - 0.4);
        holes.push([x0, x1, z0, z1]);
        const sh = shade(c.shutter, 0.85 + 0.25 * rand(c.id, i * 17 + k));
        c.open.push(...P((x0 + x1) / 2, (z0 + z1) / 2), yaw, x1 - x0, z1 - z0, 0, 0, 1, sh[0], sh[1], sh[2]);
      }
    }
    // windows: one per bay on each floor
    if (len >= 2.2) {
      const bay = c.tower ? 2.6 : 3.2;
      const nb = Math.max(1, Math.floor(len / bay)), bw = len / nb;
      for (let f = shopFloor ? 1 : 0; f < floors; f++) {
        const fz = floor0 + (f === 0 ? 0 : gh + (f - 1) * fh), fH = f === 0 ? gh : fh;
        if (fz + fH > top + 0.05) break;
        const ww = c.tower ? bw - 0.5 : Math.min(1.5, bw - 1.1), wh = c.tower ? fH - 1.0 : Math.min(1.45, fH - 1.35);
        if (ww < 0.5 || wh < 0.6) continue;
        const sill = c.tower ? fz + 0.6 : fz + 0.95;
        for (let k = 0; k < nb; k++) {
          const cx = (k + 0.5) * bw;
          const x0 = cx - ww / 2, x1 = cx + ww / 2;
          holes.push([x0, x1, sill, sill + wh]);
          const lit = rand(c.id, i * 131 + f * 17 + k) < 0.42 ? 1 : 0;
          const bars = c.bars && f <= 2 && rand(c.id, i * 7 + f) < 0.85 ? 1 : 0;
          c.open.push(...P(cx, sill + wh / 2), yaw, ww, wh, lit, bars, 0, wall[0], wall[1], wall[2]);
          if (c.ac && !c.tower && f >= 1 && f <= 4 && bw > 2.4 && acCount.n < 700 && rand(c.id, i * 211 + f * 31 + k) < 0.06) {
            acCount.n++;
            const p = P(Math.min(len - 0.3, x1 + 0.45), sill - 0.15);
            c.addProp(rand(c.id, i + f + k) < 0.4 ? 'ac_unit_rusted.glb' : 'ac_unit.glb', p[0], p[1], p[2], Math.atan2(-nz, nx));
          }
        }
      }
    }
    // cut the wall around the holes: horizontal bands between every hole edge
    const ys = new Set<number>([bottom, top]);
    if (band > bottom && band < top) ys.add(band);
    for (const h of holes) { ys.add(Math.max(bottom, Math.min(top, h[2]))); ys.add(Math.max(bottom, Math.min(top, h[3]))); }
    const yl = [...ys].sort((p, q) => p - q);
    for (let j = 0; j < yl.length - 1; j++) {
      const y0 = yl[j], y1 = yl[j + 1];
      if (y1 - y0 < 1e-4) continue;
      const cover = holes.filter((h) => h[2] <= y0 + 1e-4 && h[3] >= y1 - 1e-4).sort((p, q) => p[0] - q[0]);
      let u = 0;
      const tone = y1 <= band + 1e-4 ? plinth : wall;
      const span = (u0: number, u1: number) => {
        if (u1 - u0 < 1e-4) return;
        m.quad(P(u0, y0), P(u1, y0), P(u1, y1), P(u0, y1), tone, [(U + u0) / 3, y0 / 3], [(U + u1) / 3, y0 / 3], [(U + u1) / 3, y1 / 3], [(U + u0) / 3, y1 / 3]);
      };
      for (const h of cover) { span(u, h[0]); u = Math.max(u, h[1]); }
      span(u, len);
    }
    U += len;
  }
}

function flatTop(m: MeshBuilder, rings: V2[][], y: number, tone: RGB, under: boolean) {
  const flat: number[] = [], holes: number[] = [];
  rings.forEach((r, i) => { if (i) holes.push(flat.length / 2); for (const p of r) flat.push(p[0], p[1]); });
  const tri = earcut(flat, holes);
  for (let i = 0; i < tri.length; i += 3) {
    let a: V3 = [flat[tri[i] * 2], y, flat[tri[i] * 2 + 1]], b: V3 = [flat[tri[i + 1] * 2], y, flat[tri[i + 1] * 2 + 1]], c: V3 = [flat[tri[i + 2] * 2], y, flat[tri[i + 2] * 2 + 1]];
    if ((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]) > 0) [b, c] = [c, b];
    m.tri(a, b, c, tone, [a[0], a[2]], [b[0], b[2]], [c[0], c[2]]);
    if (under) m.tri([a[0], y - 0.01, a[2]], [c[0], y - 0.01, c[2]], [b[0], y - 0.01, b[2]], shade(tone, 0.6));
  }
}

/** Pitched roofs: each footprint point rises to its nearest point on a ridge line (gabled,
 * hipped), a single apex (pyramidal) or through shrinking rings (dome). */
function roofFor(m: MeshBuilder, walls: MeshBuilder, r: V2[], obb: ReturnType<typeof orientedBox>, eave: number, rise: number, shape: string, tone: RGB, wallTone: RGB) {
  const ca = Math.cos(obb.ang), sa = Math.sin(obb.ang);
  const cx = obb.cx, cy = obb.cy;
  let ridgeHalf = 0;
  if (shape === 'gabled') ridgeHalf = obb.hl + 0.01;
  else if (shape === 'hipped' || shape === 'half-hipped') ridgeHalf = Math.max(0, obb.hl - obb.hw);
  else if (shape === 'pyramidal') ridgeHalf = 0;
  if (shape === 'dome' || shape === 'onion' || shape === 'round') {
    const c = centroid(r);
    const N = 7;
    let prev = r.map((p): V3 => [p[0], eave, p[1]]);
    for (let k = 1; k <= N; k++) {
      const t = (k / N) * (Math.PI / 2);
      const s = shape === 'onion' ? Math.cos(t) * (1 + 0.35 * Math.sin(t * 2)) : Math.cos(t);
      const ring = r.map((p): V3 => [c[0] + (p[0] - c[0]) * s, eave + rise * Math.sin(t), c[1] + (p[1] - c[1]) * s]);
      for (let i = 0; i < r.length; i++) {
        const j = (i + 1) % r.length;
        roofQuad(m, prev[i], prev[j], ring[j], ring[i], tone);
      }
      prev = ring;
    }
    return;
  }
  if (shape === 'skillion') {
    // one slope rising across the short side
    const v = (p: V2): V3 => {
      const dv = -(p[0] - cx) * sa + (p[1] - cy) * ca;
      return [p[0], eave + rise * (0.5 + dv / (2 * obb.hw)), p[1]];
    };
    const tops = r.map(v);
    for (let i = 0; i < r.length; i++) {
      const j = (i + 1) % r.length;
      roofQuad(walls, [r[i][0], eave, r[i][1]], [r[j][0], eave, r[j][1]], tops[j], tops[i], wallTone, true);
    }
    const flat: number[] = []; for (const p of r) flat.push(p[0], p[1]);
    const tri = earcut(flat);
    for (let i = 0; i < tri.length; i += 3) roofTri(m, tops[tri[i]], tops[tri[i + 1]], tops[tri[i + 2]], tone);
    return;
  }
  const inner = (p: V2): V3 => {
    const du = (p[0] - cx) * ca + (p[1] - cy) * sa;
    const t = Math.max(-ridgeHalf, Math.min(ridgeHalf, du));
    return [cx + t * ca, eave + rise, cy + t * sa];
  };
  for (let i = 0; i < r.length; i++) {
    const j = (i + 1) % r.length;
    const a: V3 = [r[i][0], eave, r[i][1]], b: V3 = [r[j][0], eave, r[j][1]];
    const ia = inner(r[i]), ib = inner(r[j]);
    const vertical = Math.abs(ia[0] - ib[0]) < 1e-6 && Math.abs(ia[2] - ib[2]) < 1e-6 && shape === 'gabled' && isGableEnd(r[i], r[j], obb);
    if (vertical) { roofTri(walls, a, b, ia, wallTone, true); continue; }
    roofQuad(m, a, b, ib, ia, tone);
  }
}
function isGableEnd(a: V2, b: V2, obb: ReturnType<typeof orientedBox>) {
  const ca = Math.cos(obb.ang), sa = Math.sin(obb.ang);
  const ua = (a[0] - obb.cx) * ca + (a[1] - obb.cy) * sa, ub = (b[0] - obb.cx) * ca + (b[1] - obb.cy) * sa;
  return Math.abs(ua - ub) < obb.hw * 0.6 && Math.abs(ua) > obb.hl * 0.8;
}
function roofTri(m: MeshBuilder, a: V3, b: V3, c: V3, tone: RGB, any = false) {
  const ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
  if (!any && ny < 0) [b, c] = [c, b];
  if (any) { m.tri(a, b, c, tone, [a[0] / 3 + a[2] / 3, a[1] / 3], [b[0] / 3 + b[2] / 3, b[1] / 3], [c[0] / 3 + c[2] / 3, c[1] / 3]); return; }
  m.tri(a, b, c, tone, [a[0], a[2] + a[1]], [b[0], b[2] + b[1]], [c[0], c[2] + c[1]]);
}
function roofQuad(m: MeshBuilder, a: V3, b: V3, c: V3, d: V3, tone: RGB, any = false) {
  roofTri(m, a, b, c, tone, any); roofTri(m, a, c, d, tone, any);
}
