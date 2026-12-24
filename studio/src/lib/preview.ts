// A first look in a second or two: the base map's own vector tiles (OpenMapTiles schema, zoom 14,
// served free by OpenFreeMap). Buildings with heights, roads, rail, water and parks; no roof
// shapes or trees. The full OpenStreetMap detail replaces it when it arrives.
import { VectorTile } from '@mapbox/vector-tile';
import Pbf from 'pbf';
import { latToTileY, lonToTileX, tileXToLon, tileYToLat } from './geo';
import type { BBox, Feature, MapData } from './types';

const TILEJSON = 'https://tiles.openfreemap.org/planet';
const Z = 14;
let template: Promise<string> | null = null;

async function tileUrl(signal: AbortSignal) {
  template ??= fetch(TILEJSON, { signal }).then((r) => r.json()).then((j) => j.tiles[0] as string);
  return template;
}

const ROAD: Record<string, string> = {
  motorway: 'motorway', trunk: 'trunk', primary: 'primary', secondary: 'secondary', tertiary: 'tertiary',
  minor: 'residential', service: 'service', track: 'track', path: 'footway',
};

export async function fetchPreview(b: BBox, signal: AbortSignal): Promise<MapData> {
  const url = await tileUrl(signal);
  const x0 = Math.floor(lonToTileX(b[0], Z)), x1 = Math.floor(lonToTileX(b[2], Z));
  const y0 = Math.floor(latToTileY(b[3], Z)), y1 = Math.floor(latToTileY(b[1], Z));
  const jobs: Promise<Feature[]>[] = [];
  for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) jobs.push(oneTile(url, x, y, signal));
  const all = (await Promise.all(jobs)).flat();
  const seen = new Map<string, Feature>();
  const out: Feature[] = [];
  for (const f of all) {
    if (f.kind === 'building' && f.id) {
      const prev = seen.get(f.id);
      if (prev && (prev.rings![0].length >= f.rings![0].length)) continue;
      seen.set(f.id, f);
      continue;
    }
    out.push(f);
  }
  return { features: out.concat([...seen.values()]), source: 'preview' };
}

async function oneTile(tpl: string, x: number, y: number, signal: AbortSignal): Promise<Feature[]> {
  const res = await fetch(tpl.replace('{z}', String(Z)).replace('{x}', String(x)).replace('{y}', String(y)), { signal });
  if (!res.ok) return [];
  const tile = new VectorTile(new Pbf(new Uint8Array(await res.arrayBuffer())));
  const out: Feature[] = [];
  const toLL = (p: { x: number; y: number }, extent: number): [number, number] =>
    [tileXToLon(x + p.x / extent, Z), tileYToLat(y + p.y / extent, Z)];
  const layer = (name: string, fn: (f: any, geom: [number, number][][], props: Record<string, any>) => void) => {
    const l = tile.layers[name];
    if (!l) return;
    for (let i = 0; i < l.length; i++) {
      const f = l.feature(i);
      const geom = f.loadGeometry().map((ring: any[]) => ring.map((p) => toLL(p, l.extent)));
      fn(f, geom, f.properties as Record<string, any>);
    }
  };
  layer('building', (f, g, p) => {
    if (f.type !== 3) return;
    const tags: Record<string, string> = { building: 'yes' };
    if (p.render_height) tags.height = String(p.render_height);
    if (p.render_min_height) tags.min_height = String(p.render_min_height);
    for (const ring of splitPolys(g)) out.push({ id: `b${f.id ?? Math.random()}`, kind: 'building', rings: ring, tags });
  });
  layer('transportation', (f, g, p) => {
    if (f.type !== 2) return;
    const cls = String(p.class);
    const rail = cls === 'rail' || cls === 'transit';
    const tags: Record<string, string> = rail ? { railway: 'rail' } : { highway: ROAD[cls] || 'residential' };
    if (p.brunnel === 'bridge') tags.bridge = 'yes';
    if (p.brunnel === 'tunnel') tags.tunnel = 'yes';
    for (const line of g) out.push({ id: `t${f.id}`, kind: rail ? 'rail' : 'road', line: dropClosing(line), tags });
  });
  layer('water', (f, g) => { if (f.type === 3) for (const r of splitPolys(g)) out.push({ id: `w${f.id}`, kind: 'water', rings: r, tags: { natural: 'water' } }); });
  layer('waterway', (f, g, p) => { if (f.type === 2) for (const l of g) out.push({ id: `ww${f.id}`, kind: 'waterway', line: l, tags: { waterway: String(p.class) } }); });
  const green = (f: any, g: [number, number][][], p: Record<string, any>) => {
    if (f.type !== 3) return;
    const sand = p.class === 'sand' || p.subclass === 'beach';
    for (const r of splitPolys(g)) out.push({ id: `g${f.id}`, kind: sand ? 'sand' : 'green', rings: r, tags: { landuse: String(p.class) } });
  };
  layer('park', green);
  layer('landcover', green);
  return out;
}

function dropClosing(l: [number, number][]) { return l; }

/** Vector tile polygons: an outer ring (clockwise in tile space) followed by its holes. */
function splitPolys(rings: [number, number][][]) {
  const polys: [number, number][][][] = [];
  for (const r of rings) {
    let a = 0;
    for (let i = 0, j = r.length - 1; i < r.length; j = i++) a += (r[j][0] - r[i][0]) * (r[j][1] + r[i][1]);
    const ring = r.slice(0, -1);
    if (a < 0 || !polys.length) polys.push([ring]); else polys[polys.length - 1].push(ring);
  }
  return polys;
}
