// OpenStreetMap detail through the public Overpass servers: free, no key, shared fair use.
// Tries the servers in turn when one is busy, follows Retry-After, and keeps answers in the
// browser for a week so building the same place again costs nothing.
import type { BBox, Feature, MapData } from './types';

const ENDPOINTS = ['https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter'];
const CACHE = 'terrakiln-overpass-v1';
const TTL = 7 * 24 * 3600 * 1000;
const ATTEMPT_MS = 90_000;

export function overpassQuery(b: BBox) {
  const box = `${b[1]},${b[0]},${b[3]},${b[2]}`;
  return `[out:json][timeout:90][bbox:${box}];
(
  way["building"]; relation["building"]["type"="multipolygon"];
  way["building:part"];
  way["highway"]; way["railway"~"^(rail|light_rail|subway|tram|monorail)$"];
  way["natural"~"^(water|wood|scrub|grassland|beach|sand|wetland)$"]; relation["natural"="water"];
  way["waterway"~"^(river|canal|stream|riverbank)$"];
  way["landuse"~"^(grass|forest|meadow|recreation_ground|village_green|cemetery|farmland|orchard|basin|reservoir)$"];
  way["leisure"~"^(park|garden|pitch|playground|golf_course|stadium|track)$"];
  way["amenity"="parking"]; way["area:highway"]; way["place"="square"];
  node["natural"="tree"];
);
out body geom qt;`;
}

export type Progress = (msg: string) => void;

export async function fetchDetail(b: BBox, signal: AbortSignal, onProgress: Progress): Promise<MapData> {
  const query = overpassQuery(b);
  const cached = await readCache(query);
  if (cached) { onProgress('Loaded from your browser cache'); return parseOverpass(cached); }
  let wait = 4000;
  let lastErr: unknown;
  for (let attempt = 0; attempt < 6; attempt++) {
    const url = ENDPOINTS[attempt % ENDPOINTS.length];
    const host = new URL(url).host;
    onProgress(`Asking OpenStreetMap (${host})`);
    try {
      const res = await fetch(url, {
        method: 'POST', body: new URLSearchParams({ data: query }),
        signal: AbortSignal.any([signal, AbortSignal.timeout(ATTEMPT_MS)]),
      });
      if (res.status === 429 || res.status === 504 || res.status === 503) {
        const ra = Number(res.headers.get('Retry-After'));
        const ms = ra > 0 ? ra * 1000 : wait;
        onProgress(`Server busy, trying again in ${Math.round(ms / 1000)} s`);
        await sleep(ms, signal); wait = Math.min(wait * 2, 40000); continue;
      }
      if (!res.ok) throw new Error(`OpenStreetMap answered ${res.status}`);
      const text = await res.text();
      if (text.includes('runtime error')) throw new Error('This area has too much data. Try a smaller box.');
      const json = JSON.parse(text);
      writeCache(query, json);
      return parseOverpass(json);
    } catch (e) {
      if (signal.aborted) throw e;
      lastErr = e;
      if ((e as Error).message?.includes('too much data')) throw e;
      await sleep(1500, signal);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('OpenStreetMap could not be reached');
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((res, rej) => {
    const t = setTimeout(res, ms);
    signal.addEventListener('abort', () => { clearTimeout(t); rej(new DOMException('Aborted', 'AbortError')); }, { once: true });
  });
}

async function readCache(q: string): Promise<any | null> {
  try {
    const c = await caches.open(CACHE);
    const r = await c.match(cacheKey(q));
    if (!r) return null;
    if (Date.now() - Number(r.headers.get('x-saved') || 0) > TTL) return null;
    return await r.json();
  } catch { return null; }
}
function writeCache(q: string, json: unknown) {
  caches.open(CACHE).then((c) => c.put(cacheKey(q), new Response(JSON.stringify(json), { headers: { 'x-saved': String(Date.now()) } }))).catch(() => {});
}
function cacheKey(q: string) {
  let h = 0; for (let i = 0; i < q.length; i++) h = (h * 31 + q.charCodeAt(i)) | 0;
  return `https://cache.terrakiln/overpass/${h >>> 0}`;
}

type LL = [number, number];
const ll = (g: { lat: number; lon: number }[] | undefined): LL[] => (g || []).filter(Boolean).map((p) => [p.lon, p.lat]);

function classify(t: Record<string, string>, closed: boolean): Feature['kind'] | null {
  if (t.building || t['building:part']) return closed ? 'building' : null;
  if (t.highway) {
    if (t['area:highway'] || (t.area === 'yes' && closed)) return 'paved';
    return 'road';
  }
  if (t['area:highway'] || t.amenity === 'parking' || t.place === 'square') return closed ? 'paved' : null;
  if (t.railway) return 'rail';
  if (t.waterway === 'riverbank') return closed ? 'water' : null;
  if (t.waterway) return 'waterway';
  if (t.natural === 'water' || t.landuse === 'basin' || t.landuse === 'reservoir') return closed ? 'water' : null;
  if (t.natural === 'beach' || t.natural === 'sand') return closed ? 'sand' : null;
  if (t.natural || t.landuse || t.leisure) return closed ? 'green' : null;
  return null;
}

export function parseOverpass(json: any): MapData {
  const out: Feature[] = [];
  for (const el of json.elements as any[]) {
    const t = el.tags || {};
    if (el.type === 'node') {
      if (t.natural === 'tree') out.push({ id: `n${el.id}`, kind: 'tree', point: [el.lon, el.lat], tags: t });
      continue;
    }
    if (el.type === 'way') {
      const g = ll(el.geometry);
      if (g.length < 2) continue;
      const closed = g.length > 3 && g[0][0] === g[g.length - 1][0] && g[0][1] === g[g.length - 1][1];
      const kind = classify(t, closed);
      if (!kind) continue;
      if (['road', 'rail', 'waterway'].includes(kind)) out.push({ id: `w${el.id}`, kind, line: g, tags: t });
      else out.push({ id: `w${el.id}`, kind, rings: [g.slice(0, -1)], tags: t });
      continue;
    }
    if (el.type === 'relation') {
      const kind = classify(t, true);
      if (!kind) continue;
      const outers = joinRings((el.members || []).filter((m: any) => m.role !== 'inner').map((m: any) => ll(m.geometry)));
      const inners = joinRings((el.members || []).filter((m: any) => m.role === 'inner').map((m: any) => ll(m.geometry)));
      outers.forEach((o, i) => out.push({ id: `r${el.id}_${i}`, kind, rings: [o, ...inners.filter((h) => inside(h[0], o))], tags: t }));
    }
  }
  return { features: out, source: 'detail' };
}

/** Joins way pieces of a multipolygon into closed rings (end points match). */
function joinRings(parts: LL[][]): LL[][] {
  const rings: LL[][] = [];
  const left = parts.filter((p) => p.length > 1).map((p) => p.slice());
  const same = (a: LL, b: LL) => Math.abs(a[0] - b[0]) < 1e-9 && Math.abs(a[1] - b[1]) < 1e-9;
  while (left.length) {
    let ring = left.shift()!;
    let grew = true;
    while (!same(ring[0], ring[ring.length - 1]) && grew) {
      grew = false;
      for (let i = 0; i < left.length; i++) {
        const p = left[i];
        const end = ring[ring.length - 1];
        if (same(end, p[0])) ring = ring.concat(p.slice(1));
        else if (same(end, p[p.length - 1])) ring = ring.concat(p.slice(0, -1).reverse());
        else continue;
        left.splice(i, 1); grew = true; break;
      }
    }
    if (ring.length > 3) rings.push(ring.slice(0, -1));
  }
  return rings;
}

export function inside(p: LL, ring: LL[]) {
  let c = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) c = !c;
  }
  return c;
}
