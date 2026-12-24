import type { Pack } from '../worker/build';
import { pointInRing } from '../worker/poly';

export interface PackInfo { name: string; title: string; swatch: string[] }

let regions: any = null;
let countries: any[] | null = null;
const cache = new Map<string, Pack>();

export async function listPacks(): Promise<PackInfo[]> {
  return (await fetch('/stylepacks/index.json')).json();
}

export async function loadPack(name: string): Promise<Pack> {
  if (!cache.has(name)) cache.set(name, await (await fetch(`/stylepacks/${name}.json`)).json());
  return cache.get(name)!;
}

/** The pack for a place: a city box first, then its country, its part of the world, the fallback. */
export async function packFor(lon: number, lat: number): Promise<{ pack: string; country?: string; countryName?: string }> {
  regions ??= await (await fetch('/stylepacks/regions.json')).json();
  for (const c of regions.cities) {
    const [w, s, e, n] = c.bbox;
    if (lon >= w && lon <= e && lat >= s && lat <= n) return { pack: c.pack, ...(await country(lon, lat)) };
  }
  const ct = await country(lon, lat);
  if (ct.country && regions.countries[ct.country]) return { pack: regions.countries[ct.country], ...ct };
  if (ct.region && regions.subregions[ct.region]) return { pack: regions.subregions[ct.region], ...ct };
  return { pack: regions.fallback || 'global', ...ct };
}

async function country(lon: number, lat: number): Promise<{ country?: string; countryName?: string; region?: string }> {
  countries ??= await (await fetch('/stylepacks/countries.json')).json();
  for (const c of countries!) {
    const polys = c.type === 'Polygon' ? [c.coordinates] : c.coordinates;
    for (const poly of polys) {
      if (pointInRing([lon, lat], poly[0])) return { country: c.iso, countryName: c.name, region: c.region };
    }
  }
  return {};
}
