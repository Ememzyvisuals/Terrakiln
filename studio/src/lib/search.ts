import type { BBox } from './types';

export interface SearchHit {
  name: string;
  detail: string;
  lon: number;
  lat: number;
  bbox?: BBox;
  country?: string;
}

const NOMINATIM = 'https://nominatim.openstreetmap.org';

export async function searchPlaces(q: string, signal?: AbortSignal): Promise<SearchHit[]> {
  const url = `${NOMINATIM}/search?format=jsonv2&addressdetails=1&limit=6&q=${encodeURIComponent(q)}`;
  const res = await fetch(url, { signal, headers: { 'Accept-Language': 'en' } });
  if (!res.ok) throw new Error(`Search failed (${res.status})`);
  const rows = (await res.json()) as any[];
  return rows.map((r) => {
    const parts = String(r.display_name).split(',').map((s: string) => s.trim());
    const bb = r.boundingbox?.map(Number);
    return {
      name: r.name || parts[0],
      detail: parts.slice(1, 4).join(', '),
      lon: Number(r.lon),
      lat: Number(r.lat),
      bbox: bb ? ([bb[2], bb[0], bb[3], bb[1]] as BBox) : undefined,
      country: r.address?.country_code?.toUpperCase(),
    };
  });
}
