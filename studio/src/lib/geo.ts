import type { BBox } from './types';

/** Local metres around an origin: x east, z south (three.js is y up, -z north). */
export class Projection {
  readonly lon0: number;
  readonly lat0: number;
  readonly kx: number;
  readonly ky: number;
  constructor(bbox: BBox) {
    this.lon0 = (bbox[0] + bbox[2]) / 2;
    this.lat0 = (bbox[1] + bbox[3]) / 2;
    const lat = (this.lat0 * Math.PI) / 180;
    this.ky = 111132.92 - 559.82 * Math.cos(2 * lat) + 1.175 * Math.cos(4 * lat);
    this.kx = 111412.84 * Math.cos(lat) - 93.5 * Math.cos(3 * lat);
  }
  x(lon: number) { return (lon - this.lon0) * this.kx; }
  z(lat: number) { return -(lat - this.lat0) * this.ky; }
  lon(x: number) { return this.lon0 + x / this.kx; }
  lat(z: number) { return this.lat0 - z / this.ky; }
}

export function bboxSizeMeters(b: BBox): [number, number] {
  const p = new Projection(b);
  return [(b[2] - b[0]) * p.kx, (b[3] - b[1]) * p.ky];
}

/** A square box of `size` metres around a point. */
export function boxAround(lon: number, lat: number, size: number): BBox {
  const p = new Projection([lon, lat, lon, lat]);
  const dx = size / 2 / p.kx, dy = size / 2 / p.ky;
  return [lon - dx, lat - dy, lon + dx, lat + dy];
}

export function lonToTileX(lon: number, z: number) { return ((lon + 180) / 360) * 2 ** z; }
export function latToTileY(lat: number, z: number) {
  const r = (lat * Math.PI) / 180;
  return ((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * 2 ** z;
}
export function tileXToLon(x: number, z: number) { return (x / 2 ** z) * 360 - 180; }
export function tileYToLat(y: number, z: number) {
  const n = Math.PI - (2 * Math.PI * y) / 2 ** z;
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

export function fmtCoord(lon: number, lat: number) {
  return `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
}

/** Parses "6.4543, 3.3882" (lat, lon) or "3.3882 6.4543" when the order is plain from the values. */
export function parseCoords(text: string): [number, number] | null {
  const m = text.trim().match(/^(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const a = parseFloat(m[1]), b = parseFloat(m[2]);
  if (Math.abs(a) <= 90 && Math.abs(b) <= 180) return [b, a]; // lat, lon as people write it
  if (Math.abs(b) <= 90 && Math.abs(a) <= 180) return [a, b];
  return null;
}

export function slugify(s: string) {
  return s.toLowerCase().normalize('NFKD').replace(/[^\w\s-]/g, '').trim().replace(/[\s_]+/g, '-').slice(0, 48) || 'place';
}
