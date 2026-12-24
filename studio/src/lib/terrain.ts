// Ground heights from AWS Terrain Tiles (Terrarium PNGs, free and open, Copernicus and SRTM inside).
import { latToTileY, lonToTileX } from './geo';
import type { BBox, Terrain } from './types';

const URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';

export async function fetchTerrain(b: BBox, samples: number, signal: AbortSignal): Promise<Terrain> {
  const z = 14;
  const fx0 = lonToTileX(b[0], z), fx1 = lonToTileX(b[2], z);
  const fy0 = latToTileY(b[3], z), fy1 = latToTileY(b[1], z);
  const tx0 = Math.floor(fx0), tx1 = Math.floor(fx1), ty0 = Math.floor(fy0), ty1 = Math.floor(fy1);
  const w = (tx1 - tx0 + 1) * 256, h = (ty1 - ty0 + 1) * 256;
  const px = new Float32Array(w * h);
  const jobs: Promise<void>[] = [];
  for (let tx = tx0; tx <= tx1; tx++) for (let ty = ty0; ty <= ty1; ty++) {
    jobs.push((async () => {
      const res = await fetch(URL.replace('{z}', String(z)).replace('{x}', String(tx)).replace('{y}', String(ty)), { signal });
      if (!res.ok) return;
      const bmp = await createImageBitmap(await res.blob());
      const c = new OffscreenCanvas(256, 256);
      const g = c.getContext('2d', { willReadFrequently: true })!;
      g.drawImage(bmp, 0, 0);
      const d = g.getImageData(0, 0, 256, 256).data;
      const ox = (tx - tx0) * 256, oy = (ty - ty0) * 256;
      for (let j = 0; j < 256; j++) for (let i = 0; i < 256; i++) {
        const k = (j * 256 + i) * 4;
        px[(oy + j) * w + ox + i] = d[k] * 256 + d[k + 1] + d[k + 2] / 256 - 32768;
      }
    })());
  }
  await Promise.all(jobs);
  const cols = samples, rows = samples;
  const heights = new Float32Array(cols * rows);
  let min = Infinity, max = -Infinity;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const sx = (fx0 + ((fx1 - fx0) * c) / (cols - 1) - tx0) * 256 - 0.5;
    const sy = (fy0 + ((fy1 - fy0) * r) / (rows - 1) - ty0) * 256 - 0.5;
    const v = bilinear(px, w, h, sx, sy);
    heights[r * cols + c] = v; if (v < min) min = v; if (v > max) max = v;
  }
  // The elevation tiles see rooftops and trees too (a surface model). Lift them off: a grey
  // opening (erode then dilate) about the size of a city block takes buildings away, then a
  // soft blur keeps hills and valleys and drops the steps.
  const cell = Math.max(1, metresPerCell(b, cols));
  const g = smooth(open(heights, cols, rows, Math.max(1, Math.round(70 / cell))), cols, rows, Math.max(1, Math.round(30 / cell)));
  min = Infinity; max = -Infinity;
  for (const v of g) { if (v < min) min = v; if (v > max) max = v; }
  return { heights: g, cols, rows, bbox: b, min, max };
}

function metresPerCell(b: BBox, cols: number) {
  const lat = ((b[1] + b[3]) / 2) * Math.PI / 180;
  return ((b[2] - b[0]) * 111320 * Math.cos(lat)) / (cols - 1);
}

function minMax(a: Float32Array, w: number, h: number, r: number, fn: (x: number, y: number) => number, init: number) {
  const tmp = new Float32Array(a.length), out = new Float32Array(a.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = init; for (let k = -r; k <= r; k++) { const xx = Math.min(w - 1, Math.max(0, x + k)); v = fn(v, a[y * w + xx]); }
    tmp[y * w + x] = v;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = init; for (let k = -r; k <= r; k++) { const yy = Math.min(h - 1, Math.max(0, y + k)); v = fn(v, tmp[yy * w + x]); }
    out[y * w + x] = v;
  }
  return out;
}
function open(a: Float32Array, w: number, h: number, r: number) {
  return minMax(minMax(a, w, h, r, Math.min, Infinity), w, h, r, Math.max, -Infinity);
}
function smooth(a: Float32Array, w: number, h: number, sigma: number) {
  const r = Math.ceil(sigma * 2.5), k: number[] = [];
  let sum = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); sum += v; }
  const kk = k.map((v) => v / sum);
  const tmp = new Float32Array(a.length), out = new Float32Array(a.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0; for (let i = -r; i <= r; i++) v += kk[i + r] * a[y * w + Math.min(w - 1, Math.max(0, x + i))];
    tmp[y * w + x] = v;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0; for (let i = -r; i <= r; i++) v += kk[i + r] * tmp[Math.min(h - 1, Math.max(0, y + i)) * w + x];
    out[y * w + x] = v;
  }
  return out;
}

function bilinear(a: Float32Array, w: number, h: number, x: number, y: number) {
  const x0 = Math.max(0, Math.min(w - 1, Math.floor(x))), y0 = Math.max(0, Math.min(h - 1, Math.floor(y)));
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = Math.min(1, Math.max(0, x - x0)), fy = Math.min(1, Math.max(0, y - y0));
  const top = a[y0 * w + x0] * (1 - fx) + a[y0 * w + x1] * fx;
  const bot = a[y1 * w + x0] * (1 - fx) + a[y1 * w + x1] * fx;
  return top * (1 - fy) + bot * fy;
}
