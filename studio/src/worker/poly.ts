import type { V2 } from './mesh';

export function area(r: V2[]) {
  let a = 0;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) a += r[j][0] * r[i][1] - r[i][0] * r[j][1];
  return a / 2;
}
export function centroid(r: V2[]): V2 {
  let x = 0, y = 0;
  for (const p of r) { x += p[0]; y += p[1]; }
  return [x / r.length, y / r.length];
}

/** Clips a polygon ring to an axis-aligned box (Sutherland-Hodgman). */
export function clipRing(r: V2[], x0: number, y0: number, x1: number, y1: number): V2[] {
  let out = r;
  const edges: [(p: V2) => boolean, (a: V2, b: V2) => V2][] = [
    [(p) => p[0] >= x0, (a, b) => lerpX(a, b, x0)],
    [(p) => p[0] <= x1, (a, b) => lerpX(a, b, x1)],
    [(p) => p[1] >= y0, (a, b) => lerpY(a, b, y0)],
    [(p) => p[1] <= y1, (a, b) => lerpY(a, b, y1)],
  ];
  for (const [ins, cut] of edges) {
    const src = out; out = [];
    if (!src.length) break;
    for (let i = 0; i < src.length; i++) {
      const a = src[(i + src.length - 1) % src.length], b = src[i];
      if (ins(b)) { if (!ins(a)) out.push(cut(a, b)); out.push(b); }
      else if (ins(a)) out.push(cut(a, b));
    }
  }
  return out;
}
const lerpX = (a: V2, b: V2, x: number): V2 => [x, a[1] + ((b[1] - a[1]) * (x - a[0])) / (b[0] - a[0])];
const lerpY = (a: V2, b: V2, y: number): V2 => [a[0] + ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]), y];

/** Clips a polyline to a box, returning the pieces inside. */
export function clipLine(l: V2[], x0: number, y0: number, x1: number, y1: number): V2[][] {
  const pieces: V2[][] = [];
  let cur: V2[] = [];
  for (let i = 0; i < l.length - 1; i++) {
    const seg = clipSeg(l[i], l[i + 1], x0, y0, x1, y1);
    if (!seg) { if (cur.length > 1) pieces.push(cur); cur = []; continue; }
    const [a, b] = seg;
    if (!cur.length || cur[cur.length - 1][0] !== a[0] || cur[cur.length - 1][1] !== a[1]) {
      if (cur.length > 1) pieces.push(cur);
      cur = [a];
    }
    cur.push(b);
  }
  if (cur.length > 1) pieces.push(cur);
  return pieces;
}
function clipSeg(a: V2, b: V2, x0: number, y0: number, x1: number, y1: number): [V2, V2] | null {
  let t0 = 0, t1 = 1;
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const p = [-dx, dx, -dy, dy], q = [a[0] - x0, x1 - a[0], a[1] - y0, y1 - a[1]];
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) { if (q[i] < 0) return null; continue; }
    const t = q[i] / p[i];
    if (p[i] < 0) { if (t > t1) return null; if (t > t0) t0 = t; }
    else { if (t < t0) return null; if (t < t1) t1 = t; }
  }
  return [[a[0] + t0 * dx, a[1] + t0 * dy], [a[0] + t1 * dx, a[1] + t1 * dy]];
}

/** Minimum-area oriented box: angle of the long side, half sizes, centre (in that frame). */
export function orientedBox(r: V2[]) {
  let best = { area: Infinity, ang: 0, hl: 0, hw: 0, cx: 0, cy: 0 };
  for (let i = 0; i < r.length; i++) {
    const a = r[i], b = r[(i + 1) % r.length];
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const c = Math.cos(ang), s = Math.sin(ang);
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const p of r) {
      const u = p[0] * c + p[1] * s, v = -p[0] * s + p[1] * c;
      if (u < minU) minU = u; if (u > maxU) maxU = u; if (v < minV) minV = v; if (v > maxV) maxV = v;
    }
    const ar = (maxU - minU) * (maxV - minV);
    if (ar < best.area) {
      const long = maxU - minU >= maxV - minV;
      best = {
        area: ar,
        ang: long ? ang : ang + Math.PI / 2,
        hl: (long ? maxU - minU : maxV - minV) / 2,
        hw: (long ? maxV - minV : maxU - minU) / 2,
        cx: 0, cy: 0,
      };
      const cu = (minU + maxU) / 2, cv = (minV + maxV) / 2;
      best.cx = cu * c - cv * s; best.cy = cu * s + cv * c;
    }
  }
  return best;
}

export function pointInRing(p: V2, ring: V2[]) {
  let c = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) c = !c;
  }
  return c;
}
