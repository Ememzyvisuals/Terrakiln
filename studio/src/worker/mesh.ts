// Plain triangle soup with flat normals, vertex colours and UVs in metres.
export class MeshBuilder {
  pos: number[] = [];
  nor: number[] = [];
  col: number[] = [];
  uv: number[] = [];

  tri(a: V3, b: V3, c: V3, color: RGB, ua: V2 = [0, 0], ub: V2 = [0, 0], uc: V2 = [0, 0]) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz);
    if (l < 1e-9) return;
    nx /= l; ny /= l; nz /= l;
    this.pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    for (let i = 0; i < 3; i++) { this.nor.push(nx, ny, nz); this.col.push(color[0], color[1], color[2]); }
    this.uv.push(ua[0], ua[1], ub[0], ub[1], uc[0], uc[1]);
  }

  quad(a: V3, b: V3, c: V3, d: V3, color: RGB, ua?: V2, ub?: V2, uc?: V2, ud?: V2) {
    this.tri(a, b, c, color, ua, ub, uc);
    this.tri(a, c, d, color, ua, uc, ud);
  }

  get triangles() { return this.pos.length / 9; }

  out(): MeshOut {
    return {
      positions: new Float32Array(this.pos), normals: new Float32Array(this.nor),
      colors: new Float32Array(this.col), uvs: new Float32Array(this.uv),
    };
  }
}

export type V2 = [number, number];
export type V3 = [number, number, number];
export type RGB = [number, number, number];

export interface MeshOut {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  uvs: Float32Array;
}

export function hex(h: string): RGB {
  const s = h.replace('#', '');
  const n = parseInt(s.length === 3 ? s.split('').map((c) => c + c).join('') : s, 16);
  // sRGB to linear so colours match the hex in a linear workflow
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.pow(v / 255, 2.2)) as RGB;
}

export function shade(c: RGB, k: number): RGB { return [c[0] * k, c[1] * k, c[2] * k]; }

/** Deterministic 0..1 from a string id and a salt. */
export function rand(id: string, salt = 0) {
  let h = 2166136261 ^ salt;
  for (let i = 0; i < id.length; i++) { h ^= id.charCodeAt(i); h = Math.imul(h, 16777619); }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}
export function pick<T>(arr: T[], id: string, salt = 0): T { return arr[Math.floor(rand(id, salt) * arr.length) % arr.length]; }
