export type BBox = [number, number, number, number]; // west, south, east, north

export interface Place {
  name: string;
  bbox: BBox;
  center: [number, number]; // lon, lat
  country?: string; // ISO 3166-1 alpha-2
}

/** Map features in one plain shape, whatever source they came from. Rings are [lon, lat]. */
export interface Feature {
  id: string;
  kind: 'building' | 'road' | 'rail' | 'water' | 'waterway' | 'green' | 'sand' | 'paved' | 'tree';
  rings?: [number, number][][]; // polygons: outer then holes
  line?: [number, number][]; // lines
  point?: [number, number];
  tags: Record<string, string>;
}

export interface MapData {
  features: Feature[];
  source: 'preview' | 'detail';
}

export interface Terrain {
  /** Heights in metres, row major, north to south. */
  heights: Float32Array;
  cols: number;
  rows: number;
  bbox: BBox;
  min: number;
  max: number;
}
