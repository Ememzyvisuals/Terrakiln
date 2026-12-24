import { useEffect, useRef } from 'react';
import { Projection, bboxSizeMeters } from '../lib/geo';
import type { BBox, MapData } from '../lib/types';
import type { Viewer } from '../three/viewer';

const FILL: Record<string, string> = { water: '#2a5f7a', green: '#2f4a2c', sand: '#5a4e38', paved: '#34343a' };

/** A small top-down plan of the built place, with the camera and where it looks. */
export default function Minimap({ map, bbox, viewer, version }: { map: MapData | null; bbox: BBox; viewer: React.MutableRefObject<Viewer | null>; version: number }) {
  const base = useRef<HTMLCanvasElement>(null);
  const top = useRef<HTMLCanvasElement>(null);
  const W = 208, H = 148, dpr = Math.min(2, window.devicePixelRatio || 1);
  const [w, h] = bboxSizeMeters(bbox);
  const k = Math.min((W - 16) / w, (H - 16) / h);
  const ox = W / 2, oy = H / 2;

  useEffect(() => {
    const c = base.current; if (!c) return;
    const g = c.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    g.fillStyle = '#141418'; g.fillRect(ox - (w * k) / 2, oy - (h * k) / 2, w * k, h * k);
    if (!map) return;
    const pr = new Projection(bbox);
    const P = (p: [number, number]) => [ox + pr.x(p[0]) * k, oy + pr.z(p[1]) * k] as const;
    const ring = (r: [number, number][]) => { r.forEach((p, i) => { const [x, y] = P(p); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); };
    for (const kind of ['green', 'sand', 'paved', 'water']) {
      g.fillStyle = FILL[kind];
      for (const f of map.features) if (f.kind === kind && f.rings) { g.beginPath(); f.rings.forEach(ring); g.fill('evenodd'); }
    }
    g.strokeStyle = '#4a4a52'; g.lineCap = 'round';
    for (const f of map.features) if (f.kind === 'road' && f.line) {
      g.lineWidth = /primary|secondary|trunk|motorway/.test(f.tags.highway || '') ? 1.6 : 0.8;
      g.beginPath(); f.line.forEach((p, i) => { const [x, y] = P(p); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
    }
    g.fillStyle = '#c9b89a';
    for (const f of map.features) if (f.kind === 'building' && f.rings) { g.beginPath(); ring(f.rings[0]); g.fill(); }
  }, [map, bbox, version]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const v = viewer.current, c = top.current; if (!v || !c) return;
      const g = c.getContext('2d')!;
      g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      const cp = v.camera.position, t = v.controls.target;
      const cx = Math.max(6, Math.min(W - 6, ox + cp.x * k)), cy = Math.max(6, Math.min(H - 6, oy + cp.z * k));
      const a = Math.atan2(t.z - cp.z, t.x - cp.x);
      g.fillStyle = 'rgba(242,116,42,.22)';
      g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, 46, a - 0.42, a + 0.42); g.closePath(); g.fill();
      g.fillStyle = '#fff'; g.strokeStyle = '#f2742a'; g.lineWidth = 2.5;
      g.beginPath(); g.arc(cx, cy, 4.5, 0, Math.PI * 2); g.fill(); g.stroke();
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [viewer, k]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="relative" style={{ width: W, height: H }}>
      <canvas ref={base} width={W * dpr} height={H * dpr} style={{ width: W, height: H }} className="absolute inset-0" />
      <canvas ref={top} width={W * dpr} height={H * dpr} style={{ width: W, height: H }} className="absolute inset-0" />
      <span className="absolute top-1.5 left-2 num text-[10px] font-semibold text-ink-300">N</span>
    </div>
  );
}
