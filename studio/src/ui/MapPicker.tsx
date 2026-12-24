import { useEffect, useRef } from 'react';
import maplibregl from 'maplibre-gl';
import type { BBox } from '../lib/types';
import { boxAround } from '../lib/geo';

const STYLE = 'https://tiles.openfreemap.org/styles/dark';

export interface MapPickerApi { flyTo: (lon: number, lat: number, zoom?: number) => void }

export default function MapPicker({ bbox, onBox, size, drawing, onDrawn, apiRef }: {
  bbox: BBox; onBox: (b: BBox) => void; size: number; drawing: boolean; onDrawn: () => void;
  apiRef: React.MutableRefObject<MapPickerApi | null>;
}) {
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const state = useRef({ size, drawing, onBox, onDrawn });
  state.current = { size, drawing, onBox, onDrawn };

  useEffect(() => {
    const m = new maplibregl.Map({
      container: host.current!, style: STYLE, center: [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], zoom: 14.2,
      attributionControl: { compact: true }, pitch: 0, maxPitch: 60,
    });
    map.current = m;
    m.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'bottom-right');
    apiRef.current = { flyTo: (lon, lat, zoom = 14.5) => m.flyTo({ center: [lon, lat], zoom, duration: 1600, essential: true }) };
    m.on('load', () => {
      m.addSource('box', { type: 'geojson', data: boxGeo(bbox) });
      m.addLayer({ id: 'box-shade', type: 'fill', source: 'box', filter: ['==', 'role', 'mask'], paint: { 'fill-color': '#05060a', 'fill-opacity': 0.55 } });
      m.addLayer({ id: 'box-fill', type: 'fill', source: 'box', filter: ['==', 'role', 'box'], paint: { 'fill-color': '#e8742c', 'fill-opacity': 0.08 } });
      m.addLayer({ id: 'box-line', type: 'line', source: 'box', filter: ['==', 'role', 'box'], paint: { 'line-color': '#f08d48', 'line-width': 2 } });
      m.addLayer({ id: 'box-corner', type: 'circle', source: 'box', filter: ['==', 'role', 'corner'], paint: { 'circle-radius': 4, 'circle-color': '#ffffff', 'circle-stroke-color': '#e8742c', 'circle-stroke-width': 2 } });
      // 3D buildings for a sense of the place
      const style = m.getStyle();
      const src = Object.keys(style.sources).find((k) => (style.sources[k] as any).type === 'vector');
      if (src && !m.getLayer('tk-3d')) {
        m.addLayer({
          id: 'tk-3d', type: 'fill-extrusion', source: src, 'source-layer': 'building', minzoom: 14,
          paint: { 'fill-extrusion-color': '#2a2d35', 'fill-extrusion-height': ['coalesce', ['get', 'render_height'], 6], 'fill-extrusion-opacity': 0.7 },
        }, 'box-shade');
      }
    });
    let start: maplibregl.LngLat | null = null;
    m.on('mousedown', (e) => {
      if (!state.current.drawing) return;
      e.preventDefault(); m.dragPan.disable(); start = e.lngLat;
    });
    m.on('mousemove', (e) => {
      if (!start) return;
      const b: BBox = [Math.min(start.lng, e.lngLat.lng), Math.min(start.lat, e.lngLat.lat), Math.max(start.lng, e.lngLat.lng), Math.max(start.lat, e.lngLat.lat)];
      (m.getSource('box') as maplibregl.GeoJSONSource)?.setData(boxGeo(b));
    });
    m.on('mouseup', (e) => {
      if (!start) return;
      const b: BBox = [Math.min(start.lng, e.lngLat.lng), Math.min(start.lat, e.lngLat.lat), Math.max(start.lng, e.lngLat.lng), Math.max(start.lat, e.lngLat.lat)];
      start = null; m.dragPan.enable();
      if (b[2] - b[0] > 1e-4 && b[3] - b[1] > 1e-4) state.current.onBox(b);
      state.current.onDrawn();
    });
    m.on('click', (e) => {
      if (state.current.drawing) return;
      state.current.onBox(boxAround(e.lngLat.lng, e.lngLat.lat, state.current.size));
    });
    return () => m.remove();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const s = map.current?.getSource('box') as maplibregl.GeoJSONSource | undefined;
    s?.setData(boxGeo(bbox));
  }, [bbox]);

  useEffect(() => { if (map.current) map.current.getCanvas().style.cursor = drawing ? 'crosshair' : ''; }, [drawing]);

  return <div ref={host} className="absolute inset-0" />;
}

function boxGeo(b: BBox): GeoJSON.FeatureCollection {
  const ring = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]];
  const world = [[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]];
  return {
    type: 'FeatureCollection',
    features: [
      { type: 'Feature', properties: { role: 'mask' }, geometry: { type: 'Polygon', coordinates: [world, ring.slice().reverse()] } },
      { type: 'Feature', properties: { role: 'box' }, geometry: { type: 'Polygon', coordinates: [ring] } },
      ...ring.slice(0, 4).map((p) => ({ type: 'Feature' as const, properties: { role: 'corner' }, geometry: { type: 'Point' as const, coordinates: p } })),
    ],
  };
}
