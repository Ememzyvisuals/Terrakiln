import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  Buildings, Bus, Car, Cube, Cylinder, Crosshair, Fan, Lamp, Moped, Cursor, Drone, Drop, Eye, EyeSlash, FilePlus, FilmSlate, Fire, GithubLogo, Grains, House,
  MagnifyingGlass, MapPinArea, MapTrifold, MaskHappy, MoonStars, Mountains, Package, Path, PersonSimpleWalk, Planet, Plant, Plus,
  Question, RoadHorizon, SelectionPlus, Sliders, Sparkle, SquaresFour, Storefront, Sun, SunHorizon, Train, Trash, Tree, Waves, X, CircleNotch, Lightning,
} from '@phosphor-icons/react';
import MapPicker, { type MapPickerApi } from './MapPicker';
import BuildOverlay, { type Step, type StepState } from './BuildOverlay';
import Minimap from './Minimap';
import { Art, Button, Field, Kbd, Row, Section, Segmented, Slider, Toggle, cx } from './parts';
import { Viewer, type CameraView, type Light, type ViewerStats } from '../three/viewer';
import { download, exportPlace } from '../three/export';
import { bboxSizeMeters, boxAround, fmtCoord, parseCoords, slugify } from '../lib/geo';
import { searchPlaces, type SearchHit } from '../lib/search';
import { fetchPreview } from '../lib/preview';
import { fetchDetail } from '../lib/overpass';
import { fetchTerrain } from '../lib/terrain';
import { listPacks, loadPack, packFor, type PackInfo } from '../lib/packs';
import type { BBox, MapData, Terrain } from '../lib/types';
import type { BuildOutput } from '../worker/build';
import FilmPanel from './FilmPanel';

type Tab = 'design' | 'film' | 'export';
const I = { size: 16, weight: 'fill' as const };

const PRESETS: { name: string; detail: string; lon: number; lat: number; size: number; icon: JSX.Element }[] = [
  { name: 'Balogun Market', detail: 'Lagos', lon: 3.3882, lat: 6.4543, size: 700, icon: <Storefront {...I} /> },
  { name: 'National Theatre', detail: 'Lagos', lon: 3.3768, lat: 6.4747, size: 800, icon: <MaskHappy {...I} /> },
  { name: 'Lujiazui', detail: 'Shanghai', lon: 121.5025, lat: 31.2380, size: 1200, icon: <Buildings {...I} /> },
  { name: 'Times Square', detail: 'New York', lon: -73.9855, lat: 40.7580, size: 700, icon: <Sparkle {...I} /> },
  { name: 'Alfama', detail: 'Lisbon', lon: -9.1300, lat: 38.7115, size: 600, icon: <Waves {...I} /> },
  { name: 'Shibuya Crossing', detail: 'Tokyo', lon: 139.7005, lat: 35.6595, size: 600, icon: <Path {...I} /> },
];

const MAX_SIDE = 2500;
const LAYER_ICON: Record<string, JSX.Element> = {
  Ground: <Mountains {...I} />, Water: <Drop {...I} />, Green: <Plant {...I} />, Sand: <Grains {...I} />, Paved: <SquaresFour {...I} />,
  Roads: <RoadHorizon {...I} />, Rail: <Train {...I} />, Walls: <Buildings {...I} />, Roofs: <House {...I} />, Base: <Cube {...I} />, Trees: <Tree {...I} />,
  Windows: <SquaresFour {...I} />, Cars: <Car {...I} />, Buses: <Bus {...I} />, 'Keke and okada': <Moped {...I} />, 'Poles and lights': <Lamp {...I} />,
  'Water tanks': <Cylinder {...I} />, 'AC units': <Fan {...I} />, Stalls: <Storefront {...I} />,
};
const LIGHTS: [Light, string, JSX.Element][] = [['day', 'Day', <Sun {...I} key="d" />], ['sunset', 'Sunset', <SunHorizon {...I} key="s" />], ['night', 'Night', <MoonStars {...I} key="n" />]];

export default function App() {
  const [bbox, setBbox] = useState<BBox>(() => boxAround(3.3882, 6.4543, 700));
  const [placeName, setPlaceName] = useState('Balogun Market, Lagos');
  const [size, setSize] = useState(700);
  const [drawing, setDrawing] = useState(false);
  const [mode, setMode] = useState<'map' | '3d'>('map');
  const [left, setLeft] = useState<'scene' | 'places'>('places');
  const [tab, setTab] = useState<Tab>('design');
  const [welcome, setWelcome] = useState(() => !localStorage.getItem('tk.welcome'));
  const [packs, setPacks] = useState<PackInfo[]>([]);
  const [packChoice, setPackChoice] = useState('auto');
  const [autoPack, setAutoPack] = useState<{ pack: string; countryName?: string } | null>(null);
  const [light, setLight] = useState<Light>('day');
  const [opts, setOpts] = useState({ trees: true, base: true, heightScale: 1 });
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const [started, setStarted] = useState(0);
  const [hasMesh, setHasMesh] = useState(false);
  const [built, setBuilt] = useState<BuildOutput | null>(null);
  const [vstats, setVstats] = useState<ViewerStats>({ triangles: 0, calls: 0, fps: 0 });
  const [status, setStatus] = useState('Ready');
  const [orbit, setOrbit] = useState(false);
  const [format, setFormat] = useState<'glb' | 'gltf'>('glb');
  const [models, setModels] = useState<{ name: string; obj: THREE.Object3D; scale: number; rot: number }[]>([]);
  const [layerVis, setLayerVis] = useState<Record<string, boolean>>({});
  const [toast, setToast] = useState<string | null>(null);
  const [sceneNames, setSceneNames] = useState<string[]>([]);
  const mapApi = useRef<MapPickerApi | null>(null);
  const viewHost = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const abort = useRef<AbortController | null>(null);
  const data = useRef<{ terrain: Terrain | null; map: MapData | null }>({ terrain: null, map: null });
  const worker = useRef<Worker | null>(null);

  const [w, h] = bboxSizeMeters(bbox);
  const tooBig = Math.max(w, h) > MAX_SIDE;

  useEffect(() => { listPacks().then(setPacks).catch(() => {}); }, []);
  useEffect(() => {
    const c = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2];
    packFor(c[0], c[1]).then(setAutoPack).catch(() => setAutoPack(null));
  }, [bbox]);
  useEffect(() => {
    if (!viewHost.current || viewer.current) return;
    const v = new Viewer(viewHost.current);
    v.onStats = setVstats;
    v.onLayers = (n) => setSceneNames([...new Set(n)]);
    viewer.current = v;
    if (location.search.includes('debug')) (window as any).__tk = { viewer: v, data };
  }, []);
  useEffect(() => { viewer.current?.setLight(light); }, [light]);
  useEffect(() => { if (viewer.current) viewer.current.autoRotate = orbit; }, [orbit]);
  useEffect(() => { viewer.current?.place.children.forEach((c) => { c.visible = layerVis[c.name] !== false; }); }, [layerVis, built]);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 5000); return () => clearTimeout(t); }, [toast]);

  const packName = packChoice === 'auto' ? autoPack?.pack || 'global' : packChoice;
  const packTitle = packs.find((p) => p.name === packName)?.title || packName;

  const setStep = (id: string, state: StepState, note?: string) =>
    setSteps((s) => s.map((x) => (x.id === id ? { ...x, state, note: note ?? x.note } : x)));

  const resolvePack = useCallback(async () => {
    if (packChoice !== 'auto') return packChoice;
    const c = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2];
    const r = await packFor(c[0], c[1]).catch(() => null);
    if (r) setAutoPack(r);
    return r?.pack || 'global';
  }, [packChoice, bbox]);

  const runBuild = useCallback(async (input: { map: MapData | null; terrain: Terrain | null }, rise: boolean, resetView: boolean) => {
    const pack = await loadPack(await resolvePack());
    worker.current ??= new Worker(new URL('../worker/build.worker.ts', import.meta.url), { type: 'module' });
    const wk = worker.current;
    const out = await new Promise<BuildOutput>((resolve, reject) => {
      wk.onmessage = (e) => (e.data.ok ? resolve(e.data.out) : reject(new Error(e.data.message)));
      wk.postMessage({ bbox, features: input.map?.features || [], terrain: input.terrain, pack, options: opts });
    });
    viewer.current!.setPlace(out, rise, resetView, pack as never);
    setBuilt(out); setHasMesh(true);
    return out;
  }, [bbox, resolvePack, opts]);

  const start = useCallback(async () => {
    if (busy || tooBig) return;
    abort.current?.abort();
    const ac = new AbortController(); abort.current = ac;
    setBusy(true); setMode('3d'); setHasMesh(false); setStarted(performance.now());
    viewer.current?.showScan([w, h]);
    setSteps([
      { id: 'style', label: 'Choosing the look', state: 'run', weight: 0.04 },
      { id: 'ground', label: 'Reading the ground', state: 'wait', weight: 0.14 },
      { id: 'preview', label: 'Quick first look', state: 'wait', weight: 0.2 },
      { id: 'detail', label: 'Fetching every street and building', state: 'wait', weight: 0.47 },
      { id: 'mesh', label: 'Shaping the 3D place', state: 'wait', weight: 0.15 },
    ]);
    setStatus('Building in your browser');
    try {
      const chosen = await resolvePack();
      setStep('style', 'done', packs.find((p) => p.name === chosen)?.title || chosen);
      setStep('ground', 'run'); setStep('preview', 'run');
      const n = Math.max(65, Math.min(257, Math.round(Math.max(w, h) / 8)));
      const [tr, pr] = await Promise.allSettled([fetchTerrain(bbox, n, ac.signal), fetchPreview(bbox, ac.signal)]);
      const terrain = tr.status === 'fulfilled' ? tr.value : null;
      setStep('ground', terrain ? 'done' : 'fail', terrain ? `${Math.round(terrain.max - terrain.min)} m from lowest to highest` : 'Flat ground used');
      const preview = pr.status === 'fulfilled' ? pr.value : null;
      data.current = { terrain, map: preview };
      if (preview) {
        await runBuild({ map: preview, terrain }, true, true);
        setStep('preview', 'done', `${preview.features.filter((f) => f.kind === 'building').length.toLocaleString()} buildings so far`);
      } else setStep('preview', 'skip', 'Skipped, going straight to full detail');
      setStep('detail', 'run');
      try {
        const detail = await fetchDetail(bbox, ac.signal, (m) => setStep('detail', 'run', m));
        data.current.map = detail;
        setStep('detail', 'done', `${detail.features.length.toLocaleString()} map features`);
      } catch (e) {
        if (ac.signal.aborted) throw e;
        setStep('detail', 'fail', (e as Error).message);
        if (!preview) throw e;
      }
      setStep('mesh', 'run');
      const out = await runBuild(data.current, true, !preview);
      setStep('mesh', 'done', `${out.stats.buildings.toLocaleString()} buildings`);
      setStatus(`${out.stats.buildings.toLocaleString()} buildings, ${out.stats.roads.toLocaleString()} roads, ${out.stats.trees.toLocaleString()} trees`);
      setToast(`${placeName} is ready. Fly around, film it or export it.`);
    } catch (e) {
      viewer.current?.hideScan();
      if (!ac.signal.aborted) { setStatus(`Could not build this place: ${(e as Error).message}`); setToast(`Could not build this place. ${(e as Error).message}`); }
    } finally {
      setBusy(false);
    }
  }, [busy, tooBig, bbox, w, h, runBuild, resolvePack, packs, placeName]);

  const rebuild = useCallback(async () => {
    if (!data.current.map && !data.current.terrain) return;
    setBusy(true);
    try { await runBuild(data.current, false, false); } finally { setBusy(false); }
  }, [runBuild]);

  useEffect(() => { if (built && !busy) rebuild(); // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [packName, opts]);

  const choose = (lon: number, lat: number, name: string, s = size, hit?: SearchHit) => {
    let b = boxAround(lon, lat, s);
    if (hit?.bbox) {
      const [hw, hh] = bboxSizeMeters(hit.bbox);
      if (Math.max(hw, hh) >= 250 && Math.max(hw, hh) <= MAX_SIDE) b = hit.bbox;
    }
    setBbox(b); setPlaceName(name); setMode('map'); setLeft('places');
    mapApi.current?.flyTo(lon, lat, 15);
  };

  const doExport = async () => {
    if (!viewer.current || !built) return;
    const name = `terrakiln-${slugify(placeName)}`;
    const blob = await exportPlace(viewer.current.place, viewer.current.extras, name, format === 'glb', viewer.current.windowsForExport);
    download(blob, `${name}.${format}`);
    setStatus(`Saved ${name}.${format} (${(blob.size / 1048576).toFixed(1)} MB)`);
    setToast(`Saved ${name}.${format}. In Blender: File, Import, glTF 2.0.`);
  };

  const addModel = async (file: File) => {
    const gltf = await new GLTFLoader().parseAsync(await file.arrayBuffer(), '');
    const obj = gltf.scene; obj.name = file.name.replace(/\.(glb|gltf)$/i, '');
    const box = new THREE.Box3().setFromObject(obj);
    obj.position.y -= box.min.y;
    obj.traverse((o) => { if ((o as THREE.Mesh).isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    const holder = new THREE.Group(); holder.name = obj.name; holder.add(obj);
    const ground = viewer.current?.place.children.filter((c) => c.name === 'Ground') || [];
    const hit = new THREE.Raycaster(new THREE.Vector3(0, 5000, 0), new THREE.Vector3(0, -1, 0)).intersectObjects(ground, true)[0];
    holder.position.set(0, hit ? hit.point.y : 0, 0);
    viewer.current?.addModel(holder);
    setModels((m) => [...m, { name: obj.name, obj: holder, scale: 1, rot: 0 }]);
  };

    const layerNames = useMemo(() => (built ? sceneNames : []), [built, sceneNames]);
  const layerCount = (n: string) => !built ? '' : n === 'Walls' || n === 'Roofs' ? built.stats.buildings.toLocaleString() : n === 'Windows' ? (built.openings.length / 12).toLocaleString() : n === 'Roads' ? built.stats.roads.toLocaleString() : n === 'Trees' ? built.stats.trees.toLocaleString() : '';
  const center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2];
  const dismissWelcome = () => { localStorage.setItem('tk.welcome', '1'); setWelcome(false); };
  const fileInput = useRef<HTMLInputElement>(null);
  const pickModel = () => fileInput.current?.click();

  return (
    <div className="h-full w-full flex flex-col bg-ink-950 text-ink-100">
      <input ref={fileInput} type="file" accept=".glb,.gltf" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) { addModel(f); setLeft('scene'); } e.target.value = ''; }} />

      {/* top bar */}
      <header className="h-12 shrink-0 surface border-b hair flex items-center px-3 gap-3">
        <div className="flex items-center gap-2.5 w-[248px] shrink-0">
          <Art name="fire" size={30} />
          <div className="leading-none">
            <div className="title text-[19px] leading-none">Terrakiln</div>
            <div className="text-[10px] text-ink-400 mt-0.5 tracking-wide">Studio</div>
          </div>
        </div>
        <div className="flex-1 flex items-center justify-center gap-1.5 text-[12px] min-w-0">
          <span className="text-ink-400">Places</span><span className="text-ink-600">/</span>
          <span className="text-ink-100 font-medium truncate">{placeName}</span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Segmented value={mode} onChange={setMode} options={[
            { value: 'map', label: 'Map', icon: <MapTrifold size={15} weight="fill" /> },
            { value: '3d', label: '3D', icon: <Cube size={15} weight="fill" /> },
          ]} />
          <a href="https://github.com/Ememzyvisuals/Terrakiln" target="_blank" rel="noreferrer" className="w-8 h-8 grid place-items-center rounded-lg text-ink-300 hover:text-white hover:bg-white/[.06]" title="Terrakiln on GitHub"><GithubLogo size={18} weight="fill" /></a>
          <Button variant="primary" disabled={!built || busy} onClick={() => setTab('export')} icon={<Package size={15} weight="fill" />}>Export</Button>
        </div>
      </header>

      <div className="flex-1 flex min-h-0">
        {/* left: places and the scene tree */}
        <aside className="w-[264px] shrink-0 surface border-r hair flex flex-col min-h-0">
          <div className="flex items-center gap-4 px-4 h-11 border-b hair text-[12px] font-medium">
            {(['places', 'scene'] as const).map((t) => (
              <button key={t} onClick={() => setLeft(t)} className={cx('h-full relative', left === t ? 'text-white' : 'text-ink-400 hover:text-ink-100')}>
                {t === 'places' ? 'Places' : 'Scene'}
                {left === t && <span className="absolute left-0 right-0 bottom-0 h-0.5 rounded-full bg-kiln-500" />}
              </button>
            ))}
          </div>
          <div className="flex-1 overflow-y-auto scroll-thin">
            {left === 'places' && (
              <div className="p-3 space-y-3">
                <Search onPick={(hit) => choose(hit.lon, hit.lat, `${hit.name}${hit.detail ? ', ' + hit.detail.split(',')[0] : ''}`, size, hit)} onCoords={(lon, lat) => choose(lon, lat, fmtCoord(lon, lat))} />
                <div className="text-[11px] font-semibold text-ink-400 px-1 pt-1">Try a place</div>
                <div className="space-y-0.5">
                  {PRESETS.map((p) => {
                    const on = placeName === `${p.name}, ${p.detail}`;
                    return (
                      <button key={p.name} onClick={() => { setSize(p.size); choose(p.lon, p.lat, `${p.name}, ${p.detail}`, p.size); }}
                        className={cx('w-full h-9 px-2.5 rounded-lg flex items-center gap-2.5 text-left text-[12.5px] transition-colors', on ? 'row-active' : 'text-ink-200 hover:bg-white/[.05]')}>
                        <span className={on ? 'text-white' : 'text-ink-400'}>{p.icon}</span>
                        <span className="flex-1 truncate">{p.name}</span>
                        <span className={cx('text-[11px]', on ? 'text-white/80' : 'text-ink-500')}>{p.detail}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            {left === 'scene' && (
              <div className="p-2">
                {!built && (
                  <div className="flex flex-col items-center text-center px-4 py-8">
                    <Art name="cube" size={84} className="bob" />
                    <div className="display text-[14px] font-semibold mt-4">Your scene is empty</div>
                    <p className="text-[11.5px] text-ink-400 mt-1 leading-relaxed">Build a place and every layer shows up here, ready to hide or keep.</p>
                  </div>
                )}
                {built && (
                  <>
                    <div className="h-8 px-2 flex items-center gap-2 text-[12px] text-ink-100 font-medium"><MapPinArea {...I} className="text-kiln-400" /><span className="truncate">{placeName}</span></div>
                    {layerNames.map((n) => {
                      const on = layerVis[n] !== false;
                      return (
                        <div key={n} className="group h-8 pl-7 pr-1.5 rounded-lg flex items-center gap-2.5 text-[12px] hover:bg-white/[.04]">
                          <span className={on ? 'text-ink-300' : 'text-ink-600'}>{LAYER_ICON[n] || <Cube {...I} />}</span>
                          <span className={cx('flex-1 truncate', on ? 'text-ink-200' : 'text-ink-500')}>{n}</span>
                          <span className="num text-[10.5px] text-ink-500">{layerCount(n)}</span>
                          <button title={on ? 'Hide' : 'Show'} onClick={() => setLayerVis({ ...layerVis, [n]: !on })} className={cx('w-6 h-6 grid place-items-center rounded-md hover:bg-white/[.08]', on ? 'text-ink-400' : 'text-ink-600')}>{on ? <Eye size={14} weight="fill" /> : <EyeSlash size={14} weight="fill" />}</button>
                        </div>
                      );
                    })}
                    {models.length > 0 && <div className="h-8 px-2 mt-2 flex items-center gap-2 text-[12px] text-ink-100 font-medium"><Cube {...I} className="text-sky-300" />Your models</div>}
                    {models.map((m, i) => (
                      <div key={i} className="h-8 pl-7 pr-1.5 rounded-lg flex items-center gap-2.5 text-[12px] hover:bg-white/[.04]">
                        <Cube {...I} className="text-ink-300" /><span className="flex-1 truncate text-ink-200">{m.name}</span>
                        <button title="Remove" className="w-6 h-6 grid place-items-center rounded-md text-ink-400 hover:text-rose-300 hover:bg-white/[.08]" onClick={() => { viewer.current?.extras.remove(m.obj); setModels(models.filter((_, j) => j !== i)); }}><Trash size={14} weight="fill" /></button>
                      </div>
                    ))}
                  </>
                )}
              </div>
            )}
          </div>
          <div className="border-t hair p-2 space-y-0.5">
            <button disabled={!built} onClick={pickModel} className="w-full h-8 px-2.5 rounded-lg flex items-center gap-2.5 text-[12px] text-ink-300 hover:bg-white/[.05] hover:text-white disabled:opacity-40 disabled:pointer-events-none"><FilePlus {...I} />Import a model</button>
            <a href="https://github.com/Ememzyvisuals/Terrakiln/issues" target="_blank" rel="noreferrer" className="w-full h-8 px-2.5 rounded-lg flex items-center gap-2.5 text-[12px] text-ink-300 hover:bg-white/[.05] hover:text-white"><Question {...I} />Help and feedback</a>
          </div>
        </aside>

        {/* the stage */}
        <main className="relative flex-1 min-w-0 overflow-hidden grid-bg">
          <div className={cx('absolute inset-0 transition-opacity duration-500', mode === 'map' ? 'opacity-100' : 'opacity-0 pointer-events-none')}>
            <MapPicker bbox={bbox} onBox={(b) => { setBbox(b); setPlaceName(fmtCoord((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)); }} size={size} drawing={drawing} onDrawn={() => setDrawing(false)} apiRef={mapApi} />
          </div>
          <div ref={viewHost} className={cx('absolute inset-0 transition-opacity duration-500', mode === '3d' ? 'opacity-100' : 'opacity-0 pointer-events-none')} />

          {/* top centre pill */}
          <div className="absolute top-3 left-1/2 -translate-x-1/2 pill rounded-full h-11 pl-4 pr-1.5 flex items-center gap-3 z-20 max-w-[calc(100%-300px)]">
            <MapPinArea {...I} className="text-kiln-400 shrink-0" />
            <span className="text-[12.5px] font-medium truncate">{placeName}</span>
            <span className="num text-[11px] text-ink-400 shrink-0">{Math.round(w)} x {Math.round(h)} m</span>
            <Button variant="primary" className="rounded-full !h-8 px-4 shrink-0" disabled={busy || tooBig} onClick={start}
              icon={busy ? <CircleNotch size={15} weight="bold" className="animate-spin" /> : <Fire size={15} weight="fill" />}>
              {busy ? 'Building' : built ? 'Build again' : 'Build this place'}
            </Button>
          </div>

          {/* slim tool bar */}
          <div className="absolute left-3 top-1/2 -translate-y-1/2 pill rounded-2xl p-1 flex flex-col gap-0.5 z-20">
            <Tool title="Move the box" on={mode === 'map' && !drawing} onClick={() => { setMode('map'); setDrawing(false); }}><Cursor size={18} weight="fill" /></Tool>
            <Tool title="Draw your own box" on={drawing} onClick={() => { setMode('map'); setDrawing(true); }}><SelectionPlus size={18} weight="fill" /></Tool>
            <div className="h-px bg-white/10 mx-1.5 my-1" />
            {([['top', 'Top view', <Crosshair size={18} weight="fill" key="t" />], ['angled', 'Angled view', <Drone size={18} weight="fill" key="a" />], ['street', 'Street view', <PersonSimpleWalk size={18} weight="fill" key="s" />]] as [CameraView, string, JSX.Element][]).map(([v, l, ic]) => (
              <Tool key={v} title={l} disabled={!hasMesh} onClick={() => { setMode('3d'); setOrbit(false); viewer.current?.view(v); }}>{ic}</Tool>
            ))}
            <Tool title="Slow orbit" on={orbit} disabled={!hasMesh} onClick={() => { setMode('3d'); setOrbit((o) => !o); }}><Planet size={18} weight="fill" /></Tool>
          </div>

          {/* live numbers, top left */}
          {mode === '3d' && hasMesh && built && (
            <div className="absolute left-[68px] top-3 chip rounded-xl px-3 py-2 text-[11px] leading-[18px] text-ink-400 z-10 pointer-events-none">
              <div className="flex justify-between gap-4">Buildings<span className="num text-white">{built.stats.buildings.toLocaleString()}</span></div>
              <div className="flex justify-between gap-4">Triangles<span className="num text-white">{Math.round(vstats.triangles / 1000)}k</span></div>
              <div className="flex justify-between gap-4">Draw calls<span className="num text-white">{vstats.calls}</span></div>
            </div>
          )}

          {/* minimap, top right */}
          {mode === '3d' && hasMesh && (
            <div className="absolute right-3 top-3 pill rounded-2xl p-1.5 z-10">
              <Minimap map={data.current.map} bbox={bbox} viewer={viewer} version={built ? built.stats.triangles : 0} />
              <div className="flex items-center justify-between px-1 pt-1.5 text-[10.5px] text-ink-400"><span className="truncate">{packTitle}</span><span className="num">{Math.round(w)} m</span></div>
            </div>
          )}

          {/* bottom centre pill */}
          {mode === '3d' && hasMesh && (
            <div className="absolute bottom-3 left-1/2 -translate-x-1/2 pill rounded-full p-1 flex items-center gap-0.5 z-20">
              {LIGHTS.map(([v, l, ic]) => (
                <button key={v} onClick={() => setLight(v)} className={cx('h-8 px-3.5 rounded-full text-[12px] font-medium inline-flex items-center gap-1.5 transition-colors', light === v ? 'bg-white text-ink-950' : 'text-ink-300 hover:text-white')}>{ic}{l}</button>
              ))}
              <span className="w-px h-5 bg-white/15 mx-1.5" />
              <span className="pr-3 text-[11.5px] text-ink-400 whitespace-nowrap flex items-center gap-1.5">Drag to turn, right drag to slide, <Kbd>W</Kbd><Kbd>A</Kbd><Kbd>S</Kbd><Kbd>D</Kbd> to move</span>
            </div>
          )}
          {mode === 'map' && !welcome && (
            <div className="absolute bottom-3 left-1/2 -translate-x-1/2 pill rounded-full h-10 px-4 flex items-center gap-3 text-[12px] text-ink-200 z-10 whitespace-nowrap">
              {drawing ? 'Drag on the map to draw your area' : 'Click anywhere to move the box'}
              <span className="w-px h-4 bg-white/15" />
              <span className="text-ink-400 flex items-center gap-1.5"><Kbd>Ctrl</Kbd><Kbd>K</Kbd> search</span>
            </div>
          )}

          {/* add a model */}
          {mode === '3d' && built && (
            <button onClick={pickModel} title="Add your own model" className="absolute right-4 bottom-4 w-12 h-12 rounded-full kiln-btn grid place-items-center text-white z-20"><Plus size={22} weight="bold" /></button>
          )}

          {/* first visit */}
          {mode === 'map' && welcome && !busy && (
            <div className="absolute inset-0 grid place-items-center z-30 bg-black/35">
              <div className="panel rounded-3xl w-[560px] overflow-hidden pop">
                <div className="relative px-8 pt-8 pb-6 bg-[radial-gradient(90%_80%_at_50%_0%,rgba(242,116,42,.25),transparent_65%)]">
                  <button onClick={dismissWelcome} title="Close" className="absolute top-4 right-4 w-8 h-8 grid place-items-center rounded-lg text-ink-400 hover:text-white hover:bg-white/[.07]"><X size={16} weight="bold" /></button>
                  <div className="flex justify-center items-end gap-2 h-[120px]">
                    <Art name="map-pin" size={92} className="bob [animation-delay:-.6s]" />
                    <Art name="3d" size={120} className="bob" />
                    <Art name="rocket" size={92} className="bob [animation-delay:-1.2s]" />
                  </div>
                  <h1 className="title text-[34px] text-center mt-5 leading-tight">Build any place on Earth in 3D</h1>
                  <p className="text-[13px] text-ink-300 text-center mt-2">Real streets, buildings and ground, made right here in your browser. No account, no upload, free.</p>
                </div>
                <div className="grid grid-cols-3 gap-2 px-6">
                  {([['map-pin', 'Pick a place', 'Search, paste coordinates or click'], ['fire', 'Build it', 'Ready in about a minute'], ['folder', 'Take it home', 'GLB for Blender and game engines']] as const).map(([a, t, d], n) => (
                    <div key={t} className="card rounded-2xl p-3.5">
                      <div className="flex items-center justify-between"><Art name={a} size={40} /><span className="num text-[12px] text-kiln-300">0{n + 1}</span></div>
                      <div className="display text-[14px] font-semibold mt-2.5">{t}</div>
                      <div className="text-[11.5px] text-ink-400 mt-0.5 leading-snug">{d}</div>
                    </div>
                  ))}
                </div>
                <div className="flex gap-2 p-6">
                  <Button variant="default" size="lg" className="flex-1" onClick={dismissWelcome}>Pick my own place</Button>
                  <Button variant="primary" size="lg" className="flex-1" icon={<Fire size={17} weight="fill" />} onClick={() => { dismissWelcome(); start(); }}>Build {placeName.split(',')[0]}</Button>
                </div>
              </div>
            </div>
          )}

          {/* nothing built yet, 3D view */}
          {mode === '3d' && !hasMesh && !busy && (
            <div className="absolute inset-0 grid place-items-center pointer-events-none">
              <div className="text-center max-w-sm rise">
                <Art name="sphere" size={110} className="mx-auto bob" />
                <div className="title text-[26px] mt-5">Nothing built yet</div>
                <p className="text-ink-400 mt-1.5 text-[13px]">Choose a place, then press Build this place at the top.</p>
              </div>
            </div>
          )}

          {busy && steps.length > 0 && <BuildOverlay steps={steps} place={placeName} compact={hasMesh} started={started} />}

          {toast && (
            <div className="absolute top-[64px] left-1/2 -translate-x-1/2 pill rounded-2xl pl-2 pr-2 h-12 flex items-center gap-2.5 text-[12.5px] z-30 rise max-w-[80%]">
              <Art name="tick" size={34} />
              <span className="truncate">{toast}</span>
              <button onClick={() => setToast(null)} className="w-7 h-7 grid place-items-center rounded-lg text-ink-400 hover:text-white hover:bg-white/[.07]"><X size={14} weight="bold" /></button>
            </div>
          )}

          {/* status: bottom left, or under the live numbers once a place is up */}
          <div className={cx('absolute left-[68px] chip rounded-full h-8 px-3 flex items-center gap-2 text-[11.5px] text-ink-300 max-w-[30%] z-10', mode === '3d' && hasMesh ? 'top-[100px]' : 'bottom-3')}>
            <span className={cx('w-2 h-2 rounded-full shrink-0', busy ? 'bg-kiln-400 pulse-dot' : built ? 'bg-emerald-400' : 'bg-ink-500')} />
            <span className="truncate">{status}</span>
          </div>
        </main>

        {/* right: properties */}
        <aside className="w-[300px] shrink-0 surface border-l hair flex flex-col min-h-0">
          <div className="flex items-center gap-1 px-2 h-11 border-b hair">
            {([['design', 'Design', <Sliders size={14} weight="fill" key="d" />], ['film', 'Film', <FilmSlate size={14} weight="fill" key="f" />], ['export', 'Export', <Package size={14} weight="fill" key="e" />]] as [Tab, string, JSX.Element][]).map(([t, l, ic]) => (
              <button key={t} onClick={() => setTab(t)} className={cx('h-8 px-3 rounded-lg text-[12px] font-medium inline-flex items-center gap-1.5 transition-colors', tab === t ? 'bg-[#26262c] text-white' : 'text-ink-400 hover:text-ink-100')}>{ic}{l}</button>
            ))}
          </div>
          <div className="flex-1 overflow-y-auto scroll-thin">
            {tab === 'design' && (
              <>
                <Section title="Area" right={<button title="Draw your own box" onClick={() => { setMode('map'); setDrawing(true); }} className="w-7 h-7 grid place-items-center rounded-md text-ink-400 hover:text-white hover:bg-white/[.07]"><SelectionPlus size={15} weight="fill" /></button>}>
                  <Row label="Centre"><Field k="Lat" v={center[1].toFixed(4)} /><Field k="Lon" v={center[0].toFixed(4)} /></Row>
                  <Row label="Size"><Field k="W" v={`${Math.round(w)}`} /><Field k="D" v={`${Math.round(h)}`} /></Row>
                  <Row label="Area"><Field v={`${((w * h) / 1e6).toFixed(2)} km²`} wide /></Row>
                  <Slider label="Box size" value={size} min={200} max={2000} step={50} format={(v) => `${v} m`} onChange={(v) => {
                    setSize(v); setBbox(boxAround(center[0], center[1], v));
                  }} />
                  {tooBig && <p className="text-[11.5px] text-amber-300/90">This area is over {MAX_SIDE / 1000} km on a side. Make it smaller so it builds quickly.</p>}
                </Section>
                <Section title="Style pack" right={<span className="text-[11px] text-ink-400 truncate max-w-[130px]">{packTitle}</span>}>
                  <div className="space-y-0.5 max-h-[248px] overflow-y-auto scroll-thin -mx-1 px-1">
                    <PackRow active={packChoice === 'auto'} onClick={() => setPackChoice('auto')} title="Automatic" sub={packs.find((p) => p.name === autoPack?.pack)?.title || 'Finding the region'} swatch={packs.find((p) => p.name === autoPack?.pack)?.swatch || []} />
                    {packs.map((p) => <PackRow key={p.name} active={packChoice === p.name} onClick={() => setPackChoice(p.name)} title={p.title} swatch={p.swatch} />)}
                  </div>
                </Section>
                <Section title="Light">
                  <Segmented full value={light} onChange={setLight} options={LIGHTS.map(([v, l, ic]) => ({ value: v, label: l, icon: ic }))} />
                  <p className="text-[11.5px] text-ink-400 leading-relaxed">At night the windows light up across the whole place, and films pick up the same mood.</p>
                </Section>
                <Section title="Build">
                  <Slider label="Terrain height" value={opts.heightScale} min={0} max={3} step={0.25} format={(v) => `${v.toFixed(2)}x`} onChange={(v) => setOpts({ ...opts, heightScale: v })} />
                  <Row label="Trees"><Toggle on={opts.trees} onChange={(v) => setOpts({ ...opts, trees: v })} /></Row>
                  <Row label="Solid base"><Toggle on={opts.base} onChange={(v) => setOpts({ ...opts, base: v })} /></Row>
                </Section>
                {models.length > 0 && (
                  <Section title="Your models">
                    {models.map((m, i) => (
                      <div key={i} className="space-y-2.5">
                        <div className="text-[12px] text-ink-200 truncate">{m.name}</div>
                        <Slider label="Scale" value={m.scale} min={0.1} max={10} step={0.1} format={(v) => `${v.toFixed(1)}x`} onChange={(v) => { m.obj.scale.setScalar(v); setModels(models.map((x, j) => (j === i ? { ...x, scale: v } : x))); }} />
                        <Slider label="Turn" value={m.rot} min={0} max={360} step={5} format={(v) => `${v}°`} onChange={(v) => { m.obj.rotation.y = (v * Math.PI) / 180; setModels(models.map((x, j) => (j === i ? { ...x, rot: v } : x))); }} />
                      </div>
                    ))}
                  </Section>
                )}
              </>
            )}

            {tab === 'film' && <FilmPanel viewer={viewer} ready={!!built} placeName={placeName} />}

            {tab === 'export' && (
              <>
                <div className="px-4 pt-5 pb-4 border-b hair flex items-center gap-3.5">
                  <Art name="rocket" size={64} className="bob" />
                  <div><div className="display text-[15px] font-semibold">Take it anywhere</div><div className="text-[11.5px] text-ink-400 mt-0.5 leading-snug">One file with every layer, in metres, centred on the origin.</div></div>
                </div>
                <Section title="Download">
                  <Segmented full value={format} onChange={setFormat} options={[{ value: 'glb', label: 'GLB, one file' }, { value: 'gltf', label: 'glTF, text' }]} />
                  {built && (
                    <>
                      <Row label="Buildings"><Field v={built.stats.buildings.toLocaleString()} /></Row>
                      <Row label="Roads"><Field v={built.stats.roads.toLocaleString()} /></Row>
                      <Row label="Trees"><Field v={built.stats.trees.toLocaleString()} /></Row>
                      <Row label="Triangles"><Field v={`${Math.round(built.stats.triangles / 1000)}k`} /></Row>
                    </>
                  )}
                  <Button variant="primary" size="lg" className="w-full" disabled={!built || busy} icon={<Package size={17} weight="fill" />} onClick={doExport}>Download {format.toUpperCase()}</Button>
                  {!built && <p className="text-[11.5px] text-ink-400">Build a place first, then download it here.</p>}
                </Section>
                <Section title="Open it in">
                  <EngineRow icon={<Planet {...I} />} title="Blender" text="File, Import, glTF 2.0." />
                  <EngineRow icon={<Lightning {...I} />} title="Godot and Unreal" text="Drop the GLB into the project." />
                  <EngineRow icon={<Cube {...I} />} title="Unity" text="Add glTFast, then drop the GLB in." />
                </Section>
              </>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

function Tool({ children, title, on, disabled, onClick }: { children: React.ReactNode; title: string; on?: boolean; disabled?: boolean; onClick: () => void }) {
  return (
    <button title={title} disabled={disabled} onClick={onClick} className={cx('w-9 h-9 rounded-xl grid place-items-center transition-colors disabled:opacity-30 disabled:pointer-events-none',
      on ? 'bg-kiln-500 text-white' : 'text-ink-300 hover:text-white hover:bg-white/[.08]')}>{children}</button>
  );
}

function EngineRow({ icon, title, text }: { icon: JSX.Element; title: string; text: string }) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-8 h-8 rounded-lg bg-[#26262c] grid place-items-center text-ink-300 shrink-0">{icon}</span>
      <div className="min-w-0"><div className="text-[12px] font-medium">{title}</div><div className="text-[11.5px] text-ink-400 truncate">{text}</div></div>
    </div>
  );
}

function PackRow({ active, onClick, title, sub, swatch }: { active: boolean; onClick: () => void; title: string; sub?: string; swatch: string[] }) {
  return (
    <button onClick={onClick} className={cx('w-full text-left h-9 px-2 rounded-lg flex items-center gap-2.5 transition-colors', active ? 'bg-[#2a2a31] ring-1 ring-inset ring-kiln-500/70' : 'hover:bg-white/[.04]')}>
      <span className="flex -space-x-1 shrink-0">
        {[0, 1, 2, 3].map((i) => <span key={i} className="w-3.5 h-3.5 rounded-full ring-2 ring-[#16161a]" style={{ background: swatch[i] || '#444' }} />)}
      </span>
      <span className={cx('flex-1 min-w-0 text-[12px] truncate', active ? 'text-white' : 'text-ink-200')}>{title}{sub && <span className="text-ink-400">, {sub}</span>}</span>
    </button>
  );
}

function Search({ onPick, onCoords }: { onPick: (h: SearchHit) => void; onCoords: (lon: number, lat: number) => void }) {
  const [q, setQ] = useState('');
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); input.current?.focus(); } };
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k);
  }, []);
  useEffect(() => {
    if (q.trim().length < 3 || parseCoords(q)) { setHits([]); return; }
    const ac = new AbortController();
    const t = setTimeout(async () => {
      setLoading(true);
      try { setHits(await searchPlaces(q, ac.signal)); setOpen(true); } catch { /* still typing */ } finally { setLoading(false); }
    }, 450);
    return () => { clearTimeout(t); ac.abort(); };
  }, [q]);
  const coords = parseCoords(q);
  return (
    <div className="relative">
      <div className="field rounded-lg h-9 flex items-center gap-2 px-2.5 focus-within:ring-1 focus-within:ring-kiln-500/60">
        <MagnifyingGlass size={15} weight="bold" className="text-ink-400 shrink-0" />
        <input ref={input} value={q} onChange={(e) => setQ(e.target.value)} onFocus={() => hits.length && setOpen(true)} onBlur={() => setTimeout(() => setOpen(false), 150)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              if (coords) { onCoords(coords[0], coords[1]); setQ(''); input.current?.blur(); }
              else if (hits[0]) { onPick(hits[0]); setQ(''); setOpen(false); input.current?.blur(); }
            }
          }}
          placeholder="Search any place"
          className="flex-1 min-w-0 bg-transparent outline-none text-[12.5px] placeholder:text-ink-500" />
        {loading ? <CircleNotch size={14} weight="bold" className="animate-spin text-ink-400" /> : <Kbd>Ctrl K</Kbd>}
      </div>
      {((open && hits.length > 0) || coords) && (
        <div className="absolute z-30 top-11 left-0 right-0 panel rounded-xl overflow-hidden p-1 rise">
          {coords && (
            <button onMouseDown={() => { onCoords(coords[0], coords[1]); setQ(''); }} className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-white/[.06] flex items-center gap-2.5">
              <Crosshair size={16} weight="fill" className="text-kiln-400" /><span className="text-[12.5px]">Go to <span className="num">{fmtCoord(coords[0], coords[1])}</span></span>
            </button>
          )}
          {!coords && hits.map((h, i) => (
            <button key={i} onMouseDown={() => { onPick(h); setQ(''); setOpen(false); }} className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-white/[.06] flex items-center gap-2.5">
              <MapPinArea size={16} weight="fill" className="text-ink-400 shrink-0" />
              <div className="min-w-0"><div className="text-[12.5px] truncate">{h.name}</div><div className="text-[11px] text-ink-400 truncate">{h.detail}</div></div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
