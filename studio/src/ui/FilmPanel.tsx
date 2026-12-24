import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { AudioBufferSource, BufferTarget, CanvasSource, Mp4OutputFormat, Output, QUALITY_HIGH, WebMOutputFormat, getFirstEncodableAudioCodec, getFirstEncodableVideoCodec } from 'mediabunny';
import { Camera, CircleNotch, FilmSlate, Key, Microphone, Pause, Play, Plus, Trash, FileAudio, Sparkle, Waveform } from '@phosphor-icons/react';
import { Art, Button, Row, Section, Segmented, Slider, Toggle, cx } from './parts';
import type { Viewer } from '../three/viewer';
import { download } from '../three/export';
import { LANGUAGES, loadVoice, saveVoice, synthesize, type VoiceSettings } from '../lib/voice';
import { slugify } from '../lib/geo';

interface Key { pos: THREE.Vector3; target: THREE.Vector3; hold: number }

export default function FilmPanel({ viewer, ready, placeName }: { viewer: React.MutableRefObject<Viewer | null>; ready: boolean; placeName: string }) {
  const [keys, setKeys] = useState<Key[]>([]);
  const [seconds, setSeconds] = useState(12);
  const [res, setRes] = useState<'720' | '1080'>('1080');
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [msg, setMsg] = useState('');
  const [voice, setVoice] = useState<VoiceSettings>(() => loadVoice());
  const [script, setScript] = useState('');
  const [audio, setAudio] = useState<{ buf: AudioBuffer; label: string } | null>(null);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const ctx = useRef<AudioContext | null>(null);
  const t0 = useRef(0);

  useEffect(() => { saveVoice(voice); }, [voice]);

  const sample = (t: number) => sampleKeys(keys, t);

  useEffect(() => {
    const v = viewer.current; if (!v) return;
    if (!playing || keys.length < 2) { v.beforeRender = undefined; v.controls.enabled = true; return; }
    v.controls.enabled = false;
    t0.current = performance.now();
    v.beforeRender = (now) => {
      const t = ((now - t0.current) / 1000 / seconds) % 1;
      const { pos, target } = sample(t);
      v.camera.position.copy(pos); v.controls.target.copy(target);
    };
    return () => { v.beforeRender = undefined; v.controls.enabled = true; };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, keys, seconds]);

  const addKey = () => {
    const v = viewer.current; if (!v) return;
    setKeys((k) => [...k, { pos: v.camera.position.clone(), target: v.controls.target.clone(), hold: 0 }]);
  };

  const preset = (kind: 'orbit' | 'flyover' | 'street') => {
    const v = viewer.current; if (!v) return;
    const s = v.span, k: Key[] = [];
    const c = new THREE.Vector3();
    if (kind === 'orbit') for (let i = 0; i <= 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      k.push({ pos: new THREE.Vector3(Math.cos(a) * s * 0.62, s * 0.38, Math.sin(a) * s * 0.62), target: c.clone(), hold: 0 });
    } else if (kind === 'flyover') {
      k.push({ pos: new THREE.Vector3(-s * 0.7, s * 0.55, s * 0.7), target: new THREE.Vector3(-s * 0.1, 0, 0), hold: 0 });
      k.push({ pos: new THREE.Vector3(-s * 0.2, s * 0.28, s * 0.25), target: new THREE.Vector3(s * 0.05, 0, -s * 0.1), hold: 0 });
      k.push({ pos: new THREE.Vector3(s * 0.25, s * 0.18, -s * 0.05), target: new THREE.Vector3(s * 0.3, 0, -s * 0.35), hold: 0 });
      k.push({ pos: new THREE.Vector3(s * 0.6, s * 0.4, -s * 0.55), target: new THREE.Vector3(0, 0, 0), hold: 0 });
    } else {
      for (let i = 0; i <= 4; i++) {
        const x = -s * 0.35 + (s * 0.7 * i) / 4;
        k.push({ pos: new THREE.Vector3(x, 14 + 4 * Math.sin(i), s * 0.12), target: new THREE.Vector3(x + s * 0.15, 6, -s * 0.05), hold: 0 });
      }
    }
    setKeys(k);
  };

  const record = async () => {
    const v = viewer.current; if (!v || keys.length < 2) return;
    setPlaying(false);
    const [W, H] = res === '1080' ? [1920, 1080] : [1280, 720];
    const fps = 30, frames = Math.round(seconds * fps);
    v.paused = true;
    try {
      // H.264 in MP4 where the browser can encode it, VP9 in WebM where it cannot
      const vcodec = await getFirstEncodableVideoCodec(['avc', 'vp9', 'av1'], { width: W, height: H });
      if (!vcodec) throw new Error('This browser cannot encode video. Chrome, Edge or Safari can.');
      const mp4 = vcodec === 'avc';
      const output = new Output({ format: mp4 ? new Mp4OutputFormat({ fastStart: 'in-memory' }) : new WebMOutputFormat(), target: new BufferTarget() });
      const video = new CanvasSource(v.canvas, { codec: vcodec, bitrate: QUALITY_HIGH });
      output.addVideoTrack(video, { frameRate: fps });
      let audioSrc: AudioBufferSource | null = null;
      if (audio) {
        const acodec = await getFirstEncodableAudioCodec(mp4 ? ['aac', 'opus'] : ['opus'], { numberOfChannels: audio.buf.numberOfChannels, sampleRate: audio.buf.sampleRate });
        if (acodec) { audioSrc = new AudioBufferSource({ codec: acodec, bitrate: QUALITY_HIGH }); output.addAudioTrack(audioSrc); }
      }
      await output.start();
      for (let i = 0; i < frames; i++) {
        const { pos, target } = sample(i / Math.max(1, frames - 1));
        v.renderShot(pos, target, W, H);
        await video.add(i / fps, 1 / fps);
        if (i % 6 === 0) { setProgress(i / frames); await new Promise((r) => setTimeout(r, 0)); }
      }
      if (audioSrc && audio) await audioSrc.add(trim(audio.buf, seconds));
      await output.finalize();
      const buf = (output.target as BufferTarget).buffer!;
      const name = `terrakiln-${slugify(placeName)}-film.${mp4 ? 'mp4' : 'webm'}`;
      download(new Blob([buf], { type: mp4 ? 'video/mp4' : 'video/webm' }), name);
      setMsg(`Saved ${name} (${(buf.byteLength / 1048576).toFixed(1)} MB, ${W} x ${H}, ${seconds} s).`);
    } catch (e) {
      setMsg(`Recording stopped: ${(e as Error).message}`);
    } finally {
      v.endShots(); v.paused = false; setProgress(null);
    }
  };

  const makeVoice = async () => {
    setVoiceBusy(true); setMsg('');
    try {
      ctx.current ??= new AudioContext();
      const buf = await synthesize(voice, script, ctx.current);
      setAudio({ buf, label: `PlotWeaver voice, ${buf.duration.toFixed(1)} s` });
      if (buf.duration > seconds) setSeconds(Math.ceil(buf.duration + 1));
    } catch (e) { setMsg((e as Error).message); } finally { setVoiceBusy(false); }
  };

  const useFile = async (f: File) => {
    ctx.current ??= new AudioContext();
    const buf = await ctx.current.decodeAudioData(await f.arrayBuffer());
    setAudio({ buf, label: `${f.name}, ${buf.duration.toFixed(1)} s` });
  };

  const listen = () => {
    if (!audio) return;
    ctx.current ??= new AudioContext();
    const s = ctx.current.createBufferSource(); s.buffer = audio.buf; s.connect(ctx.current.destination); s.start();
  };

  return (
    <>
      <Section title="Camera path">
        <p className="text-[12px] text-ink-400 leading-relaxed">Start from a ready path, or move the camera and add your own shots. The film glides through every shot.</p>
        <div className="grid grid-cols-3 gap-2">
          {([['orbit', 'Orbit', <Art name="sphere" size={38} key="o" />], ['flyover', 'Fly over', <Art name="rocket" size={38} key="f" />], ['street', 'Street pass', <Art name="video-cam" size={38} key="s" />]] as const).map(([k, l, i]) => (
            <button key={k} disabled={!ready} onClick={() => preset(k)} className="card card-hover rounded-xl h-[84px] flex flex-col items-center justify-center gap-1.5 text-[12px] text-ink-200 disabled:opacity-40 transition-colors">
              {i}{l}
            </button>
          ))}
        </div>
        <Button variant="default" className="w-full" disabled={!ready} icon={<Camera size={17} weight="fill" />} onClick={addKey}>Add the current view as a shot</Button>
        {keys.length > 0 && (
          <div className="flex gap-2 overflow-x-auto scroll-thin pb-1">
            {keys.map((k, i) => (
              <div key={i} className="card rounded-xl shrink-0 w-[84px] p-2 relative group">
                <div className="h-10 rounded-lg bg-gradient-to-br from-kiln-400/25 to-sky-500/15 grid place-items-center text-kiln-200"><Camera size={18} weight="fill" /></div>
                <div className="display text-[12px] font-semibold mt-1.5">Shot {i + 1}</div>
                <div className="num text-[9.5px] text-ink-500 truncate">{Math.round(k.pos.y)} m up</div>
                <button className="absolute top-1 right-1 w-6 h-6 rounded-md grid place-items-center bg-black/50 text-ink-300 hover:text-rose-300 opacity-0 group-hover:opacity-100" onClick={() => setKeys(keys.filter((_, j) => j !== i))}><Trash size={12} weight="bold" /></button>
              </div>
            ))}
          </div>
        )}
        <Slider label="Length" value={seconds} min={4} max={60} step={1} format={(v) => `${v} s`} onChange={setSeconds} />
        <Button variant="soft" className="w-full" disabled={keys.length < 2} icon={playing ? <Pause size={17} weight="fill" /> : <Play size={17} weight="fill" />} onClick={() => setPlaying((p) => !p)}>
          {playing ? 'Stop the preview' : 'Preview the film'}
        </Button>
      </Section>

      <Section title="Voiceover">
        <textarea value={script} onChange={(e) => setScript(e.target.value)} rows={4} placeholder="Write what the narrator says. For example: Welcome to Balogun, the busiest market in Lagos."
          className="w-full rounded-lg field px-3.5 py-3 text-[13px] placeholder:text-ink-500 outline-none focus:border-kiln-400/60 resize-none" />
        <div className="grid grid-cols-2 gap-2">
          <select value={voice.language} onChange={(e) => setVoice({ ...voice, language: e.target.value })} className="h-9 rounded-lg field px-2.5 text-[12.5px]">
            {LANGUAGES.map((l) => <option key={l.value} value={l.value}>{l.label}</option>)}
          </select>
          <input value={voice.voice} onChange={(e) => setVoice({ ...voice, voice: e.target.value })} placeholder="Voice name" className="h-9 rounded-lg field px-3 text-[12.5px] placeholder:text-ink-500 outline-none focus:border-kiln-400/60" />
        </div>
        <div className="card rounded-xl p-3.5 space-y-2.5">
          <div className="flex items-center gap-2.5"><Art name="mic" size={44} /><div><div className="text-[13px] font-semibold">Your PlotWeaver key</div><div className="text-[11px] text-ink-400">Voices in Pidgin, Yoruba, Igbo, Hausa and English</div></div></div>
          <input value={voice.baseUrl} onChange={(e) => setVoice({ ...voice, baseUrl: e.target.value })} placeholder="PlotWeaver API address" className="w-full h-10 rounded-xl bg-black/30 border border-white/[.08] px-3 text-[12.5px] placeholder:text-ink-500 outline-none focus:border-kiln-400/60" />
          <input type="password" autoComplete="off" value={voice.apiKey} onChange={(e) => setVoice({ ...voice, apiKey: e.target.value })} placeholder="API key" className="w-full h-10 rounded-xl bg-black/30 border border-white/[.08] px-3 text-[12.5px] placeholder:text-ink-500 outline-none focus:border-kiln-400/60" />
          <Row label="Remember on this device"><Toggle on={voice.remember} onChange={(v) => setVoice({ ...voice, remember: v })} /></Row>
          <p className="text-[11px] text-ink-400 leading-relaxed">The key goes only to PlotWeaver, straight from your browser. Terrakiln has no server and never sees it.</p>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Button variant="default" disabled={!script.trim() || voiceBusy} icon={voiceBusy ? <CircleNotch size={16} className="animate-spin" /> : <Microphone size={17} weight="fill" />} onClick={makeVoice}>Make voiceover</Button>
          <label className="inline-flex items-center justify-center gap-2 h-9 px-3 rounded-xl text-[12.5px] font-medium bg-white/[.06] hover:bg-white/[.1] text-ink-100 border border-white/[.08] cursor-pointer">
            <FileAudio size={17} weight="fill" />Audio file
            <input type="file" accept="audio/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) useFile(f); e.target.value = ''; }} />
          </label>
        </div>
        {audio && (
          <div className="flex items-center gap-3 rounded-2xl tile-active px-3 h-12 text-[12.5px]">
            <Waveform size={20} weight="fill" className="text-kiln-200" />
            <span className="truncate flex-1">{audio.label}</span>
            <div className="flex items-center gap-1">
              <button className="w-8 h-8 grid place-items-center rounded-lg text-ink-100 hover:bg-white/10" onClick={listen}><Play size={15} weight="fill" /></button>
              <button className="w-8 h-8 grid place-items-center rounded-lg text-ink-300 hover:text-rose-300 hover:bg-white/10" onClick={() => setAudio(null)}><Trash size={15} weight="fill" /></button>
            </div>
          </div>
        )}
      </Section>

      <Section title="Record">
        <Segmented full value={res} onChange={setRes} options={[{ value: '720', label: '1280 x 720' }, { value: '1080', label: '1920 x 1080' }]} />
        <Button variant="primary" size="lg" className="w-full" disabled={keys.length < 2 || progress !== null} icon={progress !== null ? <CircleNotch size={18} className="animate-spin" /> : <FilmSlate size={18} weight="fill" />} onClick={record}>
          {progress !== null ? `Recording ${Math.round(progress * 100)}%` : 'Record the film'}
        </Button>
        {progress !== null && <div className="h-2 rounded-full bg-white/[.07] overflow-hidden"><div className="h-full kiln-grad rounded-full transition-all" style={{ width: `${progress * 100}%` }} /></div>}
        {msg && <p className={cx('text-[12px] leading-relaxed', msg.startsWith('Saved') ? 'text-emerald-300' : 'text-amber-300')}>{msg}</p>}
        <p className="text-[11.5px] text-ink-400 leading-relaxed flex gap-2"><Sparkle size={15} weight="fill" className="shrink-0 mt-0.5 text-kiln-300" />Recorded frame by frame in your browser, so every frame is smooth even on a slow computer.</p>
        <Button variant="ghost" className="w-full" icon={<Plus size={16} weight="bold" />} disabled={!ready} onClick={() => setKeys([])}>Start a new path</Button>
      </Section>
    </>
  );
}

function sampleKeys(keys: Key[], t: number) {
  if (keys.length === 1) return { pos: keys[0].pos.clone(), target: keys[0].target.clone() };
  const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  const pc = new THREE.CatmullRomCurve3(keys.map((k) => k.pos), false, 'centripetal');
  const tc = new THREE.CatmullRomCurve3(keys.map((k) => k.target), false, 'centripetal');
  return { pos: pc.getPointAt(ease), target: tc.getPointAt(ease) };
}

function trim(buf: AudioBuffer, seconds: number): AudioBuffer {
  if (buf.duration <= seconds) return buf;
  const n = Math.floor(seconds * buf.sampleRate);
  const out = new AudioBuffer({ length: n, numberOfChannels: buf.numberOfChannels, sampleRate: buf.sampleRate });
  for (let c = 0; c < buf.numberOfChannels; c++) out.copyToChannel(buf.getChannelData(c).subarray(0, n), c);
  return out;
}
