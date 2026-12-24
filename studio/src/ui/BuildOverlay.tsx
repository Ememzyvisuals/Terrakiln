import { useEffect, useState } from 'react';
import { CheckCircle, CircleNotch, XCircle } from '@phosphor-icons/react';
import { Art, cx } from './parts';

export type StepState = 'wait' | 'run' | 'done' | 'fail' | 'skip';
export interface Step { id: string; label: string; state: StepState; note?: string; weight: number }

const ART: Record<string, string> = { style: 'colour-palette', ground: 'map-pin', preview: 'flash', detail: 'compass', mesh: 'cube' };

export function progressOf(steps: Step[], creep: number) {
  let p = 0;
  for (const s of steps) {
    if (s.state === 'done' || s.state === 'skip' || s.state === 'fail') p += s.weight;
    else if (s.state === 'run') p += s.weight * creep;
  }
  return Math.min(0.99, p);
}

/** The build card: what is happening, how far along, and how long it has taken. */
export default function BuildOverlay({ steps, place, compact, started }: { steps: Step[]; place: string; compact: boolean; started: number }) {
  const [now, setNow] = useState(performance.now());
  useEffect(() => { const t = setInterval(() => setNow(performance.now()), 120); return () => clearInterval(t); }, []);
  const secs = (now - started) / 1000;
  const running = steps.find((s) => s.state === 'run');
  // a slow creep inside the running stage so the bar never sits still
  const creep = running ? 1 - Math.exp(-secs / (running.id === 'detail' ? 25 : 4)) : 0;
  const p = progressOf(steps, creep * 0.9);
  const pct = Math.round(p * 100);

  if (compact) {
    return (
      <div className="absolute left-1/2 -translate-x-1/2 bottom-[76px] pill rounded-2xl pl-2 pr-4 py-2 w-[420px] rise z-20">
        <div className="flex items-center gap-3">
          <Art name={running ? ART[running.id] || 'fire' : 'fire'} size={44} className="bob" />
          <div className="flex-1 min-w-0">
            <div className="flex items-baseline justify-between gap-3">
              <div className="text-[12.5px] font-medium truncate">{running?.label || 'Finishing'}</div>
              <div className="num text-[13px] text-kiln-300">{pct}%</div>
            </div>
            <div className="text-[11px] text-ink-400 truncate">{running?.note || 'The quick look is ready. Full detail is on its way.'}</div>
            <Bar p={p} className="mt-2" />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="absolute inset-0 grid place-items-center pointer-events-none z-20">
      <div className="panel rounded-2xl w-[420px] overflow-hidden rise pointer-events-auto">
        <div className="relative px-6 pt-6 pb-5 bg-[radial-gradient(120%_90%_at_85%_0%,rgba(242,116,42,.22),transparent_60%)]">
          <div className="flex items-center gap-4">
            <Art name="fire" size={76} className="bob" />
            <div className="min-w-0">
              <div className="text-[11px] uppercase tracking-[0.16em] text-kiln-300 font-semibold">Firing up</div>
              <div className="title text-[24px] leading-tight truncate">{place}</div>
              <div className="text-[11.5px] text-ink-400 mt-1">Built on your own computer. Nothing leaves this tab.</div>
            </div>
          </div>
          <div className="mt-5 flex items-end justify-between">
            <div className="num text-[40px] font-semibold leading-none">{pct}<span className="text-[18px] text-ink-400">%</span></div>
            <div className="num text-[12px] text-ink-400">{secs.toFixed(1)} s</div>
          </div>
          <Bar p={p} className="mt-3" />
        </div>
        <ul className="px-3 pb-3 space-y-0.5">
          {steps.map((s) => (
            <li key={s.id} className={cx('flex items-center gap-3 rounded-xl px-2.5 py-1.5 transition-colors', s.state === 'run' && 'bg-white/[.04]')}>
              <Art name={ART[s.id] || 'cube'} size={34} off={s.state === 'wait'} className={s.state === 'run' ? 'bob' : ''} />
              <div className="flex-1 min-w-0">
                <div className={cx('text-[12.5px]', s.state === 'wait' ? 'text-ink-500' : 'text-ink-100')}>{s.label}</div>
                {s.note && <div className="text-[11px] text-ink-400 truncate">{s.note}</div>}
              </div>
              {s.state === 'run' && <CircleNotch size={16} weight="bold" className="animate-spin text-kiln-300" />}
              {s.state === 'done' && <CheckCircle size={18} weight="fill" className="text-emerald-400" />}
              {s.state === 'fail' && <XCircle size={18} weight="fill" className="text-rose-400" />}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function Bar({ p, className }: { p: number; className?: string }) {
  return (
    <div className={cx('relative h-1.5 rounded-full bg-white/[.08] overflow-hidden', className)}>
      <div className="absolute inset-y-0 left-0 rounded-full kiln-grad" style={{ width: `${p * 100}%` }}>
        <div className="absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-white/50 to-transparent sheen" />
      </div>
    </div>
  );
}
