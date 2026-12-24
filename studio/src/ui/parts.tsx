import { useState, type ReactNode } from 'react';
import { CaretDown } from '@phosphor-icons/react';

export function cx(...c: (string | false | null | undefined)[]) { return c.filter(Boolean).join(' '); }

/** A ready-made 3D illustration from the 3dicons pack (public/art). */
export function Art({ name, size = 64, className, off }: { name: string; size?: number; className?: string; off?: boolean }) {
  return <img src={`/art/${name}.webp`} width={size} height={size} alt="" draggable={false} className={cx('art shrink-0 object-contain', off && 'art-off', className)} style={{ width: size, height: size }} />;
}

export function Button({ children, onClick, variant = 'default', disabled, className, title, icon, size = 'md' }: {
  children?: ReactNode; onClick?: () => void; variant?: 'default' | 'primary' | 'ghost' | 'soft';
  disabled?: boolean; className?: string; title?: string; icon?: ReactNode; size?: 'md' | 'lg';
}) {
  return (
    <button
      title={title}
      disabled={disabled}
      onClick={onClick}
      className={cx(
        'inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors select-none whitespace-nowrap active:scale-[.98]',
        size === 'lg' ? 'h-10 px-4 text-[13px]' : 'h-8 px-3 text-[12px]',
        'disabled:opacity-40 disabled:pointer-events-none focus-visible:outline-2 focus-visible:outline-kiln-400',
        variant === 'primary' && 'kiln-btn text-white',
        variant === 'default' && 'bg-[#26262c] hover:bg-[#2e2e35] text-ink-100',
        variant === 'soft' && 'bg-kiln-500/12 hover:bg-kiln-500/20 text-kiln-200',
        variant === 'ghost' && 'hover:bg-white/[.06] text-ink-300 hover:text-ink-100',
        className,
      )}
    >
      {icon}{children}
    </button>
  );
}

/** A collapsible property group, like the Shape and Material groups of a 3D editor. */
export function Section({ title, children, right, icon, closed }: { title: string; children: ReactNode; right?: ReactNode; icon?: ReactNode; closed?: boolean }) {
  const [open, setOpen] = useState(!closed);
  return (
    <section className="px-4 py-3.5 border-b hair last:border-b-0">
      <div className="flex items-center justify-between">
        <button onClick={() => setOpen(!open)} className="display flex items-center gap-1.5 text-[13px] font-semibold text-ink-100 hover:text-white">
          {icon}{title}<CaretDown size={11} weight="bold" className={cx('text-ink-400 transition-transform', !open && '-rotate-90')} />
        </button>
        {right}
      </div>
      {open && <div className="space-y-2.5 mt-3">{children}</div>}
    </section>
  );
}

export function Row({ label, children, icon }: { label: string; children: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 min-h-7">
      <div className="flex items-center gap-2 text-ink-400 text-[12px]">{icon}{label}</div>
      <div className="flex items-center gap-1.5">{children}</div>
    </div>
  );
}

/** A small read-out box with a dim letter in front, like X 105 in an editor. */
export function Field({ k, v, wide }: { k?: string; v: string; wide?: boolean }) {
  return (
    <span className={cx('field h-7 rounded-md px-2 inline-flex items-center gap-1.5 text-[11px] text-ink-100', wide ? 'min-w-[100px]' : 'min-w-[86px]')}>
      {k && <span className="text-ink-500 text-[11.5px]">{k}</span>}<span className="num">{v}</span>
    </span>
  );
}

export function Segmented<T extends string>({ value, options, onChange, full }: {
  value: T; options: { value: T; label: string; icon?: ReactNode }[]; onChange: (v: T) => void; full?: boolean;
}) {
  return (
    <div className={cx('inline-flex p-0.5 rounded-lg bg-[#121215] border hair', full && 'w-full')}>
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={cx(
            'flex-1 inline-flex items-center justify-center gap-1.5 h-7 px-2.5 rounded-md text-[12px] font-medium transition-colors whitespace-nowrap',
            value === o.value ? 'bg-[#2c2c33] text-white' : 'text-ink-400 hover:text-ink-100',
          )}
        >{o.icon}{o.label}</button>
      ))}
    </div>
  );
}

export function Slider({ label, value, min, max, step = 1, onChange, format }: {
  label?: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; format?: (v: number) => string;
}) {
  const p = ((value - min) / (max - min)) * 100;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-ink-400 text-[12px]">{label}</span>
        <span className="num text-[11.5px] text-ink-100">{format ? format(value) : value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} style={{ ['--p' as string]: `${p}%` }} onChange={(e) => onChange(parseFloat(e.target.value))} />
    </div>
  );
}

/** Yes and No side by side, as in the Visibility group of a 3D editor. */
export function Toggle({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <span className="inline-flex p-0.5 rounded-lg bg-[#121215] border hair">
      {[true, false].map((v) => (
        <button key={String(v)} onClick={() => onChange(v)} className={cx('h-6 w-10 rounded-md text-[11.5px] font-medium transition-colors',
          on === v ? (v ? 'bg-kiln-500 text-white' : 'bg-[#2c2c33] text-white') : 'text-ink-400 hover:text-ink-100')}>{v ? 'Yes' : 'No'}</button>
      ))}
    </span>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="num text-[10px] text-ink-300 bg-white/[.06] border border-white/[.1] rounded px-1.5 py-0.5">{children}</kbd>;
}

/** A flat square behind a solid icon. */
export function IconTile({ children, tone = 'kiln', size = 32 }: { children: ReactNode; tone?: 'kiln' | 'sky' | 'leaf' | 'plum' | 'sand' | 'ink'; size?: number }) {
  const tones: Record<string, string> = {
    kiln: 'text-kiln-300', sky: 'text-sky-300', leaf: 'text-emerald-300', plum: 'text-violet-300', sand: 'text-amber-200', ink: 'text-ink-300',
  };
  return (
    <span style={{ width: size, height: size }} className={cx('shrink-0 inline-grid place-items-center rounded-lg bg-[#26262c]', tones[tone])}>
      {children}
    </span>
  );
}
