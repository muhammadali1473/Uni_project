import { useEffect, useState } from 'react'
import { AnimatePresence, animate, motion } from 'framer-motion'
import { AlertTriangle, Inbox, Loader2, X } from 'lucide-react'

export const cx = (...a) => a.filter(Boolean).join(' ')
const EASE = [0.22, 1, 0.36, 1]

export function Spinner({ size = 16, className }) {
  return <Loader2 size={size} strokeWidth={1.6} className={cx('animate-spin', className)} />
}

/** Three softly pulsing lime dots, used while the assistant is working. */
export function Dots() {
  return (
    <span className="inline-flex items-center gap-1.5" aria-label="Working">
      {[0, 1, 2].map((i) => <span key={i} className="h-1.5 w-1.5 animate-dot rounded-full bg-brand-500" style={{ animationDelay: `${i * 0.18}s` }} />)}
    </span>
  )
}

export function Skeleton({ className }) {
  return <div className={cx('skeleton', className)} />
}

export function Card({ children, className, ...p }) {
  return <div className={cx('card', className)} {...p}>{children}</div>
}

/** Fade + rise on mount. `delay` staggers sibling blocks. */
export function Reveal({ children, delay = 0, className, as = 'div' }) {
  const M = motion[as]
  return (
    <M initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.55, delay, ease: EASE }} className={className}>
      {children}
    </M>
  )
}

export function PageHeader({ title, subtitle, actions }) {
  return (
    <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div>
        <motion.h1 initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease: EASE }}
          className="font-display text-4xl font-semibold md:text-5xl">{title}</motion.h1>
        <motion.span initial={{ width: 0 }} animate={{ width: 64 }} transition={{ duration: 0.9, delay: 0.25, ease: EASE }}
          className="mt-3 block h-px bg-gradient-to-r from-brand-500 to-transparent" />
        {subtitle && <p className="muted mt-3 text-sm">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function Button({ variant = 'ghost', loading, children, className, icon: Icon, ...p }) {
  return (
    <button className={cx(`btn-${variant}`, className)} disabled={loading || p.disabled} {...p}>
      {loading ? <Spinner /> : Icon ? <Icon size={16} strokeWidth={1.6} /> : null}
      <span className="relative">{children}</span>
    </button>
  )
}

export function Badge({ children, className }) {
  return <span className={cx('chip', 'bg-brand-500/12 text-brand-500', className)}>{children}</span>
}

export function Empty({ icon: Icon = Inbox, title, hint, children }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-14 text-center">
      <div className="mb-1 rounded-full border p-3 text-brand-500" style={{ borderColor: 'var(--line)' }}><Icon size={22} strokeWidth={1.4} /></div>
      <div className="font-display text-xl font-semibold">{title}</div>
      {hint && <div className="muted text-sm">{hint}</div>}
      {children}
    </div>
  )
}

export function ErrorNote({ children, onRetry }) {
  if (!children) return null
  return (
    <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-400">
      <AlertTriangle size={16} strokeWidth={1.6} className="mt-0.5 shrink-0" />
      <div className="flex-1 break-words">{children}</div>
      {onRetry && <button onClick={onRetry} className="underline">Retry</button>}
    </div>
  )
}

export function Note({ children, tone = 'info' }) {
  const t = tone === 'warn' ? 'border-brand-500/30 bg-brand-500/10 text-brand-500' : 'border-brand-500/25 bg-brand-500/8 text-brand-500'
  return <div className={cx('rounded-xl border px-3 py-2 text-sm', t)}>{children}</div>
}

export function CountUp({ value, duration = 1.1 }) {
  const [n, setN] = useState(0)
  useEffect(() => {
    const c = animate(0, Number(value) || 0, { duration, ease: EASE, onUpdate: (v) => setN(Math.round(v)) })
    return () => c.stop()
  }, [value, duration])
  return <>{n.toLocaleString()}</>
}

export function StatCard({ icon: Icon, label, value, sub, loading, delay = 0 }) {
  return (
    <motion.div initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay, ease: EASE }}
      className="card card-hover p-5">
      <div className="mb-4 flex items-center justify-between">
        <span className="label !mb-0">{label}</span>
        {Icon && <Icon size={16} strokeWidth={1.4} className="text-brand-500" />}
      </div>
      {loading ? <Skeleton className="h-9 w-24" /> : (
        <div className={cx('truncate font-display font-semibold leading-none', typeof value === 'number' ? 'text-4xl' : 'text-2xl')}>
          {typeof value === 'number' ? <CountUp value={value} /> : value}
        </div>
      )}
      {sub && <div className="muted mt-2 truncate text-xs">{sub}</div>}
    </motion.div>
  )
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="scroll-thin mb-5 flex gap-1 overflow-x-auto rounded-xl border p-1" style={{ borderColor: 'var(--line)' }}>
      {tabs.map((t) => (
        <button key={t.id} onClick={() => onChange(t.id)}
          className={cx('relative flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition', value === t.id ? 'text-[#142003]' : 'muted hover:text-current')}>
          {value === t.id && <motion.span layoutId={`tab-${tabs[0].id}`} className="lime-fill absolute inset-0 rounded-lg" />}
          <span className="relative flex items-center gap-1.5">{t.icon && <t.icon size={14} strokeWidth={1.6} />}{t.label}</span>
        </button>
      ))}
    </div>
  )
}

export function Drawer({ open, onClose, title, children, width = 'max-w-2xl' }) {
  useEffect(() => {
    const h = (e) => e.key === 'Escape' && onClose()
    if (open) window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [open, onClose])
  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
            exit={{ opacity: 0 }} onClick={onClose} />
          <motion.aside className={cx('fixed right-0 top-0 z-50 flex h-full w-full flex-col border-l', width)}
            style={{ borderColor: 'var(--line)', background: 'var(--surface)' }} initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }}
            transition={{ type: 'spring', damping: 32, stiffness: 280 }}>
            <div className="flex items-center justify-between border-b px-6 py-4" style={{ borderColor: 'var(--line)' }}>
              <h2 className="truncate font-display text-2xl font-semibold">{title}</h2>
              <button onClick={onClose} className="btn-ghost !p-1.5" aria-label="Close"><X size={16} strokeWidth={1.6} /></button>
            </div>
            <div className="scroll-thin flex-1 overflow-y-auto p-6">{children}</div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  )
}

export function Progress({ value, className }) {
  return (
    <div className={cx('h-1 w-full overflow-hidden rounded-full', className)} style={{ background: 'rgba(132,204,22,.16)' }}>
      <motion.div className="lime-fill h-full rounded-full" animate={{ width: `${value}%` }} transition={{ ease: EASE, duration: 0.5 }} />
    </div>
  )
}

export function Bar({ label, value, max = 1, right }) {
  const w = Math.max(0, Math.min(100, (value / (max || 1)) * 100))
  return (
    <div className="text-sm">
      <div className="mb-1 flex justify-between"><span className="truncate">{label}</span><span className="muted tabular-nums">{right ?? `${(value * 100).toFixed(0)}%`}</span></div>
      <div className="h-1 overflow-hidden rounded-full" style={{ background: 'rgba(132,204,22,.16)' }}>
        <motion.div className="lime-fill h-full rounded-full" initial={{ width: 0 }} animate={{ width: `${w}%` }} transition={{ duration: 0.8, ease: EASE }} />
      </div>
    </div>
  )
}

export function Base64Img({ b64, alt, className }) {
  if (!b64) return null
  return <img alt={alt} className={cx('w-full rounded-xl', className)} src={`data:image/png;base64,${b64}`} />
}

export function Select({ value, onChange, options, className, ...p }) {
  return (
    <select value={value ?? ''} onChange={(e) => onChange(e.target.value)} className={cx('input', className)} {...p}>
      {options.map((o) => (typeof o === 'string'
        ? <option key={o} value={o}>{o}</option>
        : <option key={o.value} value={o.value}>{o.label}</option>))}
    </select>
  )
}

/** Multi-select checklist. */
export function MultiPick({ items, value, onChange, empty = 'Nothing to pick' }) {
  const [q, setQ] = useState('')
  const shown = items.filter((i) => i.label.toLowerCase().includes(q.toLowerCase()))
  const toggle = (id) => onChange(value.includes(id) ? value.filter((x) => x !== id) : [...value, id])
  return (
    <div className="rounded-xl border p-2" style={{ borderColor: 'var(--line)' }}>
      {items.length > 6 && <input className="input mb-2 !py-1" placeholder="Filter" value={q} onChange={(e) => setQ(e.target.value)} />}
      <div className="scroll-thin max-h-44 space-y-1 overflow-y-auto">
        {shown.length === 0 && <div className="muted p-2 text-xs">{empty}</div>}
        {shown.map((i) => (
          <label key={i.id} className="flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1 text-sm hover:bg-brand-500/10">
            <input type="checkbox" checked={value.includes(i.id)} onChange={() => toggle(i.id)} />
            <span className="truncate">{i.label}</span>
          </label>
        ))}
      </div>
    </div>
  )
}
