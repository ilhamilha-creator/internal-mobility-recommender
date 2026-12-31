import { ReactNode, useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { t } from '../i18n'

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`card ${className}`}>{children}</div>
}

export function Badge({ children, tone = 'primary' }: { children: ReactNode; tone?: 'primary' | 'progress' | 'opportunity' | 'success' | 'danger' | 'muted' }) {
  const tones: Record<string, string> = {
    primary: 'bg-primary/15 text-primary-soft border-primary/30',
    progress: 'bg-progress/15 text-progress border-progress/30',
    opportunity: 'bg-opportunity/15 text-opportunity border-opportunity/30',
    success: 'bg-success/15 text-success border-success/30',
    danger: 'bg-danger/15 text-danger border-danger/30',
    muted: 'bg-ink-700/40 text-text-secondary border-ink-700',
  }
  return <span className={`inline-flex items-center px-2 py-0.5 rounded-md border text-[11px] font-medium ${tones[tone]}`}>{children}</span>
}

export function Skeleton({ className = 'h-4 w-full' }: { className?: string }) {
  return <div className={`skeleton ${className}`} />
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="flex items-center justify-between mb-3">
      <h3 className="text-sm font-semibold uppercase tracking-wider text-text-secondary">{children}</h3>
      {right}
    </div>
  )
}

export function FadeIn({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay }}>
      {children}
    </motion.div>
  )
}

export function Button({ children, onClick, variant = 'ghost', disabled, className = '', ariaLabel }: {
  children: ReactNode; onClick?: (e?: React.MouseEvent) => void;
  variant?: 'primary' | 'ghost' | 'success' | 'danger';
  disabled?: boolean; className?: string; ariaLabel?: string
}) {
  const variants: Record<string, string> = {
    primary: 'bg-primary text-white hover:bg-primary-soft border border-primary/60',
    ghost: 'border border-ink-700 text-text-primary hover:bg-ink-800',
    success: 'border border-success/60 text-success hover:bg-success/10',
    danger: 'border border-danger/60 text-danger hover:bg-danger/10',
  }
  return (
    <button onClick={onClick} disabled={disabled} aria-label={ariaLabel}
      className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-primary/50 ${variants[variant]} ${className}`}>
      {children}
    </button>
  )
}

/** Human-readable match percentage derived from the ensemble score.
 *  sigmoid(score/1.5): ~88 % for top recs, ~50 % for neutral — a *relative*
 *  pertinence signal, not a calibrated probability (those come from DCN). */
export function matchPct(score: number): number {
  return Math.round(100 / (1 + Math.exp(-score / 1.5)))
}

export function ScoreBadge({ score }: { score: number }) {
  const pct = matchPct(score)
  const tone = pct >= 85 ? 'success' : pct >= 70 ? 'progress' : pct >= 55 ? 'opportunity' : 'muted'
  const label = pct >= 85 ? t('matchHigh') : pct >= 70 ? t('matchGood') : t('matchMid')
  return (
    <span className="inline-flex items-center gap-1.5" title={`score ${score.toFixed(3)}`}>
      <span className="font-mono text-sm font-semibold">{pct}%</span>
      <Badge tone={tone as any}>{label}</Badge>
    </span>
  )
}

/* ---------- Toasts ---------- */

type ToastMsg = { id: number; text: string; kind: 'success' | 'info' | 'danger' }
let _toastId = 0
const toastListeners = new Set<(t: ToastMsg) => void>()

export function toast(text: string, kind: ToastMsg['kind'] = 'success') {
  const msg = { id: ++_toastId, text, kind }
  toastListeners.forEach(fn => fn(msg))
}

export function ToastHost() {
  const [items, setItems] = useState<ToastMsg[]>([])
  useEffect(() => {
    const fn = (m: ToastMsg) => {
      setItems(s => [...s, m])
      setTimeout(() => setItems(s => s.filter(x => x.id !== m.id)), 3200)
    }
    toastListeners.add(fn)
    return () => { toastListeners.delete(fn) }
  }, [])
  return (
    <div className="fixed bottom-4 right-4 z-50 space-y-2" role="status" aria-live="polite">
      <AnimatePresence>
        {items.map(m => (
          <motion.div key={m.id}
            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            className={`px-4 py-2 rounded-xl text-sm shadow-lg border ${
              m.kind === 'success' ? 'bg-success/15 border-success/50 text-success' :
              m.kind === 'danger' ? 'bg-danger/15 border-danger/50 text-danger' :
              'bg-ink-800 border-ink-600 text-text-primary'}`}>
            {m.text}
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  )
}

/* ---------- Chart theme (dark/light aware) ---------- */

/** Colors for recharts that follow the .light/.dark class on <html>. */
export function chartTheme() {
  const light = typeof document !== 'undefined' &&
    document.documentElement.classList.contains('light')
  return light
    ? { grid: '#E2E8F0', axis: '#64748B', tooltipBg: '#FFFFFF', tooltipBorder: '#E2E8F0', cursor: '#CBD5E1' }
    : { grid: '#24304A', axis: '#94A3B8', tooltipBg: '#121A2B', tooltipBorder: '#24304A', cursor: '#334155' }
}
