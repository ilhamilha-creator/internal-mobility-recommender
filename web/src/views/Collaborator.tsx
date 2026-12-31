import { memo, useEffect, useMemo, useState } from 'react'
import { api, RecItem, User, Claim } from '../api'
import { t, tb } from '../i18n'
import { Badge, Button, Card, chartTheme, FadeIn, matchPct, ScoreBadge, SectionTitle, Skeleton, toast } from '../components/ui'
import {
  Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer,
} from 'recharts'

const EVENT_TONE: Record<string, string> = {
  view: 'muted', click: 'primary', application: 'opportunity',
  formation_completion: 'progress', assignment_success: 'success',
  assignment_partial: 'opportunity', assignment_failure: 'danger',
}

interface Props { onOpenProject?: (id: string) => void }

export default function Collaborator({ onOpenProject }: Props) {
  const [users, setUsers] = useState<User[]>([])
  const [uid, setUid] = useState('')
  const [recs, setRecs] = useState<RecItem[] | null>(null)
  const [latency, setLatency] = useState(0)
  const [profile, setProfile] = useState<any>(null)
  const [timeline, setTimeline] = useState<any[]>([])
  const [explain, setExplain] = useState<{ item: RecItem; data: any } | null>(null)
  const [path, setPath] = useState<any[] | null>(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState(false)
  const [fb, setFb] = useState<Record<string, string>>({})
  const [actions, setActions] = useState<any[]>([])
  // filters
  const [typeFilter, setTypeFilter] = useState<'all' | 'project' | 'formation'>('all')
  const [minMatch, setMinMatch] = useState(0)
  const [hideProcessed, setHideProcessed] = useState(false)

  useEffect(() => {
    api.users().then(us => {
      setUsers(us)
      // prefetch recommendations for the first users → perceived instant load
      us.slice(0, 15).forEach(u => api.recommend(u.id, 10).catch(() => {}))
    }).catch(() => {})
  }, [])

  function load(uid_: string) {
    setLoading(true); setExplain(null); setActions([]); setErr(false)
    Promise.all([api.recommend(uid_, 10), api.user(uid_), api.timeline(uid_, 25),
                 api.learningPath(uid_), api.userActions(uid_)])
      .then(([r, p, tl, lp, ac]) => { setRecs(r.items); setLatency(r.latency_ms); setProfile(p); setTimeline(tl); setPath(lp.path); setActions(ac) })
      .catch(() => { setRecs([]); setErr(true) })
      .finally(() => setLoading(false))
  }
  useEffect(() => { if (uid) load(uid) }, [uid])

  const radarData = useMemo(() => {
    if (!profile?.skills) return []
    return Object.entries(profile.skills as Record<string, number>)
      .slice(0, 12)
      .map(([k, v]) => ({ comp: k.split('.').pop()!.slice(0, 14), level: (v as number) * 20 }))
  }, [profile])

  const processedIds = useMemo(() => new Set(actions.map(a => a.item_id)), [actions])
  const filtered = useMemo(() => {
    if (!recs) return []
    return recs.filter(it =>
      (typeFilter === 'all' || it.type === typeFilter) &&
      matchPct(it.score) >= minMatch &&
      (!hideProcessed || (!processedIds.has(it.item_id) && fb[it.item_id] !== 'dismissed'))
    )
  }, [recs, typeFilter, minMatch, hideProcessed, processedIds, fb])

  async function openExplain(item: RecItem) {
    const data = await api.explain(uid, item.item_id)
    setExplain({ item, data })
  }

  function doAction(item: RecItem, action: 'apply' | 'save' | 'dismiss') {
    api.action(uid, item.item_id, action)
    setFb(f => ({ ...f, [item.item_id]: action }))
    if (action === 'apply') toast(t('applied'))
    if (action === 'save') toast(t('saved'))
    api.userActions(uid).then(setActions).catch(() => {})
  }

  const ct = chartTheme()

  return (
    <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
      <div className="xl:col-span-2 space-y-5">
        <Card>
          <SectionTitle>{t('recommendations')}
            <span className="text-xs font-mono text-text-secondary">{latency} ms</span>
          </SectionTitle>
          <select value={uid} onChange={e => setUid(e.target.value)}
            className="w-full mb-3 bg-ink-800 border border-ink-700 rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/50"
            aria-label={t('selectUser')}>
            <option value="">{t('selectUser')}</option>
            {users.map(u => <option key={u.id} value={u.id}>{u.name} — {u.site}</option>)}
          </select>
          {uid && (
            <div className="flex flex-wrap items-center gap-3 mb-4 text-xs">
              <label className="flex items-center gap-1.5 text-text-secondary">
                {t('filterType')}
                <select value={typeFilter} onChange={e => setTypeFilter(e.target.value as any)}
                  className="bg-ink-800 border border-ink-700 rounded-lg px-2 py-1 text-xs">
                  <option value="all">{t('all')}</option>
                  <option value="project">projet</option>
                  <option value="formation">formation</option>
                </select>
              </label>
              <label className="flex items-center gap-1.5 text-text-secondary">
                {t('minMatch')}
                <select value={minMatch} onChange={e => setMinMatch(Number(e.target.value))}
                  className="bg-ink-800 border border-ink-700 rounded-lg px-2 py-1 text-xs">
                  {[0, 70, 85].map(v => <option key={v} value={v}>{v}%</option>)}
                </select>
              </label>
              <label className="flex items-center gap-1.5 text-text-secondary cursor-pointer">
                <input type="checkbox" checked={hideProcessed} onChange={e => setHideProcessed(e.target.checked)}
                  className="accent-primary" />
                {t('hideProcessed')}
              </label>
            </div>
          )}
          {loading && <div className="space-y-3">{[...Array(5)].map((_, i) => <Skeleton key={i} className="h-20" />)}</div>}
          {!loading && err && (
            <div className="text-center py-6">
              <p className="text-danger text-sm mb-3">{t('apiDown')}</p>
              <Button variant="ghost" onClick={() => load(uid)}>{t('retry')}</Button>
            </div>
          )}
          {!loading && !err && recs && filtered.length === 0 && uid && (
            <p className="text-text-secondary text-sm">{recs.length ? t('emptyFiltered') : t('noApplications')}</p>
          )}
          <div className="space-y-3">
            {filtered.map((it, i) => (
              <RecCard key={it.item_id} item={it} index={i}
                action={fb[it.item_id]}
                onOpen={() => openExplain(it)}
                onDetail={onOpenProject ? () => onOpenProject(it.item_id) : undefined}
                onAction={a => doAction(it, a)} />
            ))}
          </div>
        </Card>

        {explain && (
          <Card>
            <SectionTitle>{t('why')} — {explain.item.title}</SectionTitle>
            {explain.data.refused ? (
              <p className="text-danger text-sm">{t('noExplanation')}</p>
            ) : (
              <ul className="space-y-2">
                {explain.data.claims.map((c: Claim, i: number) => (
                  <li key={i} className="text-sm flex gap-2">
                    <span className="text-progress mt-1">•</span>
                    <div>
                      <span>{c.text}</span>
                      <div className="font-mono text-[10px] text-text-secondary mt-0.5">
                        {c.citations.map(([s, id, f]) => `${s}:${id}.${f}`).join(' · ')}
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        )}
      </div>

      <div className="space-y-5">
        <Card>
          <SectionTitle>{t('myApplications')}</SectionTitle>
          {actions.length === 0 ? (
            <p className="text-sm text-text-secondary">{t('noApplications')}</p>
          ) : (
            <ul className="space-y-1.5 text-sm">
              {actions.map((a, i) => (
                <li key={i}>
                  <button onClick={() => onOpenProject?.(a.item_id)}
                    className="w-full flex items-center justify-between gap-2 text-left hover:text-primary-soft">
                    <span className="truncate">{a.title}</span>
                    <Badge tone={a.action === 'applied' ? 'success' : 'muted'}>
                      {a.action === 'applied' ? t('applied') : t('saved')}
                    </Badge>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card>
          <SectionTitle>{t('radar')}</SectionTitle>
          {radarData.length ? (
            <ResponsiveContainer width="100%" height={260}>
              <RadarChart data={radarData}>
                <PolarGrid stroke={ct.grid} />
                <PolarAngleAxis dataKey="comp" tick={{ fill: ct.axis, fontSize: 10 }} />
                <PolarRadiusAxis tick={false} axisLine={false} />
                <Radar dataKey="level" stroke="#22D3C5" fill="#22D3C5" fillOpacity={0.35} />
              </RadarChart>
            </ResponsiveContainer>
          ) : <Skeleton className="h-52" />}
        </Card>
        <Card>
          <SectionTitle>{t('skillPath')}</SectionTitle>
          {path === null ? <Skeleton className="h-32" /> : path.length === 0 ? (
            <p className="text-sm text-text-secondary">{t('noGap')}</p>
          ) : (
            <ol className="space-y-2">
              {path.map((s: any) => (
                <li key={s.step} className="flex items-start gap-3 text-sm">
                  <span className="font-mono text-progress text-xs mt-0.5">{s.step}.</span>
                  <div>
                    <div>{s.title} <span className="text-text-secondary text-xs">({s.duration_h}h, niv. {s.level})</span></div>
                    <div className="text-xs text-text-secondary">
                      {s.competence_name} : {s.gap}
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </Card>
        <Card>
          <SectionTitle>{t('recentPath')}</SectionTitle>
          <ol className="space-y-2 max-h-80 overflow-auto">
            {timeline.map((ev, i) => (
              <li key={i} className="flex items-center gap-2 text-sm">
                <Badge tone={EVENT_TONE[ev.event] as any}>{ev.event.replace('assignment_', '')}</Badge>
                <span className="truncate text-text-secondary">{ev.title}</span>
              </li>
            ))}
            {!timeline.length && <Skeleton className="h-4" />}
          </ol>
        </Card>
      </div>
    </div>
  )
}

const RecCard = memo(function RecCard({ item, index, action, onOpen, onDetail, onAction }: {
  item: RecItem; index: number; action?: string
  onOpen: () => void; onDetail?: () => void
  onAction: (a: 'apply' | 'save' | 'dismiss') => void
}) {
  return (
    <FadeIn delay={index * 0.04}>
      <div role="button" tabIndex={0}
        onClick={onOpen}
        onKeyDown={e => e.key === 'Enter' && onOpen()}
        className="w-full text-left card !p-4 hover:border-primary/50 transition-colors cursor-pointer focus:outline-none focus:ring-2 focus:ring-primary/50">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="font-mono text-xs text-text-secondary">{item.item_id}</span>
              {item.badges.map(b => <Badge key={b} tone={b === 'tremplin' ? 'opportunity' : b === 'presque pret' ? 'progress' : 'muted'}>{tb(b as any)}</Badge>)}
            </div>
            <button onClick={e => { e.stopPropagation(); onDetail?.() }}
              className="font-medium mt-1 hover:text-primary-soft text-left">
              {item.title}
            </button>
            <div className="text-xs text-text-secondary mt-1">
              {t('coverage')} : {(item.coverage * 100).toFixed(0)}%
            </div>
          </div>
          <div className="flex flex-col items-end gap-1.5 shrink-0">
            <ScoreBadge score={item.score} />
            <span className="flex gap-1">
              {action === 'applied' ? (
                <Badge tone="success">{t('applied')}</Badge>
              ) : (
                <Button variant="primary" ariaLabel={t('apply')}
                  onClick={e => { e?.stopPropagation(); onAction('apply') }}>{t('apply')}</Button>
              )}
              {action !== 'saved' && action !== 'applied' && (
                <Button variant="ghost" ariaLabel={t('save')}
                  onClick={e => { e?.stopPropagation(); onAction('save') }}>{t('save')}</Button>
              )}
              <Button variant="danger" ariaLabel="dismiss"
                onClick={e => { e?.stopPropagation(); onAction('dismiss') }}>✕</Button>
            </span>
          </div>
        </div>
      </div>
    </FadeIn>
  )
})
