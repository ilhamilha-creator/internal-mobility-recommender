import { useEffect, useState } from 'react'
import { api, Candidate } from '../api'
import { t } from '../i18n'
import { Badge, Button, Card, SectionTitle, Skeleton } from '../components/ui'

interface Props { onOpenProject?: (id: string) => void }

export default function Manager({ onOpenProject }: Props) {
  const [projects, setProjects] = useState<any[]>([])
  const [pid, setPid] = useState('')
  const [cands, setCands] = useState<Candidate[] | null>(null)
  const [title, setTitle] = useState('')
  const [segments, setSegments] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState<string[]>([])

  useEffect(() => {
    api.items('project').then(ps => { setProjects(ps); if (ps[0]) setPid(ps[0].id) }).catch(() => {})
    api.segments().then(setSegments).catch(() => {})
  }, [])
  useEffect(() => {
    if (!pid) return
    setLoading(true); setSelected([])
    api.items('project').then(ps => setTitle(ps.find(p => p.id === pid)?.title ?? pid))
    api.match(pid, 20).then(r => setCands(r.candidates)).catch(() => setCands([])).finally(() => setLoading(false))
  }, [pid])

  const almostReady = cands?.filter(c => c.coverage >= 0.5 && c.coverage < 0.95) ?? []

  function toggleSelect(uid: string) {
    setSelected(s => s.includes(uid) ? s.filter(x => x !== uid)
      : s.length < 3 ? [...s, uid] : s)
  }

  function exportCsv() {
    if (!cands?.length) return
    const head = 'rank,user_id,name,site,coverage,score\n'
    const rows = cands.map((c, i) =>
      [i + 1, c.user_id, `"${c.name}"`, c.site, c.coverage.toFixed(3), c.score.toFixed(4)].join(','))
    const blob = new Blob([head + rows.join('\n')], { type: 'text/csv' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob); a.download = `candidats_${pid}.csv`; a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
      <div className="xl:col-span-2 space-y-5">
        <Card>
          <SectionTitle right={cands?.length ? <Button variant="ghost" onClick={exportCsv}>{t('exportCsv')}</Button> : undefined}>
            {t('matchProject')}
          </SectionTitle>
          <select value={pid} onChange={e => setPid(e.target.value)}
            className="w-full mb-4 bg-ink-800 border border-ink-700 rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/50"
            aria-label={t('matchProject')}>
            {projects.map(p => <option key={p.id} value={p.id}>{p.title} {p.is_tremplin ? '· tremplin' : ''}</option>)}
          </select>
          {title && onOpenProject && (
            <button onClick={() => onOpenProject(pid)} className="text-xs text-primary-soft hover:underline mb-3">
              {title} → {t('detail')}
            </button>
          )}
          {loading && <div className="space-y-2">{[...Array(6)].map((_, i) => <Skeleton key={i} className="h-12" />)}</div>}
          {!loading && cands && (
            <>
              <p className="text-xs text-text-secondary mb-2">{t('selectToCompare')}</p>
              <table className="w-full text-sm">
                <thead><tr className="text-left text-text-secondary text-xs uppercase">
                  <th className="py-2 w-8"></th><th>#</th><th>Collaborateur</th><th>Site</th>
                  <th className="text-right">{t('coverageShort')}</th><th className="text-right">{t('score')}</th>
                </tr></thead>
                <tbody>
                  {cands.map((c, i) => (
                    <tr key={c.user_id} className={`border-t border-ink-700/50 ${selected.includes(c.user_id) ? 'bg-primary/10' : ''}`}>
                      <td className="py-2">
                        <input type="checkbox" checked={selected.includes(c.user_id)}
                          onChange={() => toggleSelect(c.user_id)} aria-label={`select ${c.name}`}
                          className="accent-primary" />
                      </td>
                      <td className="font-mono text-text-secondary">{i + 1}</td>
                      <td>{c.name} <span className="font-mono text-xs text-text-secondary">{c.user_id}</span></td>
                      <td><Badge tone="muted">{c.site}</Badge></td>
                      <td className="text-right font-mono">{(c.coverage * 100).toFixed(0)}%</td>
                      <td className="text-right font-mono text-primary">{c.score.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </Card>

        {selected.length >= 2 && (
          <Card>
            <SectionTitle>{t('compareTitle')} — {selected.length}/3</SectionTitle>
            <CandidateCompare userIds={selected} projectId={pid} />
          </Card>
        )}

        <Card>
          <SectionTitle>{t('almostReady')}</SectionTitle>
          <div className="space-y-2">
            {almostReady.map(c => (
              <AlmostReadyCard key={c.user_id} cand={c} projectId={pid} />
            ))}
            {!almostReady.length && !loading && <span className="text-text-secondary text-sm">—</span>}
          </div>
        </Card>
      </div>

      <div className="space-y-5">
        <Card>
          <SectionTitle>{t('equity')}</SectionTitle>
          {segments ? (
            <div className="space-y-4 text-sm">
              {(['by_site', 'by_seniority', 'by_gender'] as const).map(group => (
                <div key={group}>
                  <div className="text-xs uppercase text-text-secondary mb-1">{({by_site:t('segSite'),by_seniority:t('segSeniority'),by_gender:t('segGender')} as any)[group]}</div>
                  {Object.entries(segments[group]).map(([k, v]: any) => (
                    <div key={k} className="flex justify-between py-1 border-b border-ink-700/40">
                      <span>{k}</span>
                      <span className="font-mono text-text-secondary">
                        n={v.n} · {(v.success_rate * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ) : <Skeleton className="h-40" />}
        </Card>
        <Card>
          <SectionTitle>{t('simulate')}</SectionTitle>
          {pid && cands?.[0] && (
            <Simulate userId={cands[0].user_id} projectId={pid} />
          )}
        </Card>
      </div>
    </div>
  )
}

/** Side-by-side comparison of up to 3 candidates for the selected project. */
function CandidateCompare({ userIds, projectId }: { userIds: string[]; projectId: string }) {
  const [sims, setSims] = useState<Record<string, any> | null>(null)
  useEffect(() => {
    setSims(null)
    Promise.all(userIds.map(u => api.simulate(u, projectId).then(r => [u, r] as const).catch(() => [u, null] as const)))
      .then(entries => setSims(Object.fromEntries(entries)))
  }, [userIds.join(','), projectId])

  if (!sims) return <Skeleton className="h-48" />
  const allGaps = new Map<string, any[]>()
  userIds.forEach(u => (sims[u]?.missing_competences ?? []).forEach((g: any) => {
    if (!allGaps.has(g.id)) allGaps.set(g.id, [])
    allGaps.get(g.id)!.push({ u, ...g })
  }))
  const gapRows = [...allGaps.entries()].slice(0, 10)

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-text-secondary text-xs uppercase">
            <th className="py-2">{t('missingSkills')}</th>
            {userIds.map(u => <th key={u} className="text-right font-mono">{u}</th>)}
          </tr>
        </thead>
        <tbody>
          <tr className="border-t border-ink-700/50">
            <td className="py-2 text-text-secondary">{t('coverageShort')}</td>
            {userIds.map(u => {
              const cov = sims[u]?.coverage
              return <td key={u} className="text-right font-mono">{cov != null ? `${(cov * 100).toFixed(0)}%` : '—'}</td>
            })}
          </tr>
          {(['p_application', 'p_completion', 'p_success'] as const).map(k => (
            <tr key={k} className="border-t border-ink-700/50">
              <td className="py-2 text-text-secondary">{{p_application:t('pApp'),p_completion:t('pComp'),p_success:t('pSuc')}[k]}</td>
              {userIds.map(u => (
                <td key={u} className="text-right font-mono">
                  {sims[u]?.[k] != null ? `${(sims[u][k] * 100).toFixed(0)}%` : '—'}
                </td>
              ))}
            </tr>
          ))}
          {gapRows.map(([cid, entries]) => (
            <tr key={cid} className="border-t border-ink-700/40">
              <td className="py-1.5 text-xs">{entries[0].name}</td>
              {userIds.map(u => {
                const g = entries.find(e => e.u === u)
                return (
                  <td key={u} className="text-right font-mono text-xs">
                    {g ? <span className="text-opportunity">{g.have}→{g.need}</span> : <span className="text-success">✓</span>}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function AlmostReadyCard({ cand, projectId }: { cand: Candidate; projectId: string }) {
  const [open, setOpen] = useState(false)
  const [path, setPath] = useState<any[] | null>(null)
  const gap = Math.round((1 - cand.coverage) * 100)

  function toggle() {
    const next = !open
    setOpen(next)
    if (next && path === null) {
      api.learningPath(cand.user_id, projectId)
        .then(r => setPath(r.path)).catch(() => setPath([]))
    }
  }

  return (
    <div className="rounded-xl border border-ink-700/60 p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="text-sm">
          <span className="font-medium">{cand.name}</span>
          <span className="text-text-secondary text-xs ml-2 font-mono">{cand.user_id}</span>
        </div>
        <div className="flex items-center gap-2">
          <Badge tone="progress">{(cand.coverage * 100).toFixed(0)}%</Badge>
          <Button variant="ghost" onClick={toggle} ariaLabel={t('viewPath')}>
            {t('viewPath')}
          </Button>
        </div>
      </div>
      <div className="text-xs text-text-secondary mt-1">
        {gap}% {t('gapToTarget')} · score {cand.score.toFixed(3)}
      </div>
      {open && (
        <ol className="mt-3 space-y-1.5 border-t border-ink-700/50 pt-3">
          {path === null && <Skeleton className="h-16" />}
          {path?.length === 0 && <li className="text-xs text-text-secondary">{t('noGap')}</li>}
          {path?.map((s: any) => (
            <li key={s.step} className="flex gap-2 text-xs">
              <span className="font-mono text-progress">{s.step}.</span>
              <span>{s.title} <span className="text-text-secondary">({s.duration_h}h)</span></span>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

function Simulate({ userId, projectId }: { userId: string; projectId: string }) {
  const [res, setRes] = useState<any>(null)
  useEffect(() => { api.simulate(userId, projectId).then(setRes).catch(() => {}) }, [userId, projectId])
  if (!res) return <Skeleton className="h-24" />
  return (
    <div className="space-y-2 text-sm">
      <Prob label={t('pApp')} v={res.p_application} />
      <Prob label={t('pComp')} v={res.p_completion} />
      <Prob label={t('pSuc')} v={res.p_success} />
      <div className="text-xs text-text-secondary pt-1">{t('coverageShort')} : {(res.coverage * 100).toFixed(0)}%</div>
    </div>
  )
}
function Prob({ label, v }: { label: string; v: number | null }) {
  return (
    <div>
      <div className="flex justify-between text-xs mb-1"><span>{label}</span>
        <span className="font-mono">{v == null ? '—' : (v * 100).toFixed(1) + '%'}</span></div>
      <div className="h-2 bg-ink-700 rounded-full overflow-hidden">
        <div className="h-full bg-primary rounded-full" style={{ width: `${(v ?? 0) * 100}%` }} />
      </div>
    </div>
  )
}
