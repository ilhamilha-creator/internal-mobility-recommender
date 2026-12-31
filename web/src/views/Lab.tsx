import { useEffect, useState } from 'react'
import { api } from '../api'
import { t } from '../i18n'
import { Badge, Card, chartTheme, SectionTitle, Skeleton } from '../components/ui'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
  LineChart, Line, Legend,
} from 'recharts'

const STAGE_LABELS: Record<string, string> = {
  popularity: 'Popularité', content: '+Content', als: '+ALS',
  retrieval: '+Retrieval (LG+TT)', sasrec: '+SASRec', dcn: '+DCN-v2',
  linucb: '+LinUCB', rerank: '+Re-ranking',
}

export default function Lab() {
  const [evalRes, setEvalRes] = useState<any>(null)
  const [ope, setOpe] = useState<any>(null)
  const [graph, setGraph] = useState<any>(null)
  const [drift, setDrift] = useState<any>(null)
  const [fb, setFb] = useState<any>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.labModels().then(setEvalRes).catch(() => setErr('eval'))
    api.labOpe().then(setOpe).catch(() => {})
    api.labGraph().then(setGraph).catch(() => {})
    api.labDrift().then(setDrift).catch(() => {})
    api.labFeedback().then(setFb).catch(() => {})
  }, [])

  const ct = chartTheme()
  const stages = evalRes ? Object.entries(evalRes.stages).map(([k, v]: any) => ({
    stage: STAGE_LABELS[k] ?? k, ndcg: v['ndcg@10'], recall: v['recall@10'],
    ci: v['ndcg@10_ci'], coverage: v['coverage@10'], gini: v['gini_recs'],
  })) : []

  const ks = evalRes ? [5, 10, 20] : []
  const curveData = evalRes && stages.length ? ks.map(k => {
    const row: any = { k }
    for (const [name, v] of Object.entries(evalRes.stages)) {
      row[STAGE_LABELS[name] ?? name] = (v as any)[`ndcg@${k}`]
    }
    return row
  }) : []

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
      <Card className="xl:col-span-2">
        <SectionTitle>{t('ablation')} — NDCG@10 par étape (IC 95 % bootstrap)</SectionTitle>
        {err === 'eval' ? <Skeleton className="h-64" /> : !stages.length ? <Skeleton className="h-64" /> : (
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={stages}>
              <CartesianGrid stroke={ct.grid} strokeDasharray="3 3" />
              <XAxis dataKey="stage" tick={{ fill: ct.axis, fontSize: 11 }} />
              <YAxis tick={{ fill: ct.axis, fontSize: 11 }} domain={[0, 0.6]} />
              <Tooltip contentStyle={{ background: ct.tooltipBg, border: `1px solid ${ct.tooltipBorder}`, borderRadius: 12 }} />
              <Bar dataKey="ndcg" fill="#5B6CFF" radius={[6, 6, 0, 0]} name="NDCG@10" />
            </BarChart>
          </ResponsiveContainer>
        )}
      </Card>

      <Card>
        <SectionTitle>{t('labModels')} — NDCG@K</SectionTitle>
        {curveData.length ? (
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={curveData}>
              <CartesianGrid stroke={ct.grid} strokeDasharray="3 3" />
              <XAxis dataKey="k" tick={{ fill: ct.axis }} />
              <YAxis tick={{ fill: ct.axis }} domain={[0, 0.6]} />
              <Tooltip contentStyle={{ background: ct.tooltipBg, border: `1px solid ${ct.tooltipBorder}`, borderRadius: 12 }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {Object.keys(curveData[0]).filter(k => k !== 'k').slice(0, 5).map((s, i) => (
                <Line key={s} dataKey={s} stroke={['#5B6CFF', '#22D3C5', '#FFB547', '#34D399', '#F87171'][i % 5]} dot={false} strokeWidth={2} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        ) : <Skeleton className="h-60" />}
      </Card>

      <Card>
        <SectionTitle>{t('ope')}</SectionTitle>
        {ope ? (
          <table className="w-full text-sm">
            <thead><tr className="text-left text-text-secondary text-xs uppercase">
              <th className="py-2">Politique</th><th className="text-right">IPS-SN</th><th className="text-right">DR</th>
            </tr></thead>
            <tbody>
              <tr className="border-t border-ink-700/50"><td className="py-2">Logging (sur-policy)</td>
                <td colSpan={2} className="text-right font-mono">{ope.on_policy_logging?.toFixed(4)}</td></tr>
              {Object.entries(ope.policies as any).map(([k, v]: any) => (
                <tr key={k} className="border-t border-ink-700/50">
                  <td className="py-2 font-mono text-xs">{k}</td>
                  <td className="text-right font-mono">{v.ips_sn?.toFixed(4)}</td>
                  <td className="text-right font-mono">{v.dr?.toFixed(4) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <Skeleton className="h-40" />}
      </Card>

      <Card className="xl:col-span-2">
        <SectionTitle>{t('graph')} — {graph ? `${graph.nodes.length} nœuds · ${graph.edges.length} arêtes` : ''}</SectionTitle>
        {graph ? <CompetenceGraph graph={graph} /> : <Skeleton className="h-72" />}
      </Card>

      <Card>
        <SectionTitle>{t('driftTitle')} — val</SectionTitle>
        {drift ? (
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <span className={`px-2 py-0.5 rounded-full text-xs font-medium ${drift.status === 'alert' ? 'bg-danger/15 text-danger' : drift.status === 'warn' ? 'bg-opportunity/15 text-opportunity' : 'bg-success/15 text-success'}`}>
                {drift.status.toUpperCase()} — max PSI {drift.worst_psi}
              </span>
            </div>
            <ul className="text-xs font-mono text-text-secondary space-y-1">
              {Object.entries(drift.metrics).map(([k, v]) => (
                <li key={k} className="flex justify-between">
                  <span>{k}</span><span className={Number(v) >= 0.25 ? 'text-danger' : Number(v) >= 0.1 ? 'text-opportunity' : 'text-success'}>{Number(v).toFixed(4)}</span>
                </li>
              ))}
            </ul>
            <p className="text-[11px] text-text-secondary">{t('driftNote')} — en prod ce signal déclenche une revue de retrain.</p>
          </div>
        ) : <Skeleton className="h-32" />}
      </Card>

      <Card>
        <SectionTitle>{t('feedbackTitle')}</SectionTitle>
        {fb ? (
          <div className="space-y-2 text-sm">
            {Object.keys(fb.counts).length === 0 && <p className="text-text-secondary text-xs">{t('noFeedback')}</p>}
            <ul className="font-mono text-xs text-text-secondary space-y-1">
              {Object.entries(fb.counts).map(([k, v]) => <li key={k} className="flex justify-between"><span>{k}</span><span>{String(v)}</span></li>)}
            </ul>
            {fb.recent?.length > 0 && (
              <div className="pt-2 border-t border-ink-700">
                <div className="text-[11px] text-text-secondary mb-1">{t('lastSignals')}</div>
                <ul className="text-xs space-y-1">
                  {fb.recent.slice(0, 5).map((r: any, i: number) => (
                    <li key={i} className="flex justify-between font-mono">
                      <span>{r.user_id} → {r.item_id}</span><Badge tone={r.label === 'relevant' ? 'success' : r.label === 'not_relevant' ? 'danger' : 'muted'}>{r.label}</Badge>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        ) : <Skeleton className="h-32" />}
      </Card>
    </div>
  )
}

function CompetenceGraph({ graph }: { graph: any }) {
  // Force-directed layout (custom, no dep): repulsion + edge springs + centering.
  const [pos, setPos] = useState<Record<string, { x: number; y: number }>>({})
  const [hover, setHover] = useState<string | null>(null)
  const [view, setView] = useState<'graph' | 'list'>('graph')
  const W = 800, H = 440, CX = W / 2, CY = H / 2

  useEffect(() => {
    const nodes = graph.nodes.map((n: any, i: number) => ({
      ...n, x: CX + Math.cos(i) * 60, y: CY + Math.sin(i * 2.3) * 60, vx: 0, vy: 0,
    }))
    const idx = Object.fromEntries(nodes.map((n: any) => [n.id, n]))
    const edges = graph.edges.filter((e: any) => idx[e.source] && idx[e.target])
    let raf: number
    const tick = () => {
      // repulsion O(n²) — n≤400 OK
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          const a = nodes[i], b = nodes[j]
          let dx = a.x - b.x, dy = a.y - b.y
          const d2 = dx * dx + dy * dy + 1
          const f = 900 / d2
          const d = Math.sqrt(d2)
          dx /= d; dy /= d
          a.vx += dx * f; a.vy += dy * f
          b.vx -= dx * f; b.vy -= dy * f
        }
      }
      for (const e of edges) {
        const a = idx[e.source], b = idx[e.target]
        const dx = b.x - a.x, dy = b.y - a.y
        const d = Math.sqrt(dx * dx + dy * dy) + 1e-3
        const f = (d - 55) * 0.02 * (0.5 + e.strength)
        const ux = dx / d, uy = dy / d
        a.vx += ux * f; a.vy += uy * f
        b.vx -= ux * f; b.vy -= uy * f
      }
      for (const n of nodes) {
        n.vx += (CX - n.x) * 0.002; n.vy += (CY - n.y) * 0.002
        n.vx *= 0.85; n.vy *= 0.85
        n.x += n.vx; n.y += n.vy
        n.x = Math.max(15, Math.min(W - 15, n.x)); n.y = Math.max(15, Math.min(H - 15, n.y))
      }
      setPos(Object.fromEntries(nodes.map((n: any) => [n.id, { x: n.x, y: n.y }])))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [graph])

  const colors = ['#5B6CFF', '#22D3C5', '#FFB547', '#34D399', '#F87171']
  const edgeCount: Record<string, number> = {}
  for (const n of graph.nodes) edgeCount[n.id] = 0
  for (const e of graph.edges) if (pos[e.source] && pos[e.target]) edgeCount[e.source] = (edgeCount[e.source] || 0) + 1

  const labelOf = (id: string) => graph.nodes.find((n: any) => n.id === id)?.label ?? id
  const adj: Record<string, { rel: string; other: string }[]> = {}
  for (const e of graph.edges) {
    for (const [from, to] of [[e.source, e.target], [e.target, e.source]] as const) {
      const arr = adj[from] ?? (adj[from] = [])
      arr.push({ rel: e.relation, other: to })
    }
  }

  return (
    <div>
      <div className="flex gap-1 mb-2" role="group" aria-label={t('graph')}>
        {(['graph', 'list'] as const).map(v => (
          <button key={v} onClick={() => setView(v)}
            className={`px-2 py-1 rounded-lg text-xs border ${view === v ? 'border-primary/60 text-primary-soft bg-primary/10' : 'border-ink-700 text-text-secondary'}`}>
            {v === 'graph' ? t('graphCanvas') : t('graphList')}
          </button>
        ))}
      </div>
      {view === 'list' ? (
        // Accessible alternative: every node + its links as a table —
        // screen-reader friendly equivalent of the force graph.
        <div className="max-h-96 overflow-auto rounded-xl border border-ink-700/50">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-ink-900">
              <tr className="text-left text-text-secondary uppercase">
                <th className="p-2">Compétence</th><th className="p-2">Liens</th>
              </tr>
            </thead>
            <tbody>
              {graph.nodes.map((n: any) => (
                <tr key={n.id} className="border-t border-ink-700/40">
                  <td className="p-2 font-mono">{labelOf(n.id)}</td>
                  <td className="p-2 text-text-secondary">
                    {(adj[n.id] ?? []).slice(0, 6).map((l, i) => (
                      <span key={i} className="inline-block mr-2">
                        <span className={l.rel === 'prereq' ? 'text-primary-soft' : 'text-progress'}>{l.rel === 'prereq' ? '←' : '↔'}</span> {labelOf(l.other)}
                      </span>
                    ))}
                    {(adj[n.id]?.length ?? 0) > 6 && <span>+{(adj[n.id].length - 6)}</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-80 bg-ink-950/40 rounded-xl"
        role="img" aria-label={`${graph.nodes.length} compétences, ${graph.edges.length} relations`}>
        {graph.edges.map((e: any, i: number) => {
          const a = pos[e.source], b = pos[e.target]
          if (!a || !b) return null
          const active = hover === e.source || hover === e.target
          return <line key={i} x1={a.x} y1={a.y} x2={b.x} y2={b.y}
            stroke={e.relation === 'prereq' ? '#5B6CFF' : '#22D3C5'}
            strokeWidth={active ? 1.6 : 0.5 + e.strength * 0.8}
            opacity={active ? 0.9 : 0.28} />
        })}
        {graph.nodes.map((n: any, i: number) => {
          const p = pos[n.id]
          if (!p) return null
          const deg = edgeCount[n.id] || 0
          return (
            <g key={n.id} onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)}
              className="cursor-pointer">
              <circle cx={p.x} cy={p.y} r={3 + Math.min(5, deg * 0.6)}
                fill={colors[i % colors.length]} opacity={hover === n.id ? 1 : 0.75}>
                <title>{n.id} — {deg} liens</title>
              </circle>
              {hover === n.id && (
                <text x={p.x + 8} y={p.y} fontSize={10} fill="#E6EAF2"
                  style={{ paintOrder: 'stroke', stroke: '#0B1220', strokeWidth: 3 }}>
                  {n.id}
                </text>
              )}
            </g>
          )
        })}
      </svg>
      )}
      <div className="text-xs text-text-secondary mt-2">
        {t('graphHint')}
      </div>
    </div>
  )
}
