import { useEffect, useState } from 'react'
import { api, Candidate } from '../api'
import { t } from '../i18n'
import { Badge, Button, Card, SectionTitle, Skeleton } from '../components/ui'

export default function ProjectDetail({ itemId, onBack }: { itemId: string; onBack: () => void }) {
  const [item, setItem] = useState<any>(null)
  const [cands, setCands] = useState<Candidate[] | null>(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    setItem(null); setCands(null); setErr(false)
    api.itemDetail(itemId).then(setItem).catch(() => setErr(true))
    api.match(itemId, 50).then(r => setCands(r.candidates)).catch(() => setCands([]))
  }, [itemId])

  if (err) return (
    <Card><p className="text-danger text-sm">{t('error')}</p>
      <Button className="mt-3" onClick={onBack}>{t('back')}</Button></Card>
  )
  if (!item) return <div className="space-y-4"><Skeleton className="h-40" /><Skeleton className="h-64" /></div>

  const ready = (cands ?? []).filter(c => c.coverage >= 0.5 && c.coverage < 0.98).slice(0, 8)
  const maxLevel = 5

  return (
    <div className="space-y-5 max-w-4xl">
      <div className="flex items-start justify-between gap-4">
        <div>
          <button onClick={onBack} className="text-xs text-text-secondary hover:text-text-primary mb-2">
            ← {t('back')}
          </button>
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-semibold">{item.title}</h1>
            {item.is_tremplin && <Badge tone="opportunity">tremplin</Badge>}
            <Badge tone="muted">{item.type === 'project' ? 'projet' : 'formation'}</Badge>
          </div>
          <div className="font-mono text-xs text-text-secondary mt-1">{item.id} · popularité {item.popularity?.toFixed(1)}</div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <Card>
          <SectionTitle>{t('requiredSkills')}</SectionTitle>
          {item.required_competences?.length ? (
            <ul className="space-y-2">
              {item.required_competences.map((c: any) => (
                <li key={c.id} className="text-sm">
                  <div className="flex justify-between mb-1">
                    <span>{c.name}</span>
                    <span className="font-mono text-xs text-text-secondary">niv. {c.level}/{maxLevel}</span>
                  </div>
                  <div className="h-1.5 bg-ink-700 rounded-full overflow-hidden">
                    <div className="h-full bg-primary rounded-full" style={{ width: `${(c.level / maxLevel) * 100}%` }} />
                  </div>
                </li>
              ))}
            </ul>
          ) : <p className="text-sm text-text-secondary">—</p>}
        </Card>

        <Card>
          <SectionTitle>{t('readyPool')} ({ready.length})</SectionTitle>
          {cands === null ? <Skeleton className="h-40" /> : ready.length === 0 ? (
            <p className="text-sm text-text-secondary">—</p>
          ) : (
            <ul className="space-y-1.5 text-sm">
              {ready.map(c => (
                <li key={c.user_id} className="flex items-center justify-between gap-2">
                  <span className="truncate">{c.name}
                    <span className="font-mono text-xs text-text-secondary ml-1">{c.user_id}</span></span>
                  <span className="flex items-center gap-2">
                    <Badge tone="progress">{(c.coverage * 100).toFixed(0)}%</Badge>
                    <span className="font-mono text-xs text-text-secondary">{c.score.toFixed(2)}</span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}
