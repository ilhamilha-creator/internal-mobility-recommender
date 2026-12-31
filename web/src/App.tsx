import { Suspense, lazy, useEffect, useState } from 'react'
import Collaborator from './views/Collaborator'
import ProjectDetail from './views/ProjectDetail'
import { api } from './api'
import { t, setLang, getLang, Lang } from './i18n'
import { Badge, Skeleton, ToastHost } from './components/ui'

// Code-split: Manager (tables+simulate) and Lab (recharts+graph) load on demand
const Manager = lazy(() => import('./views/Manager'))
const Lab = lazy(() => import('./views/Lab'))
const Chat = lazy(() => import('./views/Chat'))

const TABS = [
  { id: 'collab', label: 'collaborator', icon: '◈' },
  { id: 'manager', label: 'manager', icon: '◉' },
  { id: 'assistant', label: 'assistant', icon: '✦' },
  { id: 'lab', label: 'lab', icon: '⌘' },
] as const

/** Minimal hash router: #/p/{item_id} opens the project detail view. */
function useHashRoute() {
  const [hash, setHash] = useState(() => window.location.hash)
  useEffect(() => {
    const fn = () => setHash(window.location.hash)
    window.addEventListener('hashchange', fn)
    return () => window.removeEventListener('hashchange', fn)
  }, [])
  const m = hash.match(/^#\/p\/(.+)$/)
  return { projectId: m ? decodeURIComponent(m[1]) : null }
}

export default function App() {
  const [tab, setTab] = useState<string>('collab')
  const [lang, setL] = useState<Lang>('fr')
  const [dark, setDark] = useState(true)
  const [llmStatus, setLlmStatus] = useState<{ available: boolean; provider?: string } | null>(null)
  const { projectId } = useHashRoute()

  useEffect(() => {
    api.chatStatus().then(setLlmStatus).catch(() => setLlmStatus(null))
  }, [])

  function openProject(id: string) { window.location.hash = `#/p/${id}` }
  function closeProject() { window.location.hash = '' }

  function toggleLang() {
    const next = getLang() === 'fr' ? 'en' : 'fr'
    setLang(next); setL(next)
  }
  function toggleTheme() {
    setDark(d => {
      document.documentElement.classList.toggle('dark', !d)
      document.documentElement.classList.toggle('light', d)
      return !d
    })
  }

  return (
    <div className="min-h-full flex flex-col">
      <header className="border-b border-ink-700/60 bg-ink-900/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-primary to-progress flex items-center justify-center text-white font-bold">M</div>
            <div>
              <div className="font-semibold leading-tight">{t('appTitle')}</div>
              <div className="text-[11px] text-text-secondary">{t('tagline')}</div>
            </div>
          </div>
          <div className="flex gap-1 ml-6">
            {TABS.map(tb_ => (
              <button key={tb_.id} aria-pressed={tab === tb_.id}
                onClick={() => setTab(tb_.id)}
                className={`px-3 py-1.5 rounded-xl text-sm font-medium transition-colors ${
                  tab === tb_.id ? 'bg-primary/20 text-primary-soft' : 'text-text-secondary hover:text-text-primary'
                }`}>
                {tb_.icon} {t(tb_.label as any)}
              </button>
            ))}
          </div>
          <div className="ml-auto flex items-center gap-2">
            <Badge tone="progress">API live</Badge>
            {llmStatus && (
              <Badge tone={llmStatus.available ? 'success' : 'muted'}>
                {llmStatus.available ? `LLM · ${llmStatus.provider}` : 'LLM · templates'}
              </Badge>
            )}
            <button onClick={toggleLang} className="px-2 py-1 rounded-lg text-xs border border-ink-700 hover:bg-ink-800">{lang.toUpperCase()}</button>
            <button onClick={toggleTheme} className="px-2 py-1 rounded-lg text-xs border border-ink-700 hover:bg-ink-800" aria-label="theme">
              {dark ? t('light') : t('dark')}
            </button>
          </div>
        </div>
      </header>
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">
        {projectId ? (
          <ProjectDetail itemId={projectId} onBack={closeProject} />
        ) : (
          <>
            {tab === 'collab' && <Collaborator onOpenProject={openProject} />}
            {tab === 'manager' && <Suspense fallback={<Skeleton className="h-96" />}><Manager onOpenProject={openProject} /></Suspense>}
            {tab === 'assistant' && <Suspense fallback={<Skeleton className="h-96" />}><Chat onOpenProject={openProject} /></Suspense>}
            {tab === 'lab' && <Suspense fallback={<Skeleton className="h-96" />}><Lab /></Suspense>}
          </>
        )}
      </main>
      <ToastHost />
    </div>
  )
}
