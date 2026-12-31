import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { t } from '../i18n'
import { Badge, Button, Card, toast } from '../components/ui'

interface Msg {
  role: 'user' | 'assistant'
  text: string
  intent?: string
  used_llm?: boolean
  sources?: { kind: string; ref: string }[]
  latency_ms?: number
}
interface Thread { id: number; title: string; updated_ts: number; n_messages: number }

const SUGGESTIONS = [
  'projets pour USR-0005',
  'pourquoi PRJ-0005 pour USR-0005 ?',
  'simule USR-0005 sur PRJ-0003',
  'compare USR-0005 et USR-0007 pour PRJ-0003',
  'équité par genre',
  'formations python',
  'PRJ-0003',
  'combien de projets tremplin ?',
]

/** Render **bold** and turn PRJ-/FRM- ids into clickable project links. */
function RichText({ text, onOpenProject }: { text: string; onOpenProject?: (id: string) => void }) {
  const parts: ReactNode[] = []
  const re = /(\*\*[^*]+\*\*|\b(?:USR|PRJ|FRM)-\d+\b)/g
  let last = 0, m: RegExpExecArray | null, k = 0
  while ((m = re.exec(text))) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    const tok = m[0]
    if (tok.startsWith('**')) {
      parts.push(<strong key={k++} className="text-text-primary font-semibold">{tok.slice(2, -2)}</strong>)
    } else if ((tok.startsWith('PRJ-') || tok.startsWith('FRM-')) && onOpenProject) {
      parts.push(
        <button key={k++} onClick={() => onOpenProject(tok)}
          className="text-primary-soft underline decoration-dotted underline-offset-2 hover:text-primary focus:outline-none focus:ring-1 focus:ring-primary rounded"
          title={tok}>
          {tok}
        </button>)
    } else {
      parts.push(<span key={k++} className="font-mono text-[12px] bg-ink-700/60 px-1 rounded">{tok}</span>)
    }
    last = m.index + tok.length
  }
  if (last < text.length) parts.push(text.slice(last))
  return <>{parts}</>
}

function TypingDots() {
  return (
    <div className="flex gap-1.5 items-center px-1 py-2" aria-label={t('chatThinking')}>
      {[0, 1, 2].map(i => (
        <span key={i} className="w-2 h-2 rounded-full bg-primary/70 animate-bounce"
          style={{ animationDelay: `${i * 0.15}s` }} />
      ))}
    </div>
  )
}

function fmtDate(ts: number) {
  return new Date(ts * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
}

export default function Chat({ onOpenProject }: { onOpenProject?: (id: string) => void }) {
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState<{ enabled: boolean; available: boolean; provider?: string; model?: string } | null>(null)
  const [ctxUser, setCtxUser] = useState('')
  const [showCtx, setShowCtx] = useState(false)
  const [threads, setThreads] = useState<Thread[]>([])
  const [threadId, setThreadId] = useState<number | null>(null)
  const [showHistory, setShowHistory] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  const owner = ctxUser || undefined
  const refreshThreads = useCallback(() => {
    api.chatThreads(owner).then(r => setThreads(r.threads)).catch(() => {})
  }, [owner])

  useEffect(() => {
    api.chatStatus().then(setStatus).catch(() => setStatus(null))
    refreshThreads()
  }, [refreshThreads])
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [msgs, busy])

  function newChat() {
    setMsgs([]); setThreadId(null); setShowHistory(false)
  }

  async function openThread(id: number) {
    try {
      const r = await api.chatThread(id, owner)
      setMsgs(r.messages.map(m => ({
        role: m.role as 'user' | 'assistant', text: m.text,
        intent: m.meta?.intent, used_llm: m.meta?.used_llm,
        sources: m.meta?.sources, latency_ms: m.meta?.latency_ms,
      })))
      setThreadId(id); setShowHistory(false)
    } catch { toast(t('error')) }
  }

  async function deleteThread(id: number, e: React.MouseEvent) {
    e.stopPropagation()
    await api.chatDeleteThread(id, owner).catch(() => {})
    if (threadId === id) newChat()
    refreshThreads()
  }

  async function send(q?: string) {
    const question = (q ?? input).trim()
    if (!question || busy) return
    setInput('')
    setMsgs(m => [...m, { role: 'user', text: question }])
    setBusy(true)
    try {
      const r = await api.chat(question, ctxUser || undefined, threadId ?? undefined)
      if (r.thread_id && r.thread_id !== threadId) setThreadId(r.thread_id)
      setMsgs(m => [...m, {
        role: 'assistant', text: r.answer, intent: r.intent,
        used_llm: r.used_llm, sources: r.sources, latency_ms: r.latency_ms,
      }])
      refreshThreads()
    } catch {
      setMsgs(m => [...m, { role: 'assistant', text: t('apiDown') }])
    } finally {
      setBusy(false)
    }
  }

  function copyAnswer(text: string) {
    navigator.clipboard?.writeText(text).then(() => toast(t('copied')))
  }

  const [fbSent, setFbSent] = useState<Record<number, string>>({})
  function sendFeedback(i: number, label: 'relevant' | 'not_relevant') {
    const m = msgs[i]
    const q = [...msgs.slice(0, i)].reverse().find(x => x.role === 'user')?.text ?? ''
    api.chatFeedback(label, threadId, q, m.intent, ctxUser || undefined).then(() => {
      setFbSent(s => ({ ...s, [i]: label }))
      toast(label === 'relevant' ? '👍' : '👎')
    }).catch(() => {})
  }

  const historyPanel = (
    <div className="flex flex-col h-full">
      <div className="p-3 border-b border-ink-700/60">
        <Button onClick={newChat} className="w-full" ariaLabel="new chat">+ {t('chatNew')}</Button>
      </div>
      <div className="flex-1 overflow-y-auto p-2 flex flex-col gap-1">
        {threads.length === 0 && (
          <div className="text-xs text-text-secondary p-3">{t('chatNoHistory')}</div>
        )}
        {threads.map(th => (
          <button key={th.id} onClick={() => openThread(th.id)}
            className={`group text-left px-3 py-2 rounded-xl text-sm transition-colors ${
              threadId === th.id ? 'bg-primary/15 text-text-primary' : 'hover:bg-ink-800 text-text-secondary'
            }`}>
            <div className="truncate">{th.title}</div>
            <div className="flex items-center justify-between text-[10px] text-text-secondary/70 mt-0.5">
              <span>{fmtDate(th.updated_ts)} · {th.n_messages} msg</span>
              <span role="button" tabIndex={0} aria-label={t('delete')}
                onClick={e => deleteThread(th.id, e)}
                onKeyDown={e => e.key === 'Enter' && deleteThread(th.id, e as any)}
                className="opacity-0 group-hover:opacity-100 hover:text-danger transition-opacity px-1">
                ✕
              </span>
            </div>
          </button>
        ))}
      </div>
    </div>
  )

  return (
    <div className="flex gap-4 items-start">
      {/* sidebar — desktop */}
      <Card className="hidden md:flex w-60 shrink-0 flex-col self-stretch max-h-[calc(100vh-140px)] sticky top-20 overflow-hidden">
        {historyPanel}
      </Card>

      {/* mobile history toggle */}
      <div className="md:hidden">
        <Button variant="ghost" onClick={() => setShowHistory(v => !v)} ariaLabel="history">
          {showHistory ? '✕' : '☰'} {t('chatHistory')}
        </Button>
        {showHistory && (
          <Card className="mt-2 max-h-72 overflow-hidden">{historyPanel}</Card>
        )}
      </div>

      <div className="flex-1 max-w-3xl mx-auto flex flex-col gap-4 min-w-0">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <h1 className="text-xl font-semibold flex items-center gap-2">
              <span className="text-primary">✦</span> {t('chatTitle')}
            </h1>
            <p className="text-sm text-text-secondary mt-0.5">{t('chatSub')}</p>
          </div>
          {status && (
            <div className="flex items-center gap-2">
              <Badge tone={status.available ? 'success' : 'muted'}>
                {status.provider ?? 'templates'}{status.model ? ` · ${status.model}` : ''}
              </Badge>
              {!status.available && (
                <span className="text-[11px] text-text-secondary">{t('chatTemplate')}</span>
              )}
            </div>
          )}
        </div>

        <Card className="flex flex-col overflow-hidden">
          {/* messages */}
          <div className="flex-1 overflow-y-auto p-4 flex flex-col gap-4 max-h-[52vh] min-h-[300px]">
            {msgs.length === 0 && (
              <div className="flex-1 flex flex-col items-center justify-center text-center gap-3 py-8">
                <div className="w-12 h-12 rounded-2xl bg-primary/10 border border-primary/20 flex items-center justify-center text-2xl">✦</div>
                <div className="text-sm text-text-secondary max-w-sm">{t('chatEmpty')}</div>
              </div>
            )}
            {msgs.map((m, i) => (
              <div key={i} className={`flex gap-2.5 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {m.role === 'assistant' && (
                  <div className="w-7 h-7 shrink-0 rounded-lg bg-gradient-to-br from-primary to-progress flex items-center justify-center text-white text-xs font-bold mt-0.5">✦</div>
                )}
                <div className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm ${
                  m.role === 'user'
                    ? 'bg-primary/20 text-text-primary rounded-br-md'
                    : 'bg-ink-800 border border-ink-700/60 text-text-primary rounded-bl-md'
                }`}>
                  {m.role === 'assistant'
                    ? <RichText text={m.text} onOpenProject={onOpenProject} />
                    : m.text}
                  {m.role === 'assistant' && (
                    <div className="mt-2.5 pt-2 border-t border-ink-700/50 flex flex-wrap items-center gap-1.5 text-[11px] text-text-secondary">
                      {m.intent && <Badge tone="muted">{m.intent}</Badge>}
                      {m.used_llm
                        ? <Badge tone="success">{t('chatLlm')} · {m.latency_ms}ms</Badge>
                        : <Badge tone="muted">{t('chatTemplate')}</Badge>}
                      {m.sources && m.sources.length > 0 && (
                        <span className="flex items-center gap-1">
                          {t('chatSources')}:
                          {m.sources.slice(0, 3).map((s, j) => (
                            <Badge key={j} tone="muted">{s.ref}</Badge>
                          ))}
                          {m.sources.length > 3 && <span>+{m.sources.length - 3}</span>}
                        </span>
                      )}
                      <span className="ml-auto flex items-center gap-1">
                        <button onClick={() => sendFeedback(i, 'relevant')}
                          aria-label="helpful" title="Réponse utile"
                          className={`px-1 transition-colors ${fbSent[i] === 'relevant' ? 'text-success' : 'text-text-secondary hover:text-success'}`}>
                          👍
                        </button>
                        <button onClick={() => sendFeedback(i, 'not_relevant')}
                          aria-label="not helpful" title="Réponse non utile"
                          className={`px-1 transition-colors ${fbSent[i] === 'not_relevant' ? 'text-danger' : 'text-text-secondary hover:text-danger'}`}>
                          👎
                        </button>
                        <button onClick={() => copyAnswer(m.text)} aria-label="copy"
                          className="text-text-secondary hover:text-text-primary transition-colors px-1"
                          title="Copier">
                          ⧉
                        </button>
                      </span>
                    </div>
                  )}
                </div>
              </div>
            ))}
            {busy && (
              <div className="flex gap-2.5">
                <div className="w-7 h-7 shrink-0 rounded-lg bg-gradient-to-br from-primary to-progress flex items-center justify-center text-white text-xs font-bold">✦</div>
                <div className="bg-ink-800 border border-ink-700/60 rounded-2xl rounded-bl-md px-4 py-2">
                  <TypingDots />
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          {/* suggestions */}
          {msgs.length === 0 && (
            <div className="px-4 pb-3">
              <div className="text-[11px] uppercase tracking-wide text-text-secondary mb-2">{t('chatSuggestions')}</div>
              <div className="flex flex-wrap gap-1.5">
                {SUGGESTIONS.map(s => (
                  <button key={s} onClick={() => send(s)}
                    className="text-xs px-3 py-1.5 rounded-full border border-ink-700 bg-ink-800/60 hover:border-primary/40 hover:bg-primary/5 text-text-secondary hover:text-text-primary transition-colors">
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* input */}
          <div className="border-t border-ink-700/60 p-3 flex gap-2 items-center bg-ink-900/40">
            <button
              onClick={() => setShowCtx(v => !v)}
              aria-pressed={showCtx}
              className={`text-xs px-2.5 py-1.5 rounded-lg border transition-colors ${
                showCtx || ctxUser ? 'border-primary/50 text-primary-soft bg-primary/10' : 'border-ink-700 text-text-secondary hover:bg-ink-800'
              }`}>
              USR
            </button>
            {showCtx && (
              <input
                value={ctxUser}
                onChange={e => setCtxUser(e.target.value)}
                placeholder="USR-0005"
                className="w-28 text-xs bg-ink-800 border border-ink-700 rounded-lg px-2 py-1.5 text-text-primary font-mono"
                aria-label={t('chatUserContext')}
              />
            )}
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }}
              placeholder={t('chatPlaceholder')}
              className="flex-1 bg-ink-800 border border-ink-700 rounded-xl px-3.5 py-2.5 text-sm text-text-primary placeholder:text-text-secondary/60 focus:outline-none focus:border-primary/60 focus:ring-1 focus:ring-primary/30 transition"
              aria-label={t('chatPlaceholder')}
            />
            <Button onClick={() => send()} disabled={busy || !input.trim()} ariaLabel={t('chatSend')}>
              {t('chatSend')}
            </Button>
          </div>
        </Card>

        <p className="text-[11px] text-text-secondary text-center">
          {t('chatGroundedNote')}
        </p>
      </div>
    </div>
  )
}
