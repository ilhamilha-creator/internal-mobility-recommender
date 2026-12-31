// Empty = same-origin (prod single-container / vite proxy in dev).
// Set VITE_API_URL at build time to point at a remote backend (e.g. HF Space).
const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? ''

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`)
  if (!r.ok) throw new Error(`${r.status} ${path}`)
  return r.json()
}

export interface RecItem {
  item_id: string; title: string; type: string; score: number
  coverage: number; badges: string[]; is_tremplin: boolean
}
export interface User { id: string; name: string; site: string; seniority_months: number; n_interactions: number; n_skills: number }
export interface Candidate { user_id: string; name: string; site: string; seniority_months: number; score: number; coverage: number; n_skills: number }
export interface Claim { text: string; citations: [string, string, string][]; kind: string }

export const api = {
  users: (q = '', limit = 60) => get<User[]>(`/api/users?q=${q}&limit=${limit}`),
  user: (id: string) => get<any>(`/api/users/${id}`),
  recommend: (id: string, k = 10, stage = 'full') =>
    get<{ stage: string; latency_ms: number; items: RecItem[] }>(`/api/recommend/${id}?k=${k}&stage=${stage}`),
  explain: (u: string, i: string) => get<{ refused: boolean; reason?: string; claims: Claim[]; coverage?: any }>(`/api/explain/${u}/${i}`),
  match: (p: string, k = 20) => get<{ project_id: string; title: string; candidates: Candidate[] }>(`/api/match/project/${p}?k=${k}`),
  items: (type: 'project' | 'formation') => get<any[]>(`/api/items?type=${type}`),
  itemDetail: (id: string) => get<any>(`/api/items/${id}`),
  labModels: () => get<any>('/api/lab/models'),
  labOpe: () => get<any>('/api/lab/ope'),
  labGraph: () => get<any>('/api/lab/graph?max_nodes=400'),
  segments: () => get<any>('/api/lab/segments'),
  labDrift: () => get<any>('/api/lab/drift?window=val'),
  labFeedback: () => get<any>('/api/lab/feedback'),
  labAudit: (limit = 10) => get<any>(`/api/lab/audit?limit=${limit}`),
  simulate: (u: string, p: string) => get<any>(`/api/simulate/${u}/${p}`),
  learningPath: (id: string, projectId?: string) =>
    get<{ target: string | null; path: any[] }>(`/api/users/${id}/learning_path${projectId ? `?project_id=${projectId}` : ''}`),
  timeline: (id: string, limit = 30) => get<any[]>(`/api/users/${id}/timeline?limit=${limit}`),
  health: () => get<any>('/api/health'),
  feedback: (user_id: string, item_id: string, label: string, stage = 'full') =>
    fetch('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id, item_id, label, stage }) }).then(r => r.json()),
  action: (user_id: string, item_id: string, action: 'apply' | 'save' | 'dismiss') =>
    fetch('/api/action', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id, item_id, action }) }).then(r => r.json()),
  userActions: (id: string) => get<any[]>(`/api/users/${id}/actions`),
  chatStatus: () => get<{ enabled: boolean; available: boolean; provider?: string; model?: string }>('/api/chat/status'),
  chat: (question: string, user_id?: string, thread_id?: number) =>
    fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, user_id, thread_id }) }).then(r => r.json()),
  chatThreads: (owner?: string) =>
    get<{ threads: { id: number; title: string; updated_ts: number; n_messages: number }[] }>(
      `/api/chat/threads${owner ? `?owner=${encodeURIComponent(owner)}` : ''}`),
  chatThread: (id: number, owner?: string) =>
    get<{ thread_id: number; messages: { role: string; text: string; meta: any; ts: number }[] }>(
      `/api/chat/threads/${id}${owner ? `?owner=${encodeURIComponent(owner)}` : ''}`),
  chatDeleteThread: (id: number, owner?: string) =>
    fetch(`/api/chat/threads/${id}${owner ? `?owner=${encodeURIComponent(owner)}` : ''}`,
      { method: 'DELETE' }).then(r => r.json()),
  chatFeedback: (label: 'relevant' | 'not_relevant', thread_id: number | null,
                 question: string, intent?: string, user_id?: string) =>
    fetch('/api/chat/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label, thread_id, question, intent, user_id }) }).then(r => r.json()),
}
