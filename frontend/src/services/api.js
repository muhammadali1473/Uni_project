import axios from 'axios'

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')
export const apiUrl = (path) => `${API_BASE}/api${path}`

const http = axios.create({ baseURL: `${API_BASE}/api`, timeout: 300000 })

/** Extract the backend `detail` (or a network message) from any error. */
export function errMsg(e) {
  const d = e?.response?.data?.detail
  if (typeof d === 'string') return d
  if (d) return JSON.stringify(d)
  if (e?.code === 'ERR_NETWORK') return 'Cannot reach the backend. Is it running on port 8000?'
  // The dev proxy answers 500/502/503/504 with an empty body when the backend is stopped or restarting.
  if ([500, 502, 503, 504].includes(e?.response?.status) && !e.response.data?.detail) {
    return 'The backend is not responding (stopped or restarting). Start it on port 8000 and try again.'
  }
  return e?.message || 'Unknown error'
}

const get = (url, params) => http.get(url, { params }).then((r) => r.data)
const post = (url, body, cfg) => http.post(url, body, cfg).then((r) => r.data)

export const api = {
  health: () => get('/health'),
  dashboard: () => get('/analytics/dashboard'),

  // documents
  documents: (params) => get('/documents', params),
  document: (id) => get(`/documents/${id}`),
  uploadDocuments: (files, category, onProgress) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return post(`/documents/upload?category=${encodeURIComponent(category || 'Uncategorized')}`, fd, {
      onUploadProgress: (e) => onProgress && e.total && onProgress(Math.round((e.loaded / e.total) * 100)),
    })
  },
  patchDocument: (id, body) => http.patch(`/documents/${id}`, body).then((r) => r.data),
  deleteDocument: (id) => http.delete(`/documents/${id}`).then((r) => r.data),
  reprocess: (id) => post(`/documents/${id}/reprocess`),
  fileUrl: (id, download = false) => apiUrl(`/documents/${id}/file${download ? '?download=1' : ''}`),
  summarize: (body) => post('/documents/summarize', body),
  compare: (body) => post('/documents/compare', body),
  generateQuestions: (body) => post('/documents/generate-questions', body),

  // chat / research
  styles: () => get('/chat/styles'),
  conversations: () => get('/chat/conversations'),
  conversation: (id) => get(`/chat/conversations/${id}`),
  deleteConversation: (id) => http.delete(`/chat/conversations/${id}`).then((r) => r.data),
  researchStatus: () => get('/research/status'),
  researchSearch: (body) => post('/research/search', body),

  // ML
  mlCategories: () => get('/ml/categories'),
  mlLabels: () => get('/ml/labels'),
  addLabel: (body) => post('/ml/labels', body),
  deleteLabel: (id) => http.delete(`/ml/labels/${id}`).then((r) => r.data),
  importLabels: (file) => {
    const fd = new FormData()
    fd.append('file', file)
    return post('/ml/labels/import', fd)
  },
  train: () => post('/ml/train'),
  benchmark: () => post('/ml/benchmark'),
  classify: (body) => post('/ml/classify', body),
  mlStatus: () => get('/ml/status'),
  cluster: (body) => post('/ml/cluster', body),
  clusters: () => get('/ml/clusters'),
  clusterChunks: (id) => get(`/ml/clusters/${id}/chunks`),
  similarity: (body) => post('/ml/similarity', body),
  evaluation: () => get('/ml/evaluation'),
  tfidf: (id, top_n = 15) => get(`/ml/tfidf/${id}`, { top_n }),

  // DL
  dlModels: () => get('/dl/models'),
  dlEmbeddings: (texts) => http.get('/dl/embeddings', { params: { text: texts }, paramsSerializer: { indexes: null } }).then((r) => r.data),
  dlTokenize: (text) => get('/dl/tokenize', { text }),
  dlSearch: (body) => post('/dl/search', body),

  // data science
  dataOverview: () => get('/data/overview'),
  dataset: (params) => get('/data/dataset', params),
  exportUrl: (table, fmt) => apiUrl(`/data/export?table=${table}&fmt=${fmt}`),
  preprocess: (body) => post('/data/preprocess', body),
  visualizations: (theme) => get('/data/visualizations', { theme }),
  clusterPlot: (theme) => get('/data/cluster-plot', { theme }),
  numpyVector: (body) => post('/data/numpy/vector', body),
  numpyMatrix: (body) => post('/data/numpy/matrix', body),
  numpyEmbeddings: () => get('/data/numpy/embeddings'),
}

/**
 * Stream a chat answer. Parses SSE frames `data: {json}` with type meta|token|error|done.
 * Uses fetch (axios cannot stream in the browser).
 */
export async function streamChat(body, { onMeta, onToken, onDone, onError, signal }) {
  let res
  try {
    res = await fetch(apiUrl('/chat/stream'), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
    })
  } catch (e) {
    if (e.name === 'AbortError') return
    onError?.('Cannot reach the backend. Is it running on port 8000?')
    return
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try { const j = await res.json(); if (typeof j.detail === 'string') detail = j.detail } catch { /* ignore */ }
    onError?.(detail)
    return
  }
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buf += dec.decode(value, { stream: true })
      const frames = buf.split('\n\n')
      buf = frames.pop()
      for (const f of frames) {
        const line = f.split('\n').find((l) => l.startsWith('data:'))
        if (!line) continue
        let ev
        try { ev = JSON.parse(line.slice(5).trim()) } catch { continue }
        if (ev.type === 'meta') onMeta?.(ev)
        else if (ev.type === 'token') onToken?.(ev.text)
        else if (ev.type === 'error') onError?.(ev.message)
        else if (ev.type === 'done') onDone?.(ev)
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') onError?.(e.message)
  }
}

export default api
