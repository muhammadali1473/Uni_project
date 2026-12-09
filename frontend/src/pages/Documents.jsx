import { useCallback, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { CheckSquare, Download, FileText, GitCompare, HelpCircle, LayoutGrid, List, RefreshCw, Search, Square, Tag, Trash2, UploadCloud, Wand2, X } from 'lucide-react'
import { PageWrap } from '../layouts/AppLayout'
import { Bar, Badge, Button, Card, Drawer, Dots, Empty, ErrorNote, Note, PageHeader, Progress, Select, Skeleton, cx } from '../components/ui'
import Markdown from '../components/Markdown'
import { useApp } from '../context/AppContext'
import { useAsync, useDebounced, usePolling } from '../hooks/useAsync'
import { api, errMsg } from '../services/api'
import { STATUS_STYLE, fmtBytes, fmtNum, timeAgo } from '../utils/format'

const EASE = [0.22, 1, 0.36, 1]
const ACCEPT = '.pdf,.ppt,.pptx,.doc,.docx,.txt,.csv,.xlsx,.xls,.md,.markdown,.json,.html,.htm,.rtf,.png,.jpg,.jpeg,.tiff,.bmp'
const SUMMARY_FORMATS = [
  { value: 'paragraph', label: 'Paragraph' }, { value: 'bullets', label: 'Bullet points' }, { value: 'key_points', label: 'Key points' },
  { value: 'concepts', label: 'Concepts' }, { value: 'definitions', label: 'Definitions' }, { value: 'topics', label: 'Topics' },
  { value: 'research_explanation', label: 'Paper explained' }, { value: 'exam_notes', label: 'Exam notes' },
]
const QUESTION_KINDS = [
  { value: 'mcq', label: 'Multiple choice' }, { value: 'short', label: 'Short answer' }, { value: 'long', label: 'Long answer' },
  { value: 'flashcards', label: 'Flashcards' }, { value: 'exam_notes', label: 'Exam notes' },
]
const METHODS = [{ value: 'both', label: 'Both' }, { value: 'tfidf', label: 'Keywords' }, { value: 'semantic', label: 'Meaning' }]
const STATUS_LABEL = { processed: 'Ready', processing: 'Processing', queued: 'Queued', failed: 'Failed' }

function StatusBadge({ d }) {
  return <span className={cx('chip', STATUS_STYLE[d.status])}>{STATUS_LABEL[d.status] || d.status}{d.status === 'processing' || d.status === 'queued' ? ` ${d.progress}%` : ''}</span>
}

/* ---------------- detail drawer ---------------- */
function DocDetail({ id, onClose, onChanged, categories }) {
  const { toast } = useApp()
  const { data: d, loading, error, reload } = useAsync(() => api.document(id), [id])
  const [tab, setTab] = useState('text')
  const [busy, setBusy] = useState('')
  const [cat, setCat] = useState('')

  const wrap = (name, fn) => async () => {
    setBusy(name)
    try { await fn() } catch (e) { toast(errMsg(e), 'error') } finally { setBusy('') }
  }
  const saveCat = wrap('cat', async () => { await api.patchDocument(id, { category: cat }); toast('Saved', 'success'); onChanged(); reload() })
  const reprocess = wrap('re', async () => { await api.reprocess(id); toast('Reprocessing', 'info'); onChanged(); reload() })

  return (
    <Drawer open onClose={onClose} title={d?.filename || 'Document'} width="max-w-3xl">
      {loading && !d ? <div className="space-y-3"><Skeleton className="h-6 w-1/2" /><Skeleton className="h-40" /></div> : error ? <ErrorNote onRetry={reload}>{error}</ErrorNote> : d && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <StatusBadge d={d} /><Badge>{d.file_type.toUpperCase()}</Badge><span className="muted">{fmtBytes(d.size_bytes)} · {fmtNum(d.word_count)} words</span>
            {d.used_ocr && <Badge>Scanned</Badge>}
          </div>
          {d.error && <ErrorNote>{d.error}</ErrorNote>}
          {d.metadata?.warnings?.length > 0 && <Note tone="warn">{d.metadata.warnings.join(' ')}</Note>}

          <div className="flex flex-wrap gap-2">
            <a className="btn-ghost" href={api.fileUrl(d.id, true)}><Download size={15} strokeWidth={1.6} />Download</a>
            <Button icon={RefreshCw} loading={busy === 're'} onClick={reprocess}>Reprocess</Button>
          </div>

          <Card className="p-4">
            <label className="label">Category</label>
            <div className="flex gap-2"><input className="input" list="cats" defaultValue={d.category} onChange={(e) => setCat(e.target.value)} />
              <datalist id="cats">{categories.map((c) => <option key={c} value={c} />)}</datalist>
              <Button icon={Tag} loading={busy === 'cat'} onClick={saveCat} disabled={!cat}>Save</Button></div>
          </Card>

          <div className="flex gap-1 border-b" style={{ borderColor: 'var(--line)' }}>
            {[['text', 'Text'], ['chunks', `Sections (${d.chunks.length})`], ['headings', `Headings (${d.headings.length})`], ['tables', `Tables (${d.tables.length})`], ['meta', 'Details']].map(([k, l]) => (
              <button key={k} onClick={() => setTab(k)} className={cx('relative px-3 py-2 text-sm font-medium transition-colors', tab === k ? 'text-brand-500' : 'muted hover:text-current')}>
                {l}{tab === k && <motion.span layoutId="doc-tab" className="lime-fill absolute inset-x-0 -bottom-px h-[2px]" />}
              </button>))}
          </div>
          {tab === 'text' && <pre className="scroll-thin max-h-[50vh] overflow-auto whitespace-pre-wrap rounded-xl p-4 text-xs leading-6" style={{ background: 'var(--raised)' }}>{d.extracted_text?.slice(0, 20000) || '(no text)'}</pre>}
          {tab === 'chunks' && <div className="space-y-2">{d.chunks.slice(0, 60).map((c) => (
            <div key={c.id} className="rounded-xl border p-3 text-xs leading-5" style={{ borderColor: 'var(--line)' }}>
              <div className="muted mb-1 flex gap-2"><span>#{c.index + 1}</span>{c.page && <span>page {c.page}</span>}</div>{c.text}</div>))}
            {d.chunks.length > 60 && <div className="muted text-xs">Showing first 60 of {d.chunks.length}.</div>}</div>}
          {tab === 'headings' && (d.headings.length ? <ul className="space-y-1 text-sm">{d.headings.map((h, i) => <li key={i} style={{ paddingLeft: (h.level - 1) * 14 }}>{h.text} <span className="muted text-xs">p.{h.page}</span></li>)}</ul> : <Empty title="No headings" />)}
          {tab === 'tables' && (d.tables.length ? d.tables.map((t, i) => (
            <div key={i} className="mb-4 overflow-x-auto"><div className="muted mb-1 text-xs">Table {i + 1}{t.sheet ? ` · ${t.sheet}` : ''}</div>
              <table className="w-full text-xs"><tbody>{t.rows.slice(0, 30).map((r, ri) => <tr key={ri} className={ri === 0 ? 'font-semibold' : ''}>{r.map((c, ci) => <td key={ci} className="border px-2 py-1" style={{ borderColor: 'var(--line)' }}>{c}</td>)}</tr>)}</tbody></table></div>
          )) : <Empty title="No tables" />)}
          {tab === 'meta' && <pre className="overflow-auto rounded-xl p-4 text-xs" style={{ background: 'var(--raised)' }}>{JSON.stringify(d.metadata, null, 2)}</pre>}
        </div>
      )}
    </Drawer>
  )
}

/* ---------------- study tools ---------------- */
function IntelPanel({ ids, names, onClose }) {
  const { toast } = useApp()
  const [kind, setKind] = useState('summarize')
  const [fmt, setFmt] = useState('paragraph')
  const [qKind, setQKind] = useState('mcq')
  const [count, setCount] = useState(5)
  const [diff, setDiff] = useState('medium')
  const [method, setMethod] = useState('both')
  const [instr, setInstr] = useState('')
  const [loading, setLoading] = useState(false)
  const [out, setOut] = useState(null)

  const go = async () => {
    setLoading(true); setOut(null)
    try {
      if (kind === 'summarize') setOut({ md: (await api.summarize({ document_ids: ids, format: fmt, instructions: instr || null })).output })
      else if (kind === 'questions') setOut({ md: (await api.generateQuestions({ document_ids: ids, kind: qKind, count: Number(count), difficulty: diff })).output })
      else {
        const r = await api.compare({ document_ids: ids, method, explain: true })
        setOut({ md: r.explanation, err: r.explanation_error, compare: r })
      }
    } catch (e) { toast(errMsg(e), 'error') } finally { setLoading(false) }
  }
  return (
    <Drawer open onClose={onClose} title="Study tools" width="max-w-3xl">
      <div className="space-y-5">
        <div className="muted text-xs">{names.join(', ')}</div>
        <div className="flex gap-2">
          {[['summarize', Wand2, 'Summarise'], ['questions', HelpCircle, 'Questions'], ['compare', GitCompare, 'Compare']].map(([k, I, l]) => (
            <Button key={k} variant={kind === k ? 'primary' : 'ghost'} icon={I} onClick={() => { setKind(k); setOut(null) }} disabled={k === 'compare' && ids.length < 2}>{l}</Button>))}
        </div>
        <div className="grid gap-4 sm:grid-cols-3">
          {kind === 'summarize' && <><div><label className="label">Format</label><Select value={fmt} onChange={setFmt} options={SUMMARY_FORMATS} /></div>
            <div className="sm:col-span-2"><label className="label">Notes</label><input className="input" value={instr} onChange={(e) => setInstr(e.target.value)} placeholder="Optional" /></div></>}
          {kind === 'questions' && <><div><label className="label">Type</label><Select value={qKind} onChange={setQKind} options={QUESTION_KINDS} /></div>
            <div><label className="label">How many</label><input type="number" min="1" max="25" className="input" value={count} onChange={(e) => setCount(e.target.value)} /></div>
            <div><label className="label">Level</label><Select value={diff} onChange={setDiff} options={[{ value: 'easy', label: 'Easy' }, { value: 'medium', label: 'Medium' }, { value: 'hard', label: 'Hard' }]} /></div></>}
          {kind === 'compare' && <div><label className="label">Method</label><Select value={method} onChange={setMethod} options={METHODS} /></div>}
        </div>
        <Button variant="primary" loading={loading} onClick={go} icon={Wand2}>Run</Button>
        {loading && <Dots />}
        {out?.compare && (
          <Card className="p-4">
            <div className="label">Similarity</div>
            <div className="space-y-3">{out.compare.pairs.map((p, i) => (
              <div key={i} className="rounded-xl border p-3 text-sm" style={{ borderColor: 'var(--line)' }}>
                <div className="mb-2 font-medium">{p.a} and {p.b}</div>
                {p.tfidf_cosine != null && <Bar label="Keyword match" value={p.tfidf_cosine} />}
                {p.semantic_cosine != null && <div className="mt-2"><Bar label="Meaning match" value={p.semantic_cosine} /></div>}
                {p.shared_terms?.length > 0 && <div className="mt-3 flex flex-wrap gap-1">{p.shared_terms.map((t) => <Badge key={t}>{t}</Badge>)}</div>}
              </div>))}</div>
          </Card>)}
        {out?.err && <Note tone="warn">{out.err}</Note>}
        {out?.md && <Card className="p-5"><Markdown>{out.md}</Markdown></Card>}
      </div>
    </Drawer>
  )
}

/* ---------------- upload zone ---------------- */
function UploadZone({ onUploaded }) {
  const { toast } = useApp()
  const [drag, setDrag] = useState(false)
  const [queue, setQueue] = useState([])
  const [category, setCategory] = useState('Uncategorized')
  const [rejected, setRejected] = useState([])
  const inputRef = useRef(null)

  const start = async (list) => {
    const files = [...list]
    if (!files.length) return
    const entry = { id: Math.random().toString(36).slice(2), names: files.map((f) => f.name), progress: 0 }
    setQueue((q) => [...q, entry])
    try {
      const r = await api.uploadDocuments(files, category, (p) => setQueue((q) => q.map((x) => (x.id === entry.id ? { ...x, progress: p } : x))))
      setRejected((x) => [...x, ...r.rejected])
      if (r.accepted.length) toast(`${r.accepted.length} file(s) uploaded`, 'success')
      onUploaded()
    } catch (e) { toast(errMsg(e), 'error') }
    setTimeout(() => setQueue((q) => q.filter((x) => x.id !== entry.id)), 1200)
  }

  return (
    <div>
      <motion.div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); start(e.dataTransfer.files) }}
        onClick={() => inputRef.current?.click()}
        animate={{ scale: drag ? 1.01 : 1 }} transition={{ duration: 0.25, ease: EASE }}
        className={cx('relative cursor-pointer overflow-hidden rounded-2xl border border-dashed p-10 text-center transition-colors duration-300')}
        style={{ borderColor: drag ? 'rgba(101,163,13,.95)' : 'rgba(132,204,22,.5)', background: drag ? 'rgba(163,230,53,.16)' : 'var(--surface)' }}>
        <input ref={inputRef} type="file" multiple accept={ACCEPT} hidden onChange={(e) => { start(e.target.files); e.target.value = '' }} />
        <motion.div animate={{ y: drag ? -6 : [0, -5, 0] }} transition={drag ? { duration: 0.2 } : { duration: 4, repeat: Infinity, ease: 'easeInOut' }}
          className="mx-auto mb-4 w-fit text-brand-500"><UploadCloud size={34} strokeWidth={1.2} /></motion.div>
        <div className="font-display text-2xl font-semibold">Drop files here or <span className="gradient-text">browse</span></div>
        <div className="mt-4 flex items-center justify-center gap-2" onClick={(e) => e.stopPropagation()}>
          <span className="label !mb-0">Category</span>
          <input className="input !w-44 !py-1" value={category} onChange={(e) => setCategory(e.target.value)} />
        </div>
      </motion.div>
      <AnimatePresence>
        {queue.map((q) => (
          <motion.div key={q.id} initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }} className="mt-2 overflow-hidden">
            <div className="card p-3 text-sm"><div className="mb-2 flex justify-between"><span className="truncate">{q.names.join(', ')}</span><span className="muted">{q.progress}%</span></div><Progress value={q.progress} /></div>
          </motion.div>))}
      </AnimatePresence>
      {rejected.length > 0 && (
        <div className="mt-2 space-y-1">{rejected.map((r, i) => (
          <div key={i} className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-400">
            <X size={14} /><b>{r.filename}</b> {r.reason}
            <button className="ml-auto text-xs underline" onClick={() => setRejected((x) => x.filter((_, j) => j !== i))}>Dismiss</button></div>))}</div>)}
    </div>
  )
}

/* ---------------- page ---------------- */
export default function Documents() {
  const { toast } = useApp()
  const [view, setView] = useState('grid')
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [category, setCategory] = useState('')
  const [ftype, setFtype] = useState('')
  const [selected, setSelected] = useState([])
  const [open, setOpen] = useState(null)
  const [intel, setIntel] = useState(false)
  const dq = useDebounced(q)
  const params = useMemo(() => ({ q: dq || undefined, status: status || undefined, category: category || undefined, file_type: ftype || undefined }), [dq, status, category, ftype])
  const { data, loading, error, reload } = useAsync(() => api.documents(params), [params])
  const all = useAsync(() => api.documents({}), [])
  const docs = data?.documents || []
  const refresh = useCallback(() => { reload(); all.reload() }, [reload, all])
  const active = docs.some((d) => d.status === 'processing' || d.status === 'queued')
  usePolling(reload, 2500, active)

  const categories = useMemo(() => [...new Set((all.data?.documents || []).map((d) => d.category))], [all.data])
  const types = useMemo(() => [...new Set((all.data?.documents || []).map((d) => d.file_type))], [all.data])
  const toggle = (id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))
  const del = async (d) => {
    if (!window.confirm(`Delete "${d.filename}"?`)) return
    try { await api.deleteDocument(d.id); toast('Deleted', 'success'); setSelected((s) => s.filter((x) => x !== d.id)); refresh() } catch (e) { toast(errMsg(e), 'error') }
  }
  const selDocs = docs.filter((d) => selected.includes(d.id))

  return (
    <PageWrap>
      <PageHeader title="Documents"
        actions={<Button icon={Wand2} variant="primary" disabled={!selDocs.some((d) => d.status === 'processed')} onClick={() => setIntel(true)}>Study tools{selected.length ? ` (${selected.length})` : ''}</Button>} />
      <UploadZone onUploaded={refresh} />

      <div className="my-6 flex flex-wrap items-center gap-2">
        <div className="relative min-w-[200px] flex-1"><Search size={15} strokeWidth={1.5} className="muted absolute left-3 top-3" /><input className="input !pl-9" placeholder="Search files" value={q} onChange={(e) => setQ(e.target.value)} /></div>
        <Select className="!w-36" value={status} onChange={setStatus} options={[{ value: '', label: 'Any status' }, { value: 'processed', label: 'Ready' }, { value: 'processing', label: 'Processing' }, { value: 'queued', label: 'Queued' }, { value: 'failed', label: 'Failed' }]} />
        <Select className="!w-40" value={category} onChange={setCategory} options={[{ value: '', label: 'Any category' }, ...categories]} />
        <Select className="!w-32" value={ftype} onChange={setFtype} options={[{ value: '', label: 'Any type' }, ...types]} />
        <div className="flex rounded-xl border p-0.5" style={{ borderColor: 'var(--line)' }}>
          {[['grid', LayoutGrid], ['table', List]].map(([k, I]) => (
            <button key={k} onClick={() => setView(k)} aria-label={k} className={cx('relative rounded-[10px] p-1.5 transition-colors', view === k ? 'text-[#142003]' : 'muted')}>
              {view === k && <motion.span layoutId="view-pill" className="lime-fill absolute inset-0 rounded-[10px]" />}<I size={16} strokeWidth={1.6} className="relative" /></button>))}
        </div>
      </div>
      <ErrorNote onRetry={reload}>{error}</ErrorNote>

      {loading && !data ? <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-44" />)}</div>
        : docs.length === 0 ? <Card><Empty icon={FileText} title="No documents" /></Card>
          : view === 'grid' ? (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <AnimatePresence>
                {docs.map((d, i) => (
                  <motion.div layout key={d.id} initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.96 }}
                    transition={{ duration: 0.5, delay: Math.min(i, 9) * 0.06, ease: EASE }}
                    className={cx('card card-hover cursor-pointer p-5', selected.includes(d.id) && '!border-brand-500 shadow-glow')} onClick={() => setOpen(d.id)}>
                    <div className="mb-3 flex items-start gap-2">
                      <button className="mt-0.5 text-brand-500" aria-label="Select" onClick={(e) => { e.stopPropagation(); toggle(d.id) }}>{selected.includes(d.id) ? <CheckSquare size={17} strokeWidth={1.5} /> : <Square size={17} strokeWidth={1.5} className="muted" />}</button>
                      <div className="min-w-0 flex-1"><div className="truncate font-medium">{d.filename}</div><div className="muted text-xs">{fmtBytes(d.size_bytes)} · {timeAgo(d.created_at)}</div></div>
                      <Badge>{d.file_type}</Badge>
                    </div>
                    <p className="muted mb-4 line-clamp-3 min-h-[3.75rem] text-xs leading-5">{d.status === 'failed' ? d.error : d.preview || 'Processing'}</p>
                    {(d.status === 'processing' || d.status === 'queued') && <Progress value={d.progress} className="mb-3" />}
                    <div className="flex flex-wrap items-center gap-1.5"><StatusBadge d={d} />{d.category !== 'Uncategorized' && <Badge className="!bg-transparent border" >{d.category}</Badge>}
                      <button className="muted ml-auto transition hover:text-rose-400" aria-label="Delete" onClick={(e) => { e.stopPropagation(); del(d) }}><Trash2 size={15} strokeWidth={1.5} /></button></div>
                  </motion.div>))}
              </AnimatePresence>
            </div>
          ) : (
            <Card className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="muted border-b text-left" style={{ borderColor: 'var(--line)' }}>{['', 'File', 'Type', 'Category', 'Status', 'Pages', 'Words', 'Size', ''].map((h, i) => <th key={i} className="label !mb-0 px-3 py-3">{h}</th>)}</tr></thead>
                <tbody>{docs.map((d) => (
                  <tr key={d.id} className="cursor-pointer border-b transition-colors hover:bg-brand-500/8" style={{ borderColor: 'var(--line)' }} onClick={() => setOpen(d.id)}>
                    <td className="px-3 py-3" onClick={(e) => { e.stopPropagation(); toggle(d.id) }}>{selected.includes(d.id) ? <CheckSquare size={16} strokeWidth={1.5} className="text-brand-500" /> : <Square size={16} strokeWidth={1.5} className="muted" />}</td>
                    <td className="max-w-[260px] truncate px-3 py-3 font-medium">{d.filename}</td><td className="px-3 py-3">{d.file_type}</td><td className="px-3 py-3">{d.category}</td>
                    <td className="px-3 py-3"><StatusBadge d={d} /></td><td className="px-3 py-3 tabular-nums">{d.page_count}</td><td className="px-3 py-3 tabular-nums">{fmtNum(d.word_count)}</td>
                    <td className="px-3 py-3">{fmtBytes(d.size_bytes)}</td>
                    <td className="px-3 py-3"><button className="muted transition hover:text-rose-400" aria-label="Delete" onClick={(e) => { e.stopPropagation(); del(d) }}><Trash2 size={15} strokeWidth={1.5} /></button></td>
                  </tr>))}</tbody>
              </table>
            </Card>)}

      {open && <DocDetail id={open} onClose={() => setOpen(null)} onChanged={refresh} categories={categories} />}
      {intel && <IntelPanel ids={selDocs.filter((d) => d.status === 'processed').map((d) => d.id)} names={selDocs.map((d) => d.filename)} onClose={() => setIntel(false)} />}
    </PageWrap>
  )
}
