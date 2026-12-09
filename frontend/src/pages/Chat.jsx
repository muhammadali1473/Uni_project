import { useCallback, useEffect, useRef, useState } from 'react'
import { useLocation, useParams } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { BookOpen, Check, ExternalLink, FileText, Globe, Layers, PanelRight, Paperclip, RefreshCw, Send, SlidersHorizontal, Square } from 'lucide-react'
import Markdown, { CopyButton } from '../components/Markdown'
import { Badge, Button, Dots, Note, Select } from '../components/ui'
import { LogoMark } from '../layouts/AppLayout'
import { useApp } from '../context/AppContext'
import { useAsync } from '../hooks/useAsync'
import { api, errMsg, streamChat } from '../services/api'
import { cx } from '../components/ui'

const EASE = [0.22, 1, 0.36, 1]
const MODES = [
  { id: 'document', label: 'Documents', icon: FileText },
  { id: 'web', label: 'Web', icon: Globe },
  { id: 'combined', label: 'Both', icon: Layers },
]
const MAX_MESSAGE = 8000 // matches the backend's ChatRequest limit
const SUGGESTIONS = [
  'Summarise my documents',
  'Compare the main topics',
  'List the key definitions',
  'Write 5 exam questions',
]

function SourceCard({ s, active }) {
  const [open, setOpen] = useState(false)
  return (
    <motion.div layout initial={{ opacity: 0, x: 14 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.4, delay: Math.min(s.index, 6) * 0.05, ease: EASE }}
      id={`src-${s.index}`} className={cx('rounded-xl border p-3.5 text-sm transition', active && 'shadow-glow')}
      style={{ borderColor: active ? 'rgba(101,163,13,.8)' : 'var(--line)' }}>
      <div className="mb-1.5 flex items-center gap-2">
        <span className="cite !mx-0">{s.index}</span>
        {s.type === 'web' ? (
          <a href={s.url} target="_blank" rel="noreferrer" className="flex min-w-0 items-center gap-1 font-medium text-brand-500 hover:underline">
            <span className="truncate">{s.title || s.url}</span><ExternalLink size={12} className="shrink-0" /></a>
        ) : (
          <a href={`${api.fileUrl(s.document_id)}${s.page ? `#page=${s.page}` : ''}`} target="_blank" rel="noreferrer" title="Open the original file"
            className="flex min-w-0 flex-1 items-center gap-1 font-medium text-brand-500 hover:underline">
            <span className="truncate">{s.filename}{s.page ? ` · p.${s.page}` : ''}</span><ExternalLink size={12} className="shrink-0" /></a>
        )}
        {s.type === 'document' && <Badge className="shrink-0">{(s.similarity * 100).toFixed(0)}%</Badge>}
        {s.type === 'web' && <Badge className="shrink-0">Web</Badge>}
      </div>
      <p className={cx('muted text-xs leading-5', !open && 'line-clamp-4')}>{s.snippet}</p>
      {s.snippet?.length > 180 && (
        <button className="mt-1.5 text-xs font-medium text-brand-500 hover:underline" onClick={() => setOpen((o) => !o)}>{open ? 'Show less' : 'Show more'}</button>
      )}
    </motion.div>
  )
}

function Message({ m, last, onRegenerate, onCite, busy }) {
  const user = m.role === 'user'
  return (
    <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45, ease: EASE }} className={cx('flex gap-3', user && 'justify-end')}>
      {!user && <div className="mt-1 shrink-0"><LogoMark size={26} /></div>}
      <div className={cx('max-w-[88%] min-w-0', user && 'lime-fill rounded-2xl rounded-tr-sm px-4 py-2.5 font-medium text-[#142003]')}
        style={user ? { boxShadow: '0 8px 22px -12px rgba(101,163,13,.6)' } : undefined}>
        {user ? (
          <>
            {m.files?.length > 0 && (
              <div className="mb-2 flex flex-wrap gap-1.5">
                {m.files.map((f) => (
                  <a key={f.id} href={api.fileUrl(f.id)} target="_blank" rel="noreferrer" title="Open file"
                    className="flex max-w-full items-center gap-1.5 rounded-lg bg-white/60 px-2.5 py-1.5 text-xs font-medium hover:bg-white/80">
                    <FileText size={14} strokeWidth={1.7} className="shrink-0" /><span className="truncate">{f.filename}</span>
                  </a>
                ))}
              </div>
            )}
            <p className="whitespace-pre-wrap text-[15px]">{m.content}</p>
          </>
        ) : (
          <>
            {m.notes?.map((n, i) => <div key={i} className="mb-2"><Note tone="warn">{n}</Note></div>)}
            {m.content ? <Markdown streaming={m.streaming} onCite={onCite}>{m.content}</Markdown>
              : m.streaming && <div className="py-2"><Dots /></div>}
            {!m.streaming && m.content && (
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <CopyButton text={m.content} />
                {last && <Button className="!px-2 !py-1 text-xs" icon={RefreshCw} onClick={onRegenerate} disabled={busy}>Regenerate</Button>}
                {m.sources?.length > 0 && <span className="muted text-xs">{m.sources.length} source{m.sources.length > 1 ? 's' : ''}</span>}
              </div>
            )}
          </>
        )}
      </div>
    </motion.div>
  )
}

export default function Chat({ assistant }) {
  const { id: routeId } = useParams()
  const location = useLocation()
  const { toast } = useApp()
  const [messages, setMessages] = useState([])
  const [convId, setConvId] = useState(routeId || null)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [mode, setMode] = useState(assistant ? 'combined' : 'document')
  const [up, setUp] = useState(null) // upload status only: {name, pct, phase, msg}
  const [style, setStyle] = useState('')
  const [instructions, setInstructions] = useState('')
  const [topK, setTopK] = useState(6)
  const [threshold, setThreshold] = useState(0.2)
  const [showOpts, setShowOpts] = useState(false)
  const [showSources, setShowSources] = useState(true)
  const [activeSrc, setActiveSrc] = useState(null)
  const abortRef = useRef(null)
  const scrollRef = useRef(null)
  const fileRef = useRef(null)

  const styles = useAsync(api.styles)
  const research = useAsync(api.researchStatus)

  // reset on "New chat" / load existing conversation
  useEffect(() => {
    setError(null)
    if (routeId) {
      setConvId(routeId)
      api.conversation(routeId).then((c) => {
        setMode(c.mode || 'document')
        setMessages(c.messages.map((m) => ({ role: m.role, content: m.content, sources: m.sources, notes: m.meta?.notes })))
      }).catch((e) => setError(errMsg(e)))
    } else {
      setConvId(null); setMessages([])
      setMode(assistant ? 'combined' : 'document')
    }
  }, [routeId, location.state?.fresh, assistant])

  useEffect(() => { const el = scrollRef.current; if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' }) }, [messages])

  const lastSources = [...messages].reverse().find((m) => m.role === 'assistant' && m.sources?.length)?.sources || []

  const run = useCallback(async (text, regenerate = false, files = []) => {
    setBusy(true); setError(null)
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setMessages((prev) => {
      const base = regenerate && prev.at(-1)?.role === 'assistant' ? prev.slice(0, -1) : [...prev, { role: 'user', content: text, files }]
      return [...base, { role: 'assistant', content: '', streaming: true, sources: [] }]
    })
    const patchLast = (fn) => setMessages((prev) => prev.map((m, i) => (i === prev.length - 1 ? fn(m) : m)))
    await streamChat({
      message: text, conversation_id: convId, mode, regenerate,
      style: style || null, instructions: instructions || null, top_k: Number(topK), threshold: Number(threshold),
    }, {
      signal: ctrl.signal,
      onMeta: (ev) => {
        if (ev.conversation_id && !convId) { setConvId(ev.conversation_id); window.history.replaceState(null, '', `/chat/${ev.conversation_id}`) }
        patchLast((m) => ({ ...m, sources: ev.sources, notes: ev.notes }))
      },
      onToken: (t) => patchLast((m) => ({ ...m, content: m.content + t })),
      onDone: () => patchLast((m) => ({ ...m, streaming: false })),
      onError: (msg) => { setError(msg); patchLast((m) => ({ ...m, streaming: false })) },
    })
    patchLast((m) => ({ ...m, streaming: false }))
    setBusy(false)
  }, [convId, mode, style, instructions, topK, threshold])

  const send = (text = input) => {
    const t = text.trim()
    if (!t || busy) return
    if (t.length > MAX_MESSAGE) {
      setError(`That message is ${t.length.toLocaleString()} characters; the limit is ${MAX_MESSAGE.toLocaleString()}. To ask about a long text, save it as a .txt file and attach it with the paperclip, then ask your question.`)
      return
    }
    setInput('')
    // attached files move from the composer into the message, shown above the question
    const files = up?.phase === 'ready' ? (up.files || []).map((f) => ({ id: f.id, filename: f.filename })) : []
    setUp((u) => (u && (u.phase === 'ready' || u.phase === 'failed') ? null : u))
    run(t, false, files)
  }
  const regenerate = () => {
    const lastUser = [...messages].reverse().find((m) => m.role === 'user')
    if (lastUser && convId) run(lastUser.content, true)
  }
  const stop = () => abortRef.current?.abort()

  const upload = async (files) => {
    if (!files?.length) return
    const list = [...files]
    const name = list.length > 1 ? `${list[0].name} +${list.length - 1}` : list[0].name
    setUp({ name, pct: 0, phase: 'uploading' })
    try {
      const r = await api.uploadDocuments(list, 'Uncategorized', (pct) => setUp((u) => u && { ...u, pct }))
      if (!r.accepted.length) {
        setUp({ name, pct: 100, phase: 'failed', msg: r.rejected[0]?.reason || 'Not accepted' })
        return
      }
      setUp({ name, pct: 100, phase: 'processing', files: r.accepted })
      let state = 'processing'
      for (let i = 0; i < 80 && state === 'processing'; i += 1) {
        await new Promise((res) => setTimeout(res, 1500))
        const ds = await Promise.all(r.accepted.map((d) => api.document(d.id).catch(() => null)))
        if (ds.every((d) => d && ['processed', 'failed'].includes(d.status))) state = ds.some((d) => d.status === 'failed') ? 'failed' : 'ready'
      }
      setUp({ name, pct: 100, phase: state === 'ready' ? 'ready' : 'failed', msg: state === 'ready' ? '' : 'Could not read this file', files: r.accepted })
    } catch (e) {
      setUp({ name, pct: 0, phase: 'failed', msg: errMsg(e) })
    }
  }

  const webMissing = mode !== 'document' && research.data && !research.data.web_search_configured
  const empty = messages.length === 0

  return (
    <div className="flex h-full min-h-0">
      <div className="flex min-w-0 flex-1 flex-col">
        <div ref={scrollRef} className="scroll-thin flex-1 overflow-y-auto px-5 py-8 md:px-10">
          <div className="mx-auto max-w-3xl space-y-7">
            {empty ? (
              <div className="relative pt-10 text-center md:pt-20"><div className="spot-hero" />
                <motion.div animate={{ y: [0, -8, 0] }} transition={{ duration: 6, repeat: Infinity, ease: 'easeInOut' }} className="mx-auto mb-6 w-fit"><LogoMark size={64} /></motion.div>
                <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, ease: EASE }}
                  className="font-display text-5xl font-semibold md:text-6xl">Ask <span className="gradient-text">anything</span></motion.h1>
                <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }} className="muted mt-3 text-base">Answers come from your documents.</motion.p>
                <div className="mx-auto mt-10 grid max-w-xl gap-3 sm:grid-cols-2">
                  {SUGGESTIONS.map((s, i) => (
                    <motion.button key={s} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.35 + i * 0.08, duration: 0.5, ease: EASE }}
                      onClick={() => send(s)} className="card card-hover px-4 py-3.5 text-left text-sm">{s}</motion.button>
                  ))}
                </div>
              </div>
            ) : messages.map((m, i) => (
              <Message key={i} m={m} last={i === messages.length - 1} busy={busy} onRegenerate={regenerate}
                onCite={(n) => { setShowSources(true); setActiveSrc(n); setTimeout(() => document.getElementById(`src-${n}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 50) }} />
            ))}
            {error && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-400">
                {error}{/XAI_API_KEY|Grok|xAI/i.test(error) && <div className="muted mt-1 text-xs">Check the AI key in backend/.env.</div>}
              </div>
            )}
          </div>
        </div>

        <div className="border-t px-5 py-4 md:px-10" style={{ borderColor: 'var(--line)', background: 'var(--bg)' }}>
          <div className="mx-auto max-w-3xl">
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <div className="flex rounded-xl border p-0.5" style={{ borderColor: 'var(--line)' }}>
                {MODES.map((m) => (
                  <button key={m.id} onClick={() => setMode(m.id)}
                    className={cx('relative flex items-center gap-1.5 rounded-[10px] px-3 py-1.5 text-xs font-medium transition-colors', mode === m.id ? 'text-[#142003]' : 'muted hover:text-current')}>
                    {mode === m.id && <motion.span layoutId="mode-pill" transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                      className="lime-fill absolute inset-0 rounded-[10px]" style={{ boxShadow: '0 6px 18px -8px rgba(101,163,13,.7)' }} />}
                    <span className="relative flex items-center gap-1.5"><m.icon size={13} strokeWidth={1.7} />{m.label}</span>
                  </button>))}
              </div>
              <Button className="!px-3 !py-1.5 text-xs" icon={SlidersHorizontal} onClick={() => setShowOpts((v) => !v)}>Options</Button>
              <div className="flex-1" />
              <Button className="!px-3 !py-1.5 text-xs" icon={PanelRight} onClick={() => setShowSources((v) => !v)}>Sources</Button>
            </div>
            {webMissing && <div className="mb-2"><Note tone="warn">Web search is not set up.</Note></div>}
            <AnimatePresence>
              {showOpts && (
                <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
                  <div className="card mb-3 grid gap-4 p-4 md:grid-cols-2">
                    <div><label className="label">Style</label>
                      <Select value={style} onChange={setStyle} options={[{ value: '', label: 'Default' }, ...Object.keys(styles.data?.styles || {}).map((k) => ({ value: k, label: styles.data.styles[k] }))]} /></div>
                    <div><label className="label">Instructions</label>
                      <input className="input" placeholder="e.g. Keep it short" value={instructions} onChange={(e) => setInstructions(e.target.value)} maxLength={1500} /></div>
                    <div><label className="label">Passages: {topK}</label><input type="range" min="1" max="20" value={topK} onChange={(e) => setTopK(e.target.value)} className="w-full" /></div>
                    <div><label className="label">Strictness: {Number(threshold).toFixed(2)}</label><input type="range" min="0" max="0.8" step="0.05" value={threshold} onChange={(e) => setThreshold(e.target.value)} className="w-full" /></div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
            <AnimatePresence>
              {up && (
                <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }} transition={{ duration: 0.3, ease: EASE }}
                  className="card mb-2 overflow-hidden px-4 py-2.5">
                  <div className="flex items-center gap-2.5 text-sm">
                    {up.phase === 'ready' ? <Check size={15} strokeWidth={2} className="text-brand-500" /> : <Paperclip size={15} strokeWidth={1.6} className="text-brand-500" />}
                    <span className="min-w-0 flex-1 truncate">{up.name}</span>
                    <span className="muted text-xs">
                      {up.phase === 'uploading' && `Uploading ${up.pct}%`}
                      {up.phase === 'processing' && 'Processing'}
                      {up.phase === 'ready' && 'Ready - saved in Documents, ask away'}
                      {up.phase === 'failed' && (up.msg || 'Failed')}
                    </span>
                    {(up.phase === 'ready' || up.phase === 'failed') && (
                      <button className="muted rounded px-1.5 text-base leading-none hover:text-current" title="Dismiss" onClick={() => setUp(null)}>&times;</button>
                    )}
                  </div>
                  {(up.phase === 'uploading' || up.phase === 'processing') && (
                    <div className="mt-2 h-[3px] w-full overflow-hidden rounded-full" style={{ background: 'var(--line)' }}>
                      {up.phase === 'uploading'
                        ? <motion.div className="h-full rounded-full" animate={{ width: `${up.pct}%` }} transition={{ duration: 0.2 }} style={{ background: 'linear-gradient(90deg,#d9f99d,#84cc16)' }} />
                        : <motion.div className="h-full w-1/3 rounded-full" animate={{ x: ['-100%', '300%'] }} transition={{ duration: 1.3, repeat: Infinity, ease: 'easeInOut' }} style={{ background: 'linear-gradient(90deg,#d9f99d,#84cc16)' }} />}
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
            <div className="card flex items-end gap-2 p-2 transition focus-within:border-brand-500/60 focus-within:shadow-glow">
              <input ref={fileRef} type="file" multiple hidden onChange={(e) => { upload(e.target.files); e.target.value = '' }} />
              <button className="btn-ghost !border-transparent !p-2" title="Add documents" onClick={() => fileRef.current?.click()}><Paperclip size={17} strokeWidth={1.5} /></button>
              <textarea rows={1} value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask a question"
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }}
                className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-sm outline-none placeholder:opacity-60" />
              {busy ? <Button variant="danger" icon={Square} onClick={stop}>Stop</Button>
                : <Button variant="primary" icon={Send} onClick={() => send()} disabled={!input.trim()}>Send</Button>}
            </div>
          </div>
        </div>
      </div>

      <AnimatePresence>
        {showSources && (
          <motion.aside initial={{ opacity: 0, width: 0 }} animate={{ opacity: 1, width: 320 }} exit={{ opacity: 0, width: 0 }} transition={{ duration: 0.35, ease: EASE }}
            className="scroll-thin hidden shrink-0 overflow-y-auto overflow-x-hidden border-l xl:block" style={{ borderColor: 'var(--line)', background: 'var(--surface)' }}>
            <div className="w-80 p-5">
              <div className="mb-4 flex items-center gap-2"><BookOpen size={14} strokeWidth={1.6} className="text-brand-500" /><span className="label !mb-0">Sources</span></div>
              {lastSources.length === 0 ? <p className="muted text-sm">Sources appear here.</p>
                : <div className="space-y-2.5">{lastSources.map((s) => <SourceCard key={s.index} s={s} active={activeSrc === s.index} />)}</div>}
            </div>
          </motion.aside>
        )}
      </AnimatePresence>
    </div>
  )
}
