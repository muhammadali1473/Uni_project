import { useState } from 'react'
import { Link } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { ExternalLink, Globe, MessageSquare, Search, Trash2 } from 'lucide-react'
import { PageWrap } from '../layouts/AppLayout'
import { Badge, Button, Card, Empty, ErrorNote, Note, PageHeader, Reveal, Skeleton } from '../components/ui'
import Markdown from '../components/Markdown'
import { useApp } from '../context/AppContext'
import { useAsync } from '../hooks/useAsync'
import { api, errMsg } from '../services/api'
import { MODE_LABEL, timeAgo } from '../utils/format'

export default function History() {
  const { toast } = useApp()
  const conv = useAsync(api.conversations)
  const status = useAsync(api.researchStatus)
  const [query, setQuery] = useState('')
  const [synth, setSynth] = useState(true)
  const [loading, setLoading] = useState(false)
  const [res, setRes] = useState(null)

  const search = async () => {
    if (query.trim().length < 2) return
    setLoading(true); setRes(null)
    try { setRes(await api.researchSearch({ query, max_results: 6, synthesize: synth })) } catch (e) { toast(errMsg(e), 'error') } finally { setLoading(false) }
  }
  const del = async (id) => {
    if (!window.confirm('Delete this chat?')) return
    try { await api.deleteConversation(id); conv.reload() } catch (e) { toast(errMsg(e), 'error') }
  }
  const list = conv.data?.conversations || []
  const ready = status.data?.web_search_configured

  return (
    <PageWrap>
      <PageHeader title="History" />
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="lg:col-span-3">
          <div className="label">Chats</div>
          <ErrorNote onRetry={conv.reload}>{conv.error}</ErrorNote>
          {conv.loading && !conv.data ? <div className="space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-[72px]" />)}</div>
            : list.length === 0 ? <Card><Empty icon={MessageSquare} title="No chats yet"><Link to="/chat" className="btn-primary mt-3"><span className="relative">Start a chat</span></Link></Empty></Card>
              : (
                <div className="space-y-3">
                  <AnimatePresence initial>
                    {list.map((c, i) => (
                      <motion.div key={c.id} layout initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, x: 30 }}
                        transition={{ duration: 0.45, delay: Math.min(i, 8) * 0.05, ease: [0.22, 1, 0.36, 1] }}>
                        <Card className="card-hover flex items-center gap-4 p-4">
                          <Link to={`/chat/${c.id}`} className="flex min-w-0 flex-1 items-center gap-4">
                            <MessageSquare size={17} strokeWidth={1.4} className="shrink-0 text-brand-500" />
                            <div className="min-w-0"><div className="truncate font-medium">{c.title}</div><div className="muted text-xs">{c.message_count} messages · {timeAgo(c.updated_at)}</div></div>
                          </Link>
                          <Badge>{MODE_LABEL[c.mode] || c.mode}</Badge>
                          <button className="muted transition hover:text-rose-400" onClick={() => del(c.id)} aria-label="Delete chat"><Trash2 size={16} strokeWidth={1.5} /></button>
                        </Card>
                      </motion.div>
                    ))}
                  </AnimatePresence>
                </div>)}
        </div>

        <Reveal delay={0.15} className="lg:col-span-2">
          <div className="mb-2 flex items-center justify-between"><span className="label !mb-0 flex items-center gap-2"><Globe size={13} strokeWidth={1.6} />Web search</span>
            {status.data && <Badge className={ready ? '!bg-emerald-500/12 !text-emerald-500' : ''}>{ready ? 'Ready' : 'Not set up'}</Badge>}</div>
          <Card className="p-5">
            <div className="flex gap-2"><input className="input" placeholder="Search the web" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && search()} />
              <Button variant="primary" icon={Search} loading={loading} onClick={search}>Search</Button></div>
            <label className="mt-3 flex cursor-pointer items-center gap-2 text-sm"><input type="checkbox" checked={synth} onChange={(e) => setSynth(e.target.checked)} />Write a summary</label>
            {res && (
              <div className="mt-5 space-y-3">
                {!res.performed && <Note tone="warn">No search was run.</Note>}
                {res.synthesis && <Card className="p-4"><Markdown>{res.synthesis}</Markdown></Card>}
                {res.synthesis_error && <Note tone="warn">{res.synthesis_error}</Note>}
                {res.results.map((r, i) => (
                  <motion.a key={i} href={r.url} target="_blank" rel="noreferrer" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.06 }}
                    className="card-hover block rounded-xl border p-3 text-sm" style={{ borderColor: 'var(--line)' }}>
                    <div className="flex items-center gap-1 font-medium text-brand-500"><span className="cite !mx-0">{i + 1}</span><span className="truncate">{r.title}</span><ExternalLink size={12} className="shrink-0" /></div>
                    <div className="muted truncate text-xs">{r.url}</div><p className="muted mt-1 line-clamp-3 text-xs">{r.snippet}</p></motion.a>))}
              </div>)}
          </Card>
        </Reveal>
      </div>
    </PageWrap>
  )
}
