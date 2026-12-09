import { Link } from 'react-router-dom'
import { Bar as RBar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertTriangle, CheckCircle2, Cpu, Database, FileText, Layers, MessageSquare, Sparkles, Upload } from 'lucide-react'
import { motion } from 'framer-motion'
import { PageWrap } from '../layouts/AppLayout'
import { Badge, Card, Empty, ErrorNote, PageHeader, Reveal, Skeleton, StatCard } from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import { CHART_COLORS, timeAgo, toChartData } from '../utils/format'

export function Integrations({ d }) {
  const i = d?.integrations
  const rows = i ? [
    ['AI model', i.grok, i.grok ? i.grok_model : null],
    ['Web search', i.web_search, null],
    ['Scanned files', i.ocr?.available, null],
  ] : []
  return (
    <div className="space-y-2.5">
      {rows.map(([n, ok, sub], idx) => (
        <motion.div key={n} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.5 + idx * 0.1, duration: 0.5 }}
          className="flex items-center justify-between rounded-xl border px-4 py-3 text-sm" style={{ borderColor: 'var(--line)' }}>
          <div><div className="font-medium">{n}</div>{sub && <div className="muted text-xs">{sub}</div>}</div>
          <Badge className={ok ? '!bg-emerald-500/12 !text-emerald-500' : '!bg-brand-500/10 !text-brand-500'}>{ok ? 'Ready' : 'Not set up'}</Badge>
        </motion.div>
      ))}
    </div>
  )
}

export const ChartTooltip = {
  contentStyle: { background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 12, fontSize: 12, color: 'var(--fg)' },
  cursor: { fill: 'rgba(132,204,22,.10)' },
}

export default function Dashboard() {
  const { data: d, loading, error, reload } = useAsync(api.dashboard)
  const L = loading && !d
  const inProgress = d?.processing_documents
  return (
    <PageWrap>
      <PageHeader title={<>Welcome <span className="gradient-text">back</span></>}
        actions={<Link to="/documents" className="btn-primary"><Upload size={16} strokeWidth={1.6} /><span className="relative">Upload</span></Link>} />
      <ErrorNote onRetry={reload}>{error}</ErrorNote>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        <StatCard delay={0.05} loading={L} icon={FileText} label="Documents" value={d?.total_documents} sub={d ? `${d.total_words.toLocaleString()} words` : ''} />
        <StatCard delay={0.12} loading={L} icon={Layers} label="Sections" value={d?.total_chunks} />
        <StatCard delay={0.19} loading={L} icon={CheckCircle2} label="Ready" value={d?.processed_documents} sub={inProgress ? `${inProgress} in progress` : ''} />
        <StatCard delay={0.26} loading={L} icon={AlertTriangle} label="Failed" value={d?.failed_documents} />
        <StatCard delay={0.33} loading={L} icon={Cpu} label="Search model" value={d?.embedding_model?.split('/').pop().replace(/^all-/, '').replace(/-v\d+$/, '')} />
        <StatCard delay={0.4} loading={L} icon={Database} label="Search index" value={d?.vector_store?.vectors} sub="items" />
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-3">
        <Reveal delay={0.35} className="lg:col-span-2">
          <Card className="h-full p-6">
            <div className="label">Uploads</div>
            {L ? <Skeleton className="h-56" /> : d?.uploads_per_day?.length ? (
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={d.uploads_per_day}>
                  <defs>
                    <linearGradient id="limebar" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#bef264" /><stop offset="100%" stopColor="#65a30d" />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="2 6" stroke="var(--line)" vertical={false} />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: 'var(--muted)' }} axisLine={false} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: 'var(--muted)' }} axisLine={false} tickLine={false} />
                  <Tooltip {...ChartTooltip} />
                  <RBar dataKey="count" fill="url(#limebar)" radius={[6, 6, 0, 0]} maxBarSize={56} animationDuration={900} />
                </BarChart>
              </ResponsiveContainer>
            ) : <Empty icon={Upload} title="No uploads yet" />}
          </Card>
        </Reveal>
        <Reveal delay={0.42}>
          <Card className="h-full p-6">
            <div className="label">File types</div>
            {L ? <Skeleton className="h-56" /> : Object.keys(d?.by_file_type || {}).length ? (
              <ResponsiveContainer width="100%" height={230}>
                <PieChart>
                  <Pie data={toChartData(d.by_file_type)} dataKey="value" nameKey="name" innerRadius={56} outerRadius={88} paddingAngle={3} stroke="none" animationDuration={900}>
                    {toChartData(d.by_file_type).map((_, i) => <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />)}
                  </Pie>
                  <Tooltip {...ChartTooltip} />
                </PieChart>
              </ResponsiveContainer>
            ) : <Empty title="No documents" />}
          </Card>
        </Reveal>
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-3">
        <Reveal delay={0.5} className="lg:col-span-1">
          <Card className="h-full p-6">
            <div className="mb-3 flex items-center justify-between"><span className="label !mb-0">Recent chats</span>
              <Link to="/history" className="text-xs text-brand-500 hover:underline">View all</Link></div>
            {d?.recent_conversations?.length ? (
              <div className="space-y-0.5">
                {d.recent_conversations.map((c) => (
                  <Link key={c.id} to={`/chat/${c.id}`} className="flex items-center gap-3 rounded-lg px-2 py-2.5 text-sm transition hover:bg-brand-500/10">
                    <MessageSquare size={14} strokeWidth={1.5} className="shrink-0 text-brand-500" />
                    <span className="flex-1 truncate">{c.title}</span><span className="muted text-xs">{timeAgo(c.updated_at)}</span>
                  </Link>
                ))}
              </div>
            ) : <Empty icon={Sparkles} title="No chats yet"><Link to="/chat" className="btn-primary mt-3"><span className="relative">Start a chat</span></Link></Empty>}
          </Card>
        </Reveal>
        <Reveal delay={0.56}>
          <Card className="h-full p-6">
            <div className="label">Connections</div>
            {L ? <Skeleton className="h-32" /> : <Integrations d={d} />}
          </Card>
        </Reveal>
      </div>
    </PageWrap>
  )
}
