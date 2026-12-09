export const fmtBytes = (n = 0) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`)
export const fmtNum = (n) => (n == null ? '—' : Number(n).toLocaleString())
export const pct = (x, d = 1) => (x == null ? '—' : `${(x * 100).toFixed(d)}%`)
export const timeAgo = (iso) => {
  if (!iso) return ''
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`
  return `${Math.floor(s / 86400)}d ago`
}
// Lime family plus calm complementary tones for charts
export const CHART_COLORS = ['#84cc16', '#14b8a6', '#3f6212', '#a3e635', '#64748b', '#0d9488', '#bef264', '#65a30d', '#bbf7d0']
export const toChartData = (obj = {}) => Object.entries(obj || {}).map(([name, value]) => ({ name, value }))
export const STATUS_STYLE = {
  processed: 'bg-emerald-500/12 text-emerald-500', processing: 'bg-brand-500/15 text-brand-500',
  queued: 'bg-brand-500/10 text-brand-500', failed: 'bg-rose-500/12 text-rose-400',
}
export const MODE_LABEL = { document: 'Documents', web: 'Web', combined: 'Both' }
export const downloadHref = (url) => url
