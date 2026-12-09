import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Check, Copy } from 'lucide-react'

export function CopyButton({ text, className = '' }) {
  const [ok, setOk] = useState(false)
  return (
    <button className={`btn-ghost !px-2 !py-1 text-xs ${className}`} title="Copy"
      onClick={async () => {
        try { await navigator.clipboard.writeText(text); setOk(true); setTimeout(() => setOk(false), 1500) } catch { /* ignore */ }
      }}>
      {ok ? <Check size={13} strokeWidth={1.6} /> : <Copy size={13} strokeWidth={1.6} />}{ok ? 'Copied' : 'Copy'}
    </button>
  )
}

function CodeBlock({ children }) {
  const el = children?.props
  const lang = /language-(\w+)/.exec(el?.className || '')?.[1]
  const text = String(el?.children ?? '').replace(/\n$/, '')
  return (
    <div className="my-3 overflow-hidden rounded-xl border text-slate-100"  style={{ borderColor: 'var(--line)', background: '#10170f' }}>
      <div className="flex items-center justify-between bg-white/5 px-3 py-1.5 text-xs text-slate-400">
        <span>{lang || 'code'}</span><CopyButton text={text} className="!border-white/10 !text-slate-300" />
      </div>
      <pre className="scroll-thin overflow-x-auto p-3 text-[13px] leading-6"><code>{text}</code></pre>
    </div>
  )
}

/** Models often put <br> inside table cells; react-markdown shows it as text, so turn it into real line breaks. */
const withBreaks = (kids) => (Array.isArray(kids) ? kids : [kids]).flatMap((k, i) => (typeof k === 'string'
  ? k.split(/<br\s*\/?>/i).flatMap((part, j) => (j ? [<br key={`${i}-${j}`} />, part] : [part]))
  : [k]))

/** Markdown renderer. [n] markers become citation chips; onCite(n) is called when one is clicked. */
export default function Markdown({ children, onCite, streaming }) {
  const text = String(children || '')
    .replace(/【(\d{1,2})[^】]*】/g, '[$1]') // 【1】 / 【1†L1-L2】 -> [1]
    .replace(/\[(\d{1,2})\](?!\()/g, '[$1](cite:$1)')
  return (
    <div className={`prose-md ${streaming ? 'cursor-blink' : ''}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        urlTransform={(u) => u}
        components={{
          pre: CodeBlock,
          td: ({ children: c }) => <td>{withBreaks(c)}</td>,
          th: ({ children: c }) => <th>{withBreaks(c)}</th>,
          a: ({ href, children: c }) => (href?.startsWith('cite:')
            ? <button className="cite" onClick={() => onCite?.(Number(href.slice(5)))}>{href.slice(5)}</button>
            : <a href={href} target="_blank" rel="noreferrer">{c}</a>),
        }}
      >{text}</ReactMarkdown>
    </div>
  )
}
