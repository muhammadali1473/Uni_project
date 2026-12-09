import { useEffect, useState } from 'react'
import { NavLink, useLocation, useNavigate, useOutlet } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { FileText, History, LayoutDashboard, Menu, MessageSquarePlus, Moon, Sun, X } from 'lucide-react'
import { useApp } from '../context/AppContext'
import { api } from '../services/api'

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/chat', label: 'New Chat', icon: MessageSquarePlus, newChat: true },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/history', label: 'History', icon: History },
]

export function LogoMark({ size = 34 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true" className="text-[#131a0b] dark:text-[#d9f99d]">
      <defs>
        <linearGradient id="lime-mark" x1="4" y1="4" x2="28" y2="28">
          <stop stopColor="#d9f99d" /><stop offset=".5" stopColor="#a3e635" /><stop offset="1" stopColor="#65a30d" />
        </linearGradient>
      </defs>
      <path d="M16 2.5 29.5 16 16 29.5 2.5 16z" stroke="currentColor" strokeWidth="1.4" />
      <path d="M16 9l7 7-7 7-7-7z" fill="url(#lime-mark)" />
    </svg>
  )
}

export function Logo() {
  return (
    <div className="flex items-center gap-3">
      <motion.div whileHover={{ rotate: 90 }} transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}><LogoMark /></motion.div>
      <div className="font-display text-[26px] font-semibold leading-none tracking-wide">
        Intelli<span className="gradient-text">RAG</span>
      </div>
    </div>
  )
}

function SidebarBody({ onNavigate }) {
  const { theme, toggleTheme } = useApp()
  const nav = useNavigate()
  return (
    <div className="flex h-full flex-col">
      <div className="px-6 pb-4 pt-7"><Logo /></div>
      <div className="mx-6 h-px bg-gradient-to-r from-brand-500/40 to-transparent" />
      <nav className="scroll-thin flex-1 space-y-1 overflow-y-auto px-3 py-5">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.end}
            onClick={(e) => {
              onNavigate?.()
              if (n.newChat) { e.preventDefault(); nav('/chat', { state: { fresh: Date.now() } }) }
            }}
            className="group relative flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium">
            {({ isActive }) => {
              const on = isActive && !n.newChat
              return (
                <>
                  {on && (
                    <motion.span layoutId="nav-active" transition={{ type: 'spring', stiffness: 420, damping: 36 }}
                      className="lime-fill absolute inset-0 rounded-xl" style={{ boxShadow: '0 8px 22px -10px rgba(101,163,13,.65)' }} />
                  )}
                  <n.icon size={17} strokeWidth={1.6} className={`relative transition-colors ${on ? 'text-[#142003]' : 'muted group-hover:text-brand-500'}`} />
                  <span className={`relative transition-colors ${on ? 'font-semibold text-[#142003]' : 'muted group-hover:text-current'}`}>{n.label}</span>
                </>
              )
            }}
          </NavLink>
        ))}
      </nav>
      <div className="p-4">
        <button onClick={toggleTheme} className="btn-ghost w-full !justify-start gap-3 !px-3.5 text-sm">
          {theme === 'dark' ? <Sun size={16} strokeWidth={1.5} /> : <Moon size={16} strokeWidth={1.5} />}
          <span className="muted">{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
        </button>
      </div>
    </div>
  )
}

export default function AppLayout() {
  const [open, setOpen] = useState(false)
  const [offline, setOffline] = useState(false)
  const loc = useLocation()
  const outlet = useOutlet()
  const routeKey = loc.pathname.split('/')[1] || 'home' // /chat and /chat/:id share one page instance
  useEffect(() => { setOpen(false) }, [loc.pathname])
  useEffect(() => { api.health().then(() => setOffline(false)).catch(() => setOffline(true)) }, [loc.pathname])

  return (
    <div className="relative flex h-full overflow-clip">
      <div className="spot-top" /><div className="orb orb-1" /><div className="orb orb-2" />

      <aside className="relative z-10 hidden w-64 shrink-0 border-r lg:block" style={{ borderColor: 'var(--line)', background: 'var(--surface)' }}>
        <SidebarBody />
      </aside>

      <AnimatePresence>
        {open && (
          <>
            <motion.div className="fixed inset-0 z-40 bg-black/60 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setOpen(false)} />
            <motion.aside className="fixed left-0 top-0 z-50 h-full w-72 border-r lg:hidden" style={{ background: 'var(--surface)', borderColor: 'var(--line)' }}
              initial={{ x: -300 }} animate={{ x: 0 }} exit={{ x: -300 }} transition={{ type: 'spring', damping: 30, stiffness: 300 }}>
              <button className="btn-ghost absolute right-3 top-5 !p-1.5" onClick={() => setOpen(false)} aria-label="Close menu"><X size={16} strokeWidth={1.6} /></button>
              <SidebarBody onNavigate={() => setOpen(false)} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      <div className="relative z-10 flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b px-4 py-3 lg:hidden" style={{ borderColor: 'var(--line)', background: 'var(--surface)' }}>
          <button className="btn-ghost !p-2" onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={18} strokeWidth={1.6} /></button>
          <Logo />
        </header>
        <AnimatePresence>
          {offline && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
              className="overflow-hidden border-b border-rose-500/30 bg-rose-500/10 text-center text-sm text-rose-400">
              <div className="px-4 py-2">Backend not reachable. Start it and refresh.</div>
            </motion.div>
          )}
        </AnimatePresence>
        <main className="scroll-thin relative flex-1 overflow-y-auto">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div key={routeKey} className="h-full"
              initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}>
              {outlet}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  )
}

export const PageWrap = ({ children, wide }) => (
  <div className={`relative mx-auto w-full px-5 py-8 md:px-10 md:py-12 ${wide ? 'max-w-[1500px]' : 'max-w-7xl'}`}>
    {children}
  </div>
)
