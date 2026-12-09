import { useCallback, useEffect, useRef, useState } from 'react'
import { errMsg } from '../services/api'

/** Run an async loader on mount / when deps change. Exposes {data, loading, error, reload}. */
export function useAsync(fn, deps = [], { immediate = true } = {}) {
  const [state, setState] = useState({ data: null, loading: immediate, error: null })
  const fnRef = useRef(fn)
  fnRef.current = fn
  const alive = useRef(true)
  // Re-arm on every mount: StrictMode (dev) mounts, cleans up and mounts again.
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])

  const reload = useCallback(async (...args) => {
    setState((s) => ({ ...s, loading: true, error: null }))
    try {
      const data = await fnRef.current(...args)
      if (alive.current) setState({ data, loading: false, error: null })
      return data
    } catch (e) {
      if (alive.current) setState((s) => ({ ...s, loading: false, error: errMsg(e) }))
      return null
    }
  }, [])

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { if (immediate) reload() }, deps)
  return { ...state, reload, setData: (data) => setState((s) => ({ ...s, data })) }
}

/** Call `fn` every `ms` while `active` is true. */
export function usePolling(fn, ms, active) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    if (!active) return undefined
    const id = setInterval(() => ref.current(), ms)
    return () => clearInterval(id)
  }, [ms, active])
}

export function useDebounced(value, ms = 350) {
  const [v, setV] = useState(value)
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t) }, [value, ms])
  return v
}
