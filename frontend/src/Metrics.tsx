import { useState, useEffect, useRef, useMemo } from 'react'
import { ArrowUpRight, Activity, Timer, Cpu, MemoryStick, ScanLine, TriangleAlert } from 'lucide-react'
import { api, type Status } from './api'
import {
  memory,
  mergeHistory,
  filterHistory,
  periods,
  stats,
  type History,
  type Period,
  type TracePage,
} from './telemetry'
import { readLocal, saveLocal } from './generation'
import { Performance } from './Performance'
import { TraceLog, latency } from './TraceLog'
import { DeepDive } from './DeepDive'
import release from '../../drive/version.txt?raw'
import './metrics.css'

type Memory = ReturnType<typeof memory>
const gb = (n?: number | null) => (n == null ? '—' : (n / 1e9).toFixed(1))
const size = (n?: number | null) =>
  n == null ? '—' : n > 0 && n < 1e9 ? (n / 1e6).toFixed(1) + ' MB' : gb(n) + ' GB'
const pct = (n?: number | null) => (n == null ? '—' : n.toFixed(1) + '%')
const rate = (n?: number | null) => (n == null ? '—' : n.toFixed(1))
function usage(m: Memory) {
  return m.total ? gb(m.used) + ' / ' + gb(m.total) + ' GB' : size(m.used)
}
function alertFor(m: Memory, status?: Status) {
  if (!status) return 'Engine offline'
  if (m.spill) return 'RAM spill'
  if ((m.percent ?? 0) >= 95) return m.name + ' nearly full'
  if ((status.gpu?.temp_celsius ?? 0) >= 90) return 'High GPU temperature'
  return ''
}
function serving(status?: Status) {
  const bridge = status?.models.find((m) => m.engine === 'bridge-llama' && m.residency === 'active_gpu')
  return (
    status?.active ??
    (bridge ? { id: bridge.id, backend: 'llama.cpp', generating: false, kv_format: undefined } : undefined)
  )
}
export function StatusBar({ status }: { status?: Status }) {
  const active = serving(status)
  const m = memory(status)
  const warning = alertFor(m, status)
  const model = active?.id || (status ? 'No active model' : 'Engine offline')
  return (
    <footer className="statusbar">
      <a href="#metrics" className={warning ? 'warning' : ''}>
        <i className={status && !warning ? 'online' : ''} />
        {status && warning && (
          <b>
            <TriangleAlert />
            {warning}
          </b>
        )}
        <span>
          {m.name}
          {m.measured == null && m.used != null ? ' · engine' : ''}: {usage(m)}
        </span>
        <span>{rate(status?.telemetry?.last_speed)} tok/s</span>
        <em>
          Metrics <ArrowUpRight />
        </em>
      </a>
      <a
        className="deep-link"
        href="#deep-dive"
        title="Inspect model loading, layer placement and request timing"
      >
        <ScanLine aria-hidden="true" /> Deep Dive
      </a>
      <a className="model-link" href="#models" title={model}>
        <strong>{model}</strong>
        <small>RaptorLLM v{status?.engine_version || release.trim()}</small>
      </a>
    </footer>
  )
}
function Mini({ values, bars = false }: { values: number[]; bars?: boolean }) {
  const data = values.slice(-18)
  if (!data.length) return null
  const max = Math.max(...data, 1)
  const min = Math.min(...data) * 0.9
  const xy = data.map((v, i) => [
    data.length === 1 ? 50 : (i * 98) / (data.length - 1),
    30 - ((v - min) / (max - min)) * 25,
  ])
  return (
    <svg className="mini" viewBox="0 0 100 36" aria-hidden="true">
      {bars ? (
        data.map((v, i) => (
          <rect
            key={i}
            x={96 - (data.length - 1 - i) * 5.5}
            y={35 - (v / max) * 32}
            width={4}
            height={(v / max) * 32}
            rx="1"
            fill="#558fdd"
          />
        ))
      ) : (
        <>
          <polyline
            points={xy.map((p) => p.join(',')).join(' ')}
            fill="none"
            stroke="#46da96"
            strokeWidth="1.8"
          />
          <circle cx={xy.at(-1)![0]} cy={xy.at(-1)![1]} r={2} fill="#46da96" />
        </>
      )}
    </svg>
  )
}

function Breakdown({ m, compact = false }: { m: Memory; compact?: boolean }) {
  const a = m.allocation
  const known = m.measured != null && m.measured >= m.allocated
  const capacity = Math.max(m.total || 0, m.allocated, m.used || 0)
  const buckets = [
    ['Base model weights', a?.weights, '#537ba3'],
    ['KV cache (context)', a?.kv, '#27b4c6'],
    ['Compute / scratch', a?.scratch, '#8774de'],
    [a ? 'Other usage' : 'In use', known ? m.measured! - m.allocated : null, '#636e7e'],
    [known ? 'Free' : 'Untracked', known && m.total ? Math.max(0, m.total - m.measured!) : null, '#2a313d'],
  ] as const
  return (
    <div className={compact ? 'breakdown compact-bar' : 'breakdown'}>
      <div className="segments">
        {buckets.map(([label, n, color]) =>
          n && capacity ? (
            <div
              key={label}
              title={label + ' · ' + n.toLocaleString() + ' bytes'}
              style={{ background: color, width: (n / capacity) * 100 + '%' }}
            >
              {!compact && n / capacity >= 0.1 && pct((n / capacity) * 100)}
            </div>
          ) : null,
        )}
      </div>
      {!compact && (
        <div className="buckets">
          {buckets.map(([label, n, color], i) =>
            i === 3 && (!known || n === 0) ? null : (
              <div key={label} title={n != null ? n.toLocaleString() + ' bytes' : undefined}>
                <i style={{ background: color }} />
                {label}
                <strong>{size(n)}</strong>
              </div>
            ),
          )}
        </div>
      )}
    </div>
  )
}

function Hardware({ status, m }: { status?: Status; m: Memory }) {
  const gpu = status?.gpu
  // Without a driver limit, use a labeled scale that expands for larger readings.
  const watts = gpu?.power_watts
  const powerScale = gpu?.power_cap_watts || (watts ? Math.ceil(watts / 100) * 100 : undefined)
  const meters = [
    ['GPU core', gpu?.core_available === false ? null : gpu?.gpu_busy_percent, '%', 100],
    ['Memory bandwidth', gpu?.memory_busy_percent, '%', 100],
    ['Power draw', watts || null, ' W', powerScale],
    ['Die temperature', gpu?.temp_celsius || null, ' °C', 100],
  ] as const
  return (
    <section className="metric-panel hardware">
      <h2>Hardware &amp; Memory</h2>
      <div className="metric-line">
        <strong>{m.name} allocation</strong>
        <small>
          {m.allocation?.estimated
            ? 'Engine estimates'
            : m.measured == null
              ? 'Engine buffers'
              : 'Device usage'}
        </small>
      </div>
      <Breakdown m={m} />
      <div className="sensors">
        <div className="metric-line">
          <strong>GPU utilization &amp; thermals</strong>
          {!gpu && <small>Unavailable</small>}
        </div>
        <div className="gauges">
          {meters.map(([label, value, unit, max], i) => (
            <div key={label}>
              <div
                className="metric-line"
                title={i === 1 ? 'Memory controller activity reported by the GPU driver' : undefined}
              >
                {label}
                <b>{value == null ? '—' : Math.round(value) + unit}</b>
              </div>
              <div
                className="meter"
                title={
                  value == null
                    ? 'Sensor unavailable'
                    : max
                      ? 'Scale up to ' + max + unit
                      : 'Power limit unavailable'
                }
              >
                <div
                  style={{
                    width: (value != null && max ? Math.min(100, (value / max) * 100) : 0) + '%',
                    background: ['#5bbcec', '#27b4c6', '#9688ed', '#f5a256'][i],
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

export function Metrics({
  page,
  interrupted,
  status,
  reason,
  refreshKey,
}: {
  page: 'metrics' | 'deep-dive' | 'architectures'
  interrupted: boolean
  status?: Status
  reason: string
  refreshKey: number
}) {
  const [history, setHistory] = useState<History>({ session: '', rows: [] })
  const [error, setError] = useState('')
  const [period, range] = useState<Period>('all')
  const [model, filter] = useState('')
  const [source, setSource] = useState('')
  useEffect(() => {
    const saved = readLocal<{ session: string; period: Period } | null>('raptor-history-range', null)
    const restore = saved && saved.session === history.session && Object.hasOwn(periods, saved.period)
    range(restore ? saved.period : 'all')
    filter('')
    setSource('')
  }, [history.session])
  function choosePeriod(next: Period) {
    range(next)
    saveLocal('raptor-history-range', { session: history.session, period: next })
  }
  const cursor = useRef({ session: '', id: '' })
  const online = !!status
  const session = status?.telemetry?.session
  useEffect(() => {
    if (!online) {
      // Retain the last snapshot only for transport failures, never a rejected key.
      if (interrupted) return
      cursor.current = { session: '', id: '' }
      setHistory({ session: '', rows: [] })
      filter('')
      return
    }
    const ctrl = new AbortController()
    const after = cursor.current.session === session ? cursor.current.id : ''
    const query = after ? '?after=' + encodeURIComponent(after) : ''
    api<TracePage>('traces' + query, AbortSignal.any([ctrl.signal, AbortSignal.timeout(10000)]))
      .then((data) => {
        if (!ctrl.signal.aborted) {
          cursor.current = { session: data.session, id: data.rows.at(-1)?.id ?? data.after ?? '' }
          setHistory((prev) => mergeHistory(prev, data))
          setError('')
        }
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message)
      })
    return () => ctrl.abort()
  }, [online, interrupted, session, status?.telemetry?.revision, refreshKey])
  // Keep the rolling window current without sorting the journal on every hardware poll.
  const minute = Math.floor(Date.now() / 60000)
  const rows = useMemo(() => {
    const matches = filterHistory(history, period, model)
    return source ? matches.filter((row) => row.source === source) : matches
  }, [history, period, model, source, minute])
  const summary = useMemo(() => stats(rows), [rows])
  const recorded = useMemo(() => new Set(history.rows.map((r) => r.model)), [history])
  const m = memory(status)
  const active = serving(status)
  const a = m.allocation
  if (page !== 'metrics')
    return (
      <DeepDive
        key={JSON.stringify([status?.telemetry?.session, active?.id, status?.active?.load_id])}
        status={status}
        model={active?.id}
        history={history}
        error={online ? error : reason}
        compare={page === 'architectures'}
      />
    )
  const models = new Set([
    ...(status?.models.filter((o) => !o.is_mmproj).map((o) => o.id) ?? []),
    ...recorded,
    model,
  ])
  const backend = active?.backend
    .split(' (')[0]
    .replace(/^vulkan/i, 'Vulkan')
    .replace(/^cpu-avx2/i, 'CPU · AVX2')
  const warning = alertFor(m, status)
  return (
    <>
      <div className="metric-line metrics-heading">
        <h1>Performance overview</h1>
        <div className="filters">
          <select
            aria-label="Timeframe"
            value={period}
            onChange={(e) => choosePeriod(e.target.value as Period)}
          >
            {Object.entries(periods).map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
          <select aria-label="Filter by source" value={source} onChange={(e) => setSource(e.target.value)}>
            <option value="">All sources</option>
            <option>CLI</option>
            <option>UI Chat</option>
            <option>Local API</option>
          </select>
          <select
            aria-label="Filter by model"
            title={model || 'All models'}
            value={model}
            onChange={(e) => filter(e.target.value)}
          >
            <option value="">All models</option>
            {[...models]
              .filter(Boolean)
              .sort()
              .map((id) => (
                <option key={id}>{id}</option>
              ))}
          </select>
        </div>
      </div>
      {!online && (
        <div className="preview" role="status">
          {interrupted && history.session
            ? 'Connection lost. Showing the last request history while reconnecting.'
            : reason}{' '}
          <a href="#settings">Connection settings</a>
        </div>
      )}
      {status?.telemetry?.persistent === false && (
        <p role="alert">Local history storage is unavailable. New runs may be lost when the server closes.</p>
      )}
      {online && error && (
        <p role="alert">Could not refresh request history · {error}. Use Refresh engine status to retry.</p>
      )}
      <div className="kpis">
        <section className="metric-panel">
          <h2>
            <Activity />
            Avg Generation Speed
          </h2>
          <div className="metric-line">
            <strong>
              {rate(summary.avg)} <small>tok/s</small>
            </strong>
            <Mini values={summary.speeds} />
          </div>
          <small>
            Peak {rate(summary.peak)} tok/s · {summary.speeds.length}{' '}
            {summary.speeds.length === 1 ? 'run' : 'runs'}
          </small>
        </section>
        <section className="metric-panel">
          <h2>
            <Timer />
            Avg Time to First Token
          </h2>
          <div className="metric-line">
            <strong>{latency(summary.ttft)}</strong>
            <Mini values={summary.times} bars />
          </div>
          <small>
            Cold {latency(summary.cold)} · Warm {latency(summary.warm)}
          </small>
        </section>
        <section className="metric-panel">
          <h2>
            <MemoryStick />
            {m.name} Allocation
          </h2>
          <div className="metric-line">
            <strong>{usage(m)}</strong>
          </div>
          <small>
            {pct(m.percent)} {m.measured == null ? 'engine usage' : 'used'}
            {m.spill && <b className="spill">RAM spill</b>}
          </small>
          <Breakdown m={m} compact />
        </section>
        <section className="metric-panel" title={active?.backend}>
          <h2>
            <Cpu />
            Active Backend
            <span className={'result ' + (warning ? 'cancelled' : active ? 'success' : '')}>
              {warning ? 'Alert' : active?.generating ? 'Running' : active ? 'Ready' : 'Idle'}
            </span>
          </h2>
          <div className="metric-line">
            <strong>{backend || 'No model loaded'}</strong>
          </div>
          <small>
            {a
              ? (a.estimated ? 'Est. ' : '') + a.gpu_layers + '/' + a.total_layers + ' GPU layers'
              : 'Offload unavailable'}
            {active?.kv_format && ' · ' + active.kv_format + ' KV'}
          </small>
        </section>
      </div>
      <div className="performance-grid">
        <section className="metric-panel chart">
          <h2>Generation Speed vs. Context</h2>
          <div className="chart-legend">
            <span>Generation speed (tok/s)</span>
            <span>Context fill (tokens)</span>
          </div>
          <Performance rows={rows} />
        </section>
        <Hardware status={status} m={m} />
      </div>
      <TraceLog
        key={JSON.stringify([history.session, period, model, source])}
        rows={rows}
        live={online && !error && !!history.session}
        loading={online && !error && !history.session}
        reset={
          period !== 'all' || model || source
            ? () => {
                choosePeriod('all')
                setSource('')
                filter('')
              }
            : undefined
        }
      />
    </>
  )
}
