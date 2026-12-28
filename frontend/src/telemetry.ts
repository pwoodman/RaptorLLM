import type { Status } from './api'

export type DraftSource = 'drive' | 'mtp' | 'model' | 'dflash' | 'self_draft' | 'lookup' | 'plain'
export type DraftCounters = {
  depths?: number[]
  steps: number
  proposed: number
  accepted: number
  setup_ms: number
  verify_ms: number
  step_ms: number
}

export type Trace = {
  drafting?: Partial<Record<DraftSource, DraftCounters>> | null
  id: string
  session: string
  timestamp: number
  source: string
  endpoint: string
  model: string
  quant: string
  status: 'success' | 'cancelled' | 'error'
  http_status: number | null
  prompt_tokens: number | null
  gen_tokens: number | null
  context_tokens?: number | null
  cached_tokens: number | null
  prompt_speed: number | null
  gen_speed: number | null
  ttft_ms: number | null
  load_id?: number | null
  ready_ms?: number | null
  prompt_ms?: number | null
  decode_ms?: number | null
  page_faults?: number | null
  choices?: number | null
  duration_ms: number
  temperature: number | null
  top_p: number | null
  top_k: number | null
  max_tokens: number | null
  num_ctx: number | null
  reasoning_effort?: string | null
  reasoning_max_tokens?: number | null
  seed: string | null
  stop_reason: string | null
  stream: boolean
}
export type History = { session: string; rows: Trace[] }
// Resolve against the complete history in selection order, before search, sort or pagination.
export function pinnedRuns(rows: Trace[], ids: string[]) {
  return ids.flatMap((id) => rows.find((r) => r.id === id) ?? [])
}
export type TracePage = History & { after?: string | null; limit?: number; since?: number }
export function mergeHistory(previous: History, page: TracePage): History {
  if (!page.after || previous.rows.at(-1)?.id !== page.after) return page
  const rows = previous.rows.concat(page.rows).slice(-(page.limit ?? 10000))
  const since = page.since
  return { session: page.session, rows: since == null ? rows : rows.filter((r) => r.timestamp >= since) }
}
export const periods = {
  all: 'All saved runs',
  session: 'Current server session',
  day: 'Last 24 hours',
  week: 'Last 7 days',
  month: 'Last 30 days',
}
export type Period = keyof typeof periods
export function filterHistory(history: History, period: Period, model: string, now = Date.now()) {
  const days = { all: Infinity, session: Infinity, day: 1, week: 7, month: 30 }
  const since = now - days[period] * 86400000
  return history.rows
    .filter(
      (r) =>
        r.timestamp >= since &&
        (period !== 'session' || r.session === history.session) &&
        (!model || r.model === model),
    )
    .sort((a, b) => a.timestamp - b.timestamp)
}
export function average(values: number[]) {
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null
}

// Keep both extrema in each horizontal bucket. Hover and keyboard inspection
// still address every run, including those between plotted vertices.
export function plotIndices(values: number[], width: number) {
  const step = Math.ceil(values.length / Math.max(1, width / 2))
  if (step <= 2) return values.map((_, i) => i)
  const indices = [0]
  for (let start = 1; start < values.length - 1; start += step) {
    let low = start,
      high = start
    for (let i = start + 1; i < Math.min(start + step, values.length - 1); i++) {
      if (values[i] < values[low]) low = i
      if (values[i] > values[high]) high = i
    }
    indices.push(Math.min(low, high))
    if (low !== high) indices.push(Math.max(low, high))
  }
  return [...indices, values.length - 1]
}
export function stats(rows: Trace[]) {
  const successful = rows.filter((r) => r.status === 'success')
  const speeds = successful.flatMap((r) => r.gen_speed ?? [])
  const latency = successful.filter((r) => r.ttft_ms != null)
  const times = latency.map((r) => r.ttft_ms!)
  return {
    speeds,
    times,
    avg: average(speeds),
    peak: speeds.length ? Math.max(...speeds) : null,
    ttft: average(times),
    cold: average(latency.filter((r) => r.cached_tokens === 0).map((r) => r.ttft_ms!)),
    warm: average(latency.filter((r) => Number(r.cached_tokens) > 0).map((r) => r.ttft_ms!)),
  }
}

export function memory(status?: Status) {
  const active = status?.active
  const cpu = active?.backend.toLowerCase().startsWith('cpu')
  const device = status?.gpu_devices.find((d) => d.selected)
  const unified = status?.unified_memory || device?.discrete === false
  const gpu = cpu ? undefined : status?.gpu
  const a = active?.allocation
  const allocated = a ? a.weights + a.kv + (a.scratch ?? 0) : 0
  const ram = status?.host_memory
  const host = cpu || (!gpu?.vram_total_bytes && !device?.vram_bytes)
  const total = host
    ? ram?.total_bytes
    : gpu?.vram_total_bytes
      ? gpu.vram_total_bytes + (status?.unified_memory ? gpu.gtt_total_bytes || 0 : 0)
      : device?.vram_bytes
  const measured = host
    ? ram?.total_bytes
      ? Math.max(0, ram.total_bytes - ram.available_bytes)
      : null
    : gpu?.vram_total_bytes
      ? gpu.vram_used_bytes + (status?.unified_memory ? gpu.gtt_used_bytes || 0 : 0)
      : null
  const used = measured ?? (a ? allocated : null)
  const percent = total && used != null ? (used / total) * 100 : null
  const spill = !cpu && !unified && !!(active?.expert_cache || (a && a.gpu_layers < a.total_layers))
  const name = cpu ? 'RAM' : unified ? 'Unified memory' : host ? 'RAM' : 'VRAM'
  return { name, total, used, percent, spill, allocated, measured, allocation: a }
}

export function benchmark(row: Trace, format: 'json' | 'md') {
  const data = { ...row, time_iso: new Date(row.timestamp).toISOString() }
  if (format === 'json') return JSON.stringify(data, null, 2)
  return (
    '# RaptorLLM inference benchmark\n\n' +
    Object.entries(data)
      .map(([k, v]) => '    ' + k + ' = ' + JSON.stringify(v))
      .join('\n') +
    '\n'
  )
}
