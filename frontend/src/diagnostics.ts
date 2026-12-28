import type { Status } from './api'
import type { DraftCounters, DraftSource, History, Trace } from './telemetry'

export type Layer = {
  ms: number
  faults: number | null
  cpu_work: boolean
  upload: null | { copy_ms: number; wait_ms: number; device_bytes: number; host_bytes: number }
}
export type Profile = {
  id: number
  file_bytes: number
  total_ms: number
  open_ms: number
  plan_ms: number
  executor_ms: number
  layers: Layer[]
  cache_layers?: [number, { hits: number; misses: number; fill_bytes: number }][]
}

export const ms = (n?: number | null) =>
  n == null
    ? '—'
    : n >= 1000
      ? (n / 1000).toFixed(2) + ' s'
      : n > 0 && n < 0.01
        ? '<0.01 ms'
        : +n.toFixed(n < 10 ? 2 : 1) + ' ms'
export function pct(part: number, total: number) {
  if (total <= 0) return '—'
  const value = Math.round((100 * part) / total)
  if (value === 100 && part < total) return '>99%'
  if (value === 0 && part > 0) return '<1%'
  return value + '%'
}

export function generations(history: History, session?: string, model?: string, load?: number) {
  if (!model || !session || history.session !== session) return []
  return history.rows
    .filter(
      (r) =>
        r.session === session &&
        r.model === model &&
        (load == null || r.load_id === load) &&
        r.status === 'success' &&
        (r.gen_tokens ?? 0) > 0,
    )
    .sort((a, b) => b.timestamp - a.timestamp)
}

// Engine decode can include sampling token one and may sum multiple choices.
// Only wall-clock boundaries belong on the request timeline.
export function timeline(row: Trace) {
  const { ready_ms: ready, prompt_ms: prompt, ttft_ms: first, duration_ms: total } = row
  if (first == null || first < 0 || first > total) return []
  const parts: [string, number, string][] = []
  const detailed =
    ready != null &&
    ready >= 0 &&
    prompt != null &&
    prompt >= 0 &&
    ready + prompt <= first &&
    row.choices === 1
  if (detailed) {
    parts.push(
      ['To model ready', ready, '#a49af7'],
      ['Input processing', prompt, '#55d4f9'],
      ['Other startup', first - ready - prompt, '#edac62'],
    )
  } else parts.push(['To first token', first, '#55d4f9'])
  parts.push(['After first token', total - first, '#52dab0'])
  return parts
}

export function summarize(layers: Layer[]) {
  let total = 0,
    copy = 0,
    wait = 0,
    host = 0,
    device = 0,
    peak = 0
  layers.forEach((l, i) => {
    total += l.ms
    if (l.ms > layers[peak].ms) peak = i
    if (l.upload) {
      copy += l.upload.copy_ms
      wait += l.upload.wait_ms
      host += l.upload.host_bytes
      device += l.upload.device_bytes
    }
  })
  const sorted = layers.map((l) => l.ms).sort((a, b) => a - b)
  const median = sorted.length
    ? (sorted[Math.floor(sorted.length / 2)] + sorted[Math.floor((sorted.length - 1) / 2)]) / 2
    : 0
  return { total, copy, wait, host, device, peak, median, uploads: layers.some((l) => !!l.upload) }
}

export function findings(status: Status, profile?: Profile, row?: Trace) {
  const notes: [string, string][] = []
  const active = status.active,
    cache = active?.expert_cache,
    a = active?.allocation
  const ram = status.host_memory
  const gpu = active?.backend.toLowerCase().startsWith('cpu') ? undefined : status.gpu
  const unified = status.unified_memory || status.gpu_devices.some((d) => d.selected && d.discrete === false)
  if (row) {
    const parts = timeline(row)
    if (parts.length === 4) {
      const [ready, prompt, other, tail] = parts.map((p) => p[1])
      const first = row.ttft_ms!
      if (first > 0 && ready > first / 2)
        notes.push([
          'Model readiness took ' + pct(ready, first) + ' of TTFT',
          'Repeat the prompt while the model stays loaded. Check the idle timeout if startup keeps recurring.',
        ])
      else if (first > 0 && prompt > first / 2)
        notes.push([
          'Input processing took ' + pct(prompt, first) + ' of TTFT',
          'Shorten the prompt or keep the shared prefix stable. Compare cached tokens on the next run.',
        ])
      else if (first > 0 && other > first / 2)
        notes.push([
          'Other startup took ' + pct(other, first) + ' of TTFT',
          'This includes scheduling, prompt preparation and first sampling. Retry with one request in flight to check contention.',
        ])
      if (tail > row.duration_ms * 0.75)
        notes.push([
          'Most time followed the first token',
          pct(tail, row.duration_ms) +
            ' of elapsed time went to the remaining response. Try a shorter output limit and compare decode speed at the same context length.',
        ])
    }
  }
  if (cache?.misses)
    notes.push([
      pct(cache.misses, cache.hits + cache.misses) + ' expert cache misses',
      'Repeat the prompt and check how much cache fills grow. If traffic stays high, check offload settings and try keeping more experts in VRAM.',
    ])
  else if (a && !active?.backend.toLowerCase().startsWith('cpu') && !unified && a.gpu_layers < a.total_layers)
    notes.push([
      a.total_layers -
        a.gpu_layers +
        ' layers outside full GPU residency' +
        (a.estimated ? ' (estimated)' : ''),
      'Host access may limit decode. Test a smaller quantization or reduce the context allocation and reload.',
    ])
  if (ram?.total_bytes && ram.available_bytes / ram.total_bytes < 0.1)
    notes.push([
      'Less than 10% of RAM available',
      'Close memory-heavy apps and compare another run. Page faults can include soft faults served from RAM.',
    ])
  if (!unified && gpu?.vram_total_bytes && gpu.vram_used_bytes / gpu.vram_total_bytes >= 0.95)
    notes.push([
      'At least 95% of VRAM in use',
      'Close other GPU workloads or lower the context limit. Check whether more layers fit after reloading.',
    ])
  if (profile?.layers.length) {
    const s = summarize(profile.layers)
    const layer = profile.layers[s.peak]
    if (s.median > 0 && layer.ms > 2 * s.median && layer.ms > 1)
      notes.push([
        'Layer ' + s.peak + ' loaded in ' + ms(layer.ms),
        'That is ' +
          (layer.ms / s.median).toFixed(1) +
          '× the median. ' +
          (layer.upload
            ? 'Host copies took ' +
              pct(layer.upload.copy_ms, layer.ms) +
              ' and upload waits took ' +
              pct(layer.upload.wait_ms, layer.ms) +
              ' of this layer’s setup.'
            : 'Reload the model to check whether the same layer stays slow.'),
      ])
    if (s.total > 0 && s.wait > s.total * 0.35)
      notes.push([
        'Upload waits took ' + pct(s.wait, s.total) + ' of layer setup',
        'The loader stalled on GPU submissions. Stop competing GPU work and compare waits on a second load.',
      ])
    else if (s.total > 0 && s.copy > s.total * 0.5)
      notes.push([
        'Host copies took ' + pct(s.copy, s.total) + ' of layer setup',
        'Compare a second load with warm file pages. A large drop suggests checking storage activity and available RAM.',
      ])
  }
  return notes
}

export const draftNames: Record<DraftSource, string> = {
  drive: 'Raptor Drive',
  mtp: 'MTP',
  model: 'Draft model',
  dflash: 'DFlash',
  self_draft: 'Self-draft',
  lookup: 'Prompt lookup',
  plain: 'plain',
}

export function draftSources(row?: Trace) {
  return (Object.keys(draftNames) as DraftSource[]).filter(
    (source) => source !== 'plain' && row?.drafting?.[source]?.proposed,
  )
}

// These are accepted drafts only. Whole-step time includes rejected work and recovery.
export function draftEfficiency(c?: DraftCounters) {
  const valid = c && c.steps > 0 && c.accepted >= 0 && c.accepted <= c.proposed
  return {
    perStep: valid ? c.accepted / c.steps : null,
    perMs: valid && c.step_ms > 0 && Number.isFinite(c.step_ms) ? c.accepted / c.step_ms : null,
  }
}

// Match recorded conditions only. The journal intentionally omits the prompt and output.
export function comparisonWarnings(a: Trace, b: Trace) {
  const warnings: string[] = []
  if ([a, b].some((t) => t.status !== 'success' || (t.gen_tokens ?? 0) <= 0))
    warnings.push('Both runs must be successful generations.')
  if (a.choices !== 1 || b.choices !== 1) warnings.push('Both runs must have one recorded choice.')
  if (!a.model || !a.quant || a.model !== b.model || a.quant !== b.quant)
    warnings.push('Model or quantization differs or is unknown.')
  if (a.source !== b.source || a.endpoint !== b.endpoint || a.stream !== b.stream)
    warnings.push('Request source, endpoint or streaming mode differs.')
  if (
    a.prompt_tokens == null ||
    a.prompt_tokens !== b.prompt_tokens ||
    a.cached_tokens == null ||
    a.cached_tokens !== b.cached_tokens ||
    a.gen_tokens !== b.gen_tokens
  )
    warnings.push('Token counts or prompt cache use differ or are unknown.')
  if (
    a.num_ctx == null ||
    a.num_ctx !== b.num_ctx ||
    a.max_tokens !== b.max_tokens ||
    a.reasoning_effort !== b.reasoning_effort ||
    a.reasoning_max_tokens !== b.reasoning_max_tokens
  )
    warnings.push('Check context, output limit and reasoning settings.')
  if (
    a.temperature == null ||
    a.temperature !== b.temperature ||
    a.top_k !== b.top_k ||
    a.top_p !== b.top_p ||
    (a.temperature > 0 && (a.seed == null || a.seed !== b.seed || a.top_k == null || a.top_p == null))
  )
    warnings.push('Sampling settings differ or are unknown.')
  return warnings
}

// Each verified step advances one base token plus the emitted draft prefix.
// Time the whole step, including misses, catch-up and rollback.
export function stepRate(c?: DraftCounters) {
  return c && c.steps && c.step_ms > 0 ? ((c.steps + c.accepted) * 1000) / c.step_ms : null
}

export function stepComparison(row: Trace, source: DraftSource) {
  const stats = row.drafting
  const current = stats?.[source]
  const rate = stepRate(current)
  if (!current || !rate || current.steps < 5 || row.choices !== 1) return null
  // Native MTP can cover almost every step, leaving no plain sample.
  for (const key of ['plain', 'mtp'] as const) {
    const other = stats?.[key]
    const baseline = stepRate(other)
    if (key !== source && other && other.steps >= 5 && baseline)
      return { name: draftNames[key], baseline, change: rate / baseline - 1 }
  }
  return null
}

export function comparisonRuns(history: History, row: Trace) {
  if (row.choices !== 1 || !row.gen_speed || row.load_id == null) return []
  return generations(history, row.session, row.model)
    .filter(
      (r) =>
        r.id !== row.id &&
        r.load_id != null &&
        r.choices === 1 &&
        r.gen_speed &&
        r.quant === row.quant &&
        r.drafting,
    )
    .slice(0, 100)
}
