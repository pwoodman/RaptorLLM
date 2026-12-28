export type LocalModel = {
  id: string
  path?: string
  arch: string
  quant: string
  size_bytes: number
  residency: string
  engine?: string
  requested_context?: number
  context_override?: number
  max_ctx?: number
  training_context?: number
  modalities: string[]
  is_mmproj: boolean
}
export type ModelProgress = {
  id: string
  operation: 'loading' | 'unloading'
  stage?: 'clearing_cache' | 'releasing_memory' | null
  layers_done?: number
  layers_total?: number
}
export type Status = {
  engine_version?: string
  drive_available?: boolean
  drive_version?: string
  models: LocalModel[]
  model_progress?: ModelProgress
  active?: {
    draft_memory?: {
      mtp_loaded: boolean
      native_policy?: { mode: string; max_depth: number; cache_slots: number | null; head_slots: number } | null
      mtp_device_bytes: number | null
      mtp_host_expert_bytes: number | null
      verify_device_bytes: number | null
      drive_estimated_bytes: number | null
      model: { weights: number; kv: number; scratch: number | null; estimated: boolean } | null
      dflash_device_bytes: number | null
    }
    raptor?: {
      version: string
      pack_version?: string | null
      family: string
      source: string
      rules: number
      proposed: number
      accepted: number
    } | null
    id: string
    backend: string
    max_ctx: number
    generating: boolean
    kv_format?: string
    allocation?: {
      weights: number
      kv: number
      scratch: number | null
      gpu_layers: number
      total_layers: number
      estimated: boolean
    }
    load_id?: number
    experts?: [number, number] | null
    pager_evictions?: number
    expert_cache?: { hits: number; misses: number; fill_bytes: number } | null
  }
  unified_memory?: boolean
  telemetry?: { session: string; revision: number; last_speed: number | null; persistent?: boolean }
  requests_total: number
  prompt_tokens_total: number
  tokens_generated_total: number
  gpu_devices: { index: number; name: string; selected: boolean; discrete?: boolean; vram_bytes?: number }[]
  selected_gpu?: string
  gpu?: {
    gpu_busy_percent: number
    core_available?: boolean
    memory_busy_percent?: number
    power_watts?: number
    power_cap_watts?: number
    temp_celsius?: number
    gtt_total_bytes?: number
    gtt_used_bytes?: number
    vram_total_bytes: number
    vram_used_bytes: number
  }
  host_memory: { total_bytes: number; available_bytes: number }
  sleep_idle_seconds: number
}
export type Job = {
  id: number
  repo: string
  models_dir?: string
  files: { name: string; path?: string }[]
  current?: string
  state: string
  done: number
  total: number
  speed: number
  error?: string
}
export type Queue = {
  downloads: Job[]
  models_dir?: string
  default_dir?: string
  folders?: string[]
  library?: string[]
  can_browse?: boolean
  can_change_folder?: boolean
  token?: boolean
}
export type FileOption = {
  path: string | null
  name: string
  size: number
  kind: string
  downloaded: boolean
  quant: string
}
export type Stats = { finish?: string; prompt?: number; tokens?: number; speed?: number; first?: number }
export type Message = {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  stats?: Stats
  model?: string
}

type Metadata = (stats: Stats) => void
function report(
  chunk: {
    choices?: { finish_reason?: string }[]
    usage?: { prompt_tokens: number; completion_tokens: number }
    timings?: { predicted_per_second: number }
  },
  notify?: Metadata,
) {
  const finish = chunk.choices?.[0]?.finish_reason
  if (finish) notify?.({ finish })
  if (chunk.usage?.completion_tokens != null)
    notify?.({ prompt: chunk.usage.prompt_tokens, tokens: chunk.usage.completion_tokens })
  if (chunk.timings?.predicted_per_second) notify?.({ speed: chunk.timings.predicted_per_second })
}
export const busy = (j: Job) => ['queued', 'running', 'verifying'].includes(j.state)
export function foregroundDownload(jobs: Job[]) {
  // The server returns newest first, but only one transfer owns the download slot.
  return jobs.find((j) => j.state === 'running' || j.state === 'verifying') ?? jobs.find(busy)
}
export function percent(done: number, total: number) {
  if (!(total > 0)) return
  return Math.min(100, Math.max(0, Math.floor((100 * done) / total))) + '%'
}
export function bytes(n: number) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + ' GB'
  if (n >= 1e6) return (n / 1e6).toFixed(1) + ' MB'
  if (n >= 1000) return (n / 1000).toFixed(1) + ' kB'
  return n + ' B'
}
export const offline = 'Open the app through the local RaptorLLM server to use this feature.'

async function request(path: string, signal?: AbortSignal, data?: unknown) {
  if (location.protocol === 'file:') throw new Error(offline)
  const guest = typeof document !== 'undefined' && document.documentElement.hasAttribute('data-guest')
  const key = sessionStorage.getItem(guest ? 'raptor-guest-key' : 'raptor-key')
  const headers = new Headers()
  if (path === 'chat/completions') headers.set('X-Raptor-Source', 'chat')
  if (key) headers.set('Authorization', 'Bearer ' + key)
  if (data !== undefined) headers.set('Content-Type', 'application/json')
  const response = await fetch('/v1/' + path, {
    method: data === undefined ? 'GET' : 'POST',
    headers,
    signal,
    body: JSON.stringify(data),
    redirect: 'error',
  })
  if (response.status === 401)
    throw new Error(guest ? 'Enter a valid guest API key to connect.' : 'Enter a valid API key in Settings.')
  if (!response.ok) {
    const failure = await response.json().catch(() => null)
    throw new Error(failure?.error?.message || failure?.error || 'Request failed (' + response.status + ')')
  }
  return response
}

export async function api<T>(path: string, signal?: AbortSignal, data?: unknown): Promise<T> {
  const response = await request('ocak/' + path, signal, data)
  if (!response.headers.get('content-type')?.includes('application/json')) throw new Error(offline)
  return response.json()
}

export async function* readStream(stream: ReadableStream<Uint8Array<ArrayBuffer>>, notify?: Metadata) {
  let pending = ''
  const reader = stream.pipeThrough(new TextDecoderStream()).getReader()
  try {
    while (true) {
      const { value, done } = await reader.read()
      pending += value ?? ''
      const lines = pending.split('\n')
      pending = done ? '' : lines.pop()!
      for (const line of lines) {
        if (!line.startsWith('data:')) continue
        const data = line.slice(5).trim()
        if (data === '[DONE]') return
        const chunk = JSON.parse(data)
        if (chunk.error) throw new Error(chunk.error.message || chunk.error)
        report(chunk, notify)
        const delta = chunk.choices?.[0]?.delta
        if (delta)
          yield { content: String(delta.content ?? ''), reasoning: String(delta.reasoning_content ?? '') }
      }
      if (done) throw new Error('The engine closed the stream before finishing.')
    }
  } finally {
    await reader.cancel()
  }
}

export async function guestModels(signal: AbortSignal) {
  const response = await request('models', signal)
  const { data }: { data: { id: string; ocak: Omit<LocalModel, 'id' | 'is_mmproj'> }[] } =
    await response.json()
  return data
    .filter((m) => m.ocak.modalities.includes('text'))
    .map((m) => ({ ...m.ocak, id: m.id, is_mmproj: false }))
}

export async function* complete(
  model: string,
  messages: (Message | { role: 'system'; content: string })[],
  signal: AbortSignal,
  params?: Record<string, unknown>,
  notify?: Metadata,
) {
  // Cloudflare Quick Tunnels do not support server-sent events.
  const stream = !location.hostname?.endsWith('.trycloudflare.com')
  const response = await request('chat/completions', signal, {
    ...params,
    ...(stream && notify && { stream_options: { include_usage: true } }),
    model,
    stream,
    messages: messages.map(({ role, content }) => ({ role, content })),
  })
  if (!stream) {
    const chunk = await response.json()
    report(chunk, notify)
    const message = chunk.choices?.[0]?.message
    if (!message) throw new Error('Missing chat reply.')
    yield { content: String(message.content ?? ''), reasoning: String(message.reasoning_content ?? '') }
    return
  }
  if (!response.body) throw new Error('Missing response stream.')
  yield* readStream(response.body, notify)
}
