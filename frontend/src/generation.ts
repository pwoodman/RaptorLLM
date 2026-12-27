import type { Message } from './api.ts'

export const levels = { off: 0, auto: 512, low: 256, medium: 768, high: 2048, xhigh: 4096 }
export const fields = {
  temperature: ['Temperature', 0, 2, 0.01],
  top_p: ['Top P', 0, 1, 0.01],
  top_k: ['Top K', 0, 10000, 1],
  min_p: ['Min P', 0, 1, 0.01],
  repeat_penalty: ['Repeat penalty', 0.1, 3, 0.01],
  frequency_penalty: ['Frequency penalty', -2, 2, 0.01],
  presence_penalty: ['Presence penalty', -2, 2, 0.01],
  seed: ['Seed', 1, 4294967295, 1],
} as const
export type Sampling = Partial<Record<keyof typeof fields, number>>
export type Config = {
  effort: keyof typeof levels
  limit: number
  budget?: number
  turns: number
  timeout: number
  system: string
  stops: string
  sampling: Sampling
  json: boolean
}
export const defaults: Config = {
  effort: 'auto',
  limit: 2048,
  turns: 0,
  timeout: 0,
  system: '',
  stops: '',
  sampling: {},
  json: false,
}
export type Estimate = {
  tokens: number
  context: number
  loaded: boolean
  budget: boolean
  effort: boolean
  always: boolean
  sampling: Sampling
}

export function budget(cfg: Config) {
  if (cfg.effort === 'off') return 0
  return Math.min(
    cfg.budget ?? levels[cfg.effort],
    Math.max(1, Math.min(Math.floor(cfg.limit / 4) * 3, cfg.limit - 12)),
  )
}

export function parameters(cfg: Config, native: boolean, tags?: boolean) {
  const stop = cfg.stops.split(/\r?\n/).filter(Boolean)
  const cap = budget(cfg)
  return {
    ...cfg.sampling,
    max_tokens: cfg.limit,
    ...(native && { protect_context: true }),
    ...(cfg.effort !== 'auto' && {
      reasoning_effort: cfg.effort,
      chat_template_kwargs: { enable_thinking: cfg.effort !== 'off' },
    }),
    ...(cap && native && tags !== false ? { reasoning_max_tokens: cap } : {}),
    ...(cfg.json && { response_format: { type: 'json_object' } }),
    ...(stop.length && { stop }),
  }
}

// Keep complete user/assistant pairs, the latest user prompt, and the system prompt.
// Never replay reasoning, timings or local display annotations.
export function inputMessages(cfg: Config, history: Message[]) {
  const previous = history.at(-1)?.role === 'user' ? 1 : 0
  const send = cfg.turns ? history.slice(-(2 * cfg.turns + previous)) : history
  const system = cfg.system.trim()
  return [
    ...(system ? [{ role: 'system' as const, content: system }] : []),
    ...send.map(({ role, content }) => ({ role, content })),
  ]
}

export function readLocal<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback
  } catch {
    return fallback
  }
}
export function saveLocal(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
    return true
  } catch {
    return false
  }
}
