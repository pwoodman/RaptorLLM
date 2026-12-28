import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  benchmark,
  filterHistory,
  mergeHistory,
  memory,
  pinnedRuns,
  plotIndices,
  stats,
} from '../src/telemetry.ts'

const now = 1_800_000_000_000
test('pin order survives paging, sorting and journal updates while expired IDs are dropped', () => {
  const rows = Array.from({ length: 60 }, (_, i) => ({ id: String(i), timestamp: i }))
  const pins = [rows.slice(50)[3].id, rows[0].id]
  const expected = [rows[53], rows[0]]
  assert.deepEqual(pinnedRuns(rows, pins), expected)
  assert.deepEqual(pinnedRuns([...rows].reverse(), pins), expected)
  const next = mergeHistory(
    { session: 's', rows },
    {
      session: 's',
      after: '59',
      rows: [{ id: '60', timestamp: 60 }],
      limit: 60,
    },
  )
  assert.deepEqual(pinnedRuns(next.rows, pins), [rows[53]])
  assert.deepEqual(pinnedRuns([], pins), [])
})
test('trace polling appends new turns or replaces an expired cursor', () => {
  const initial = { session: 'first', rows: [{ id: 'a', timestamp: 1 }] }
  const next = { session: 'first', after: 'a', rows: [{ id: 'b', timestamp: 2 }], limit: 2, since: 1 }
  assert.deepEqual(mergeHistory(initial, next).rows, [...initial.rows, ...next.rows])
  assert.deepEqual(mergeHistory(initial, { ...next, since: 2 }).rows, next.rows)
  assert.deepEqual(mergeHistory(initial, { ...next, limit: 1 }).rows, next.rows)
  const reset = { session: 'second', after: null, rows: [{ id: 'c' }] }
  assert.deepEqual(mergeHistory(initial, reset), reset)
})
const turn = {
  id: '1',
  session: 'current',
  model: 'A',
  timestamp: now - 1000,
  status: 'success',
  gen_speed: 30,
  ttft_ms: 120,
  cached_tokens: 0,
}
const history = {
  session: 'current',
  rows: [
    turn,
    { ...turn, id: '2', model: 'B', timestamp: now - 500, gen_speed: 50, ttft_ms: 40, cached_tokens: 16 },
    { ...turn, id: '3', session: 'other', timestamp: now - 2 * 86400000 },
    { ...turn, id: '4', session: 'other', timestamp: now - 60000 },
    { ...turn, id: '5', timestamp: now - 8 * 86400000 },
    { ...turn, id: '6', timestamp: now - 30 * 86400000, session: 'other' },
    { ...turn, id: '7', session: 'cli', source: 'CLI', timestamp: now - 30 * 86400000 - 1 },
  ],
}
test('all saved runs include older sessions and CLI runs while time and model filters still apply', () => {
  const ids = (period, model = '') => filterHistory(history, period, model, now).map((r) => r.id)
  assert.deepEqual(ids('all'), ['7', '6', '5', '3', '4', '1', '2'])
  assert.deepEqual(ids('all', 'B'), ['2'])
  assert.deepEqual(ids('session'), ['5', '1', '2'])
  assert.deepEqual(ids('day'), ['4', '1', '2'])
  assert.deepEqual(ids('week', 'A'), ['3', '4', '1'])
  assert.deepEqual(ids('month'), ['6', '5', '3', '4', '1', '2'])
})
test('large charts preserve endpoints and spikes in order', () => {
  const values = Array(25000).fill(5)
  values[12001] = 200
  values[12002] = 0
  const indices = plotIndices(values, 400)
  assert.ok(indices.length <= 402)
  assert.equal(indices[0], 0)
  assert.equal(indices.at(-1), 24999)
  assert.ok(indices.includes(12001) && indices.includes(12002))
  assert.deepEqual(
    indices,
    [...new Set(indices)].sort((a, b) => a - b),
  )
  assert.deepEqual(plotIndices([], 250), [])
})
test('speed and TTFT use only measured successful generations with explicit cache evidence', () => {
  const summary = stats([
    turn,
    history.rows[1],
    { ...turn, status: 'cancelled' },
    { ...turn, status: 'error' },
    { ...turn, gen_speed: null, ttft_ms: null },
    { ...turn, gen_speed: null, ttft_ms: 200, cached_tokens: null },
  ])
  assert.equal(summary.avg, 40)
  assert.equal(summary.peak, 50)
  assert.equal(summary.cold, 120)
  assert.equal(summary.warm, 40)
  assert.equal(summary.ttft, 120)
  assert.equal(stats([]).avg, null)
})
test('GPU and unified memory accounting keep missing sensors distinct from zero and flag offload', () => {
  const st = {
    gpu_devices: [{ selected: true, vram_bytes: 100 }],
    gpu: { vram_total_bytes: 100, vram_used_bytes: 70, gtt_total_bytes: 300, gtt_used_bytes: 30 },
    active: {
      backend: 'Vulkan',
      allocation: { weights: 40, kv: 10, scratch: 2, gpu_layers: 12, total_layers: 16 },
    },
  }
  assert.equal(memory(st).spill, true)
  assert.equal(memory(st).percent, 70)
  assert.equal(memory({ ...st, unified_memory: true }).percent, 25)
  assert.equal(memory({ ...st, unified_memory: true }).spill, false)
  assert.equal(memory({ ...st, gpu: null }).used, 52)
  assert.equal(memory({ ...st, gpu: null, active: null }).used, null)
  assert.equal(
    memory({
      ...st,
      active: { backend: 'cpu-avx2' },
      host_memory: { total_bytes: 200, available_bytes: 120 },
    }).used,
    80,
  )
})
test('benchmark downloads preserve full precision seed, context, termination and timings', () => {
  const row = { ...turn, seed: '9223372036854775807', temperature: 0, num_ctx: 2048, stop_reason: 'length' }
  const json = JSON.parse(benchmark(row, 'json'))
  const md = benchmark(row, 'md')
  for (const [key, v] of Object.entries(row)) {
    assert.equal(json[key], v)
    assert.ok(md.includes(key + ' = ' + JSON.stringify(v)))
  }
})
