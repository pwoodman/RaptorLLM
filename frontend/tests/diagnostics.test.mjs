import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  comparisonRuns,
  draftSources,
  stepComparison,
  stepRate,
  generations,
  timeline,
  summarize,
  findings,
  pct,
} from '../src/diagnostics.ts'

test('rare expert misses stay visible when rounded', () => {
  assert.equal(pct(1, 10000), '<1%')
  assert.equal(pct(9999, 10000), '>99%')
  assert.equal(pct(0, 0), '—')
})

const row = {
  session: 'now',
  model: 'tiny',
  load_id: 2,
  status: 'success',
  gen_tokens: 10,
  choices: 1,
  timestamp: 12,
  ready_ms: 20,
  prompt_ms: 65,
  ttft_ms: 100,
  decode_ms: 420,
  duration_ms: 500,
}
const status = { gpu_devices: [], active: { backend: 'Vulkan' } }

test('native generations are scoped to a single load and ordered by request start', () => {
  const history = {
    session: 'now',
    rows: [
      row,
      { ...row, load_id: 1 },
      { ...row, session: 'old' },
      { ...row, model: 'other' },
      { ...row, status: 'error' },
      { ...row, gen_tokens: 0 },
      { ...row, timestamp: 19 },
    ],
  }
  assert.deepEqual(
    generations(history, 'now', 'tiny', 2).map((r) => r.timestamp),
    [19, 12],
  )
  assert.deepEqual(generations(history, 'new', 'tiny', 2), [])
  assert.deepEqual(generations(history, 'now', undefined, 2), [])
  assert.equal(generations(history, 'now', 'tiny').length, 3)
})

test('the first-token split never adds overlapping decode or negative residuals', () => {
  const times = (r) => timeline(r).map(([, v]) => v)
  assert.deepEqual(times(row), [20, 65, 15, 400])
  for (const change of [{ prompt_ms: 110 }, { choices: 2 }, { ready_ms: null }, { prompt_ms: undefined }])
    assert.deepEqual(times({ ...row, ...change }), [100, 400])
  assert.deepEqual(times({ ...row, ttft_ms: null }), [])
  assert.deepEqual(times({ ...row, ttft_ms: 700 }), [])
  assert.match(findings(status, undefined, row)[0][0], /65% of TTFT/)
})

test('layer hotspot and host copy evidence remain separate from storage attribution', () => {
  const layers = [5, 8, 32, 6].map((ms) => ({
    ms,
    upload: { copy_ms: ms * 0.7, wait_ms: ms * 0.1, device_bytes: 400, host_bytes: 75 },
  }))
  const s = summarize(layers)
  assert.equal(s.peak, 2)
  assert.equal(s.median, 7)
  assert.equal(s.device, 1600)
  assert.equal(s.host, 300)
  assert.equal(s.total, 51)
  const notes = findings(status, { layers })
  assert.match(notes[0][0], /Layer 2/)
  assert.match(notes[1][0], /Host copies took 70%/)
  assert.equal(summarize([{ ms: 4, upload: null }]).uploads, false)
  assert.deepEqual(findings(status, { layers: [] }), [])
})

test('CPU and unified memory do not trigger discrete GPU offload advice', () => {
  const allocation = { total_layers: 24, gpu_layers: 8 }
  const gpu = { backend: 'Vulkan', allocation }
  assert.equal(findings({ ...status, active: gpu }).length, 1)
  assert.deepEqual(findings({ ...status, active: gpu, unified_memory: true }), [])
  assert.deepEqual(findings({ ...status, active: { backend: 'cpu-avx2', allocation } }), [])
  const active = { ...gpu, expert_cache: { hits: 90, misses: 10, fill_bytes: 2000 } }
  assert.match(findings({ ...status, active })[0][0], /10% expert cache misses/)
})

test('mixed steps compare actual time per advanced token, including verification and misses', () => {
  const drive = { steps: 10, proposed: 24, accepted: 20, step_ms: 600 }
  const mtp = { steps: 10, proposed: 15, accepted: 10, step_ms: 200 }
  const plain = { steps: 10, proposed: 0, accepted: 0, step_ms: 125 }
  const mixed = { ...row, drafting: { drive, mtp, plain } }
  assert.deepEqual(draftSources(mixed), ['drive', 'mtp'])
  assert.deepEqual(draftSources(row), [])
  assert.equal(stepRate(drive), 50)
  assert.equal(stepRate({ ...drive, step_ms: 0 }), null)
  assert.equal(stepComparison(mixed, 'drive').change, -0.375)
  assert.equal(stepComparison(mixed, 'mtp').change, 0.25)
  assert.equal(stepComparison({ ...row, drafting: { drive, mtp } }, 'drive').change, -0.5)
  assert.equal(stepComparison({ ...row, drafting: { mtp } }, 'mtp'), null)
  assert.equal(stepComparison({ ...mixed, choices: 2 }, 'drive'), null)
  assert.equal(stepComparison({ ...row, drafting: { drive, plain: { ...plain, steps: 1 } } }, 'drive'), null)
})

test('decode comparisons allow another load but exclude old traces, other models and multiple choices', () => {
  const current = { ...row, id: 'now', gen_speed: 10, quant: 'Q4', drafting: {} }
  const other = { ...current, id: 'previous', load_id: 1 }
  const rows = [
    current,
    other,
    { ...other, model: 'other' },
    { ...other, choices: 2 },
    { ...other, drafting: null },
    { ...other, quant: 'Q8' },
    { ...other, session: 'old' },
    { ...other, gen_speed: 0 },
  ]
  assert.deepEqual(comparisonRuns({ session: 'now', rows }, current), [other])
})
