import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('saved runs show only measured per-source rates and suppress unsafe or undefined changes', async () => {
  const server = await createServer({
    configFile: false,
    server: { middlewareMode: true, hmr: false },
    optimizeDeps: { noDiscovery: true },
  })
  try {
    const { TraceComparison, TraceLog } = await server.ssrLoadModule('/src/TraceLog.tsx')
    const mtp = { steps: 10, accepted: 8, proposed: 16, step_ms: 400, setup_ms: 20, verify_ms: 165 }
    const a = {
      id: 'one',
      model: 'tiny',
      timestamp: 1000,
      status: 'success',
      choices: 1,
      quant: 'Q4',
      gen_tokens: 20,
      prompt_tokens: 50,
      cached_tokens: 0,
      num_ctx: 2048,
      temperature: 0,
      prompt_speed: 500,
      gen_speed: 40,
      drafting: { mtp, plain: { steps: 5, proposed: 0 } },
    }
    const b = {
      ...a,
      id: 'two',
      timestamp: 2000,
      gen_speed: 50,
      prompt_speed: 400,
      drafting: { mtp: { ...mtp, step_ms: 0 }, lookup: { ...mtp, accepted: 0 } },
    }
    const html = (right) => renderToStaticMarkup(createElement(TraceComparison, { a, b: right }))
    const comparison = html(b)
    assert.match(comparison, /Decode \(tok\/s\)<\/th><td>40<\/td><td>50<\/td><td>\+25%/)
    assert.match(comparison, /Prefill \(tok\/s\)<\/th><td>500<\/td><td>400<\/td><td>-20%/)
    assert.match(comparison, /Cached tokens<\/th><td>0<\/td><td>0<\/td><td>—/)
    assert.match(comparison, /AT\/ms<\/th><td>0[.,]02<\/td><td>—<\/td><td>—/)
    assert.match(comparison, /Prompt lookup/)
    assert.match(comparison, /Accepted \/ step<\/th><td>—<\/td><td>0<\/td><td>—/)
    assert.doesNotMatch(comparison, /NaN|Infinity|plain|Changes hidden/)
    const legacy = html({ ...b, drafting: null, choices: null, status: 'error' })
    assert.match(legacy, /Changes hidden/)
    assert.doesNotMatch(legacy, /[+-]\d+%|NaN|Infinity/)
    const log = renderToStaticMarkup(createElement(TraceLog, { rows: [a, b] }))
    assert.equal(log.match(/aria-label="Compare · tiny/g).length, 4)
    assert.equal(log.match(/aria-pressed="false"/g).length, 4)
  } finally {
    await server.close()
  }
})

test('Deep Dive separates verified sources and keeps inactive head costs visible', async () => {
  const server = await createServer({
    configFile: false,
    server: { middlewareMode: true, hmr: false },
    optimizeDeps: { noDiscovery: true },
  })
  try {
    const { DeepDive } = await server.ssrLoadModule('/src/DeepDive.tsx')
    const memory = { mtp_loaded: false, mtp_device_bytes: 132463004, mtp_host_expert_bytes: 452984832 }
    const active = { load_id: 1, backend: 'Vulkan', draft_memory: memory }
    const status = { models: [], gpu_devices: [], active, telemetry: { session: 'test' } }
    const row = {
      id: 'one',
      session: 'test',
      model: 'tiny',
      load_id: 1,
      status: 'success',
      gen_tokens: 20,
      choices: 1,
      duration_ms: 500,
      drafting: {},
    }
    const render = () =>
      renderToStaticMarkup(
        createElement(DeepDive, {
          status,
          model: row.model,
          history: { session: 'test', rows: [row] },
          error: '',
          compare: false,
        }),
      )
    const inactive = render()
    assert.match(inactive, /MTP is inactive/)
    assert.match(inactive, /132.5 MB/)
    assert.match(inactive, /453.0 MB/)
    assert.doesNotMatch(inactive, /% accepted/)
    memory.mtp_loaded = true
    memory.native_policy = { mode: 'Automatic', max_depth: 2, cache_slots: 24, head_slots: 48 }
    memory.verify_device_bytes = 72000000
    active.raptor = { rules: 12 }
    row.drafting.drive = { steps: 5, proposed: 10, accepted: 8, step_ms: 200 }
    row.drafting.mtp = { steps: 5, proposed: 5, accepted: 1, step_ms: 150 }
    row.drafting.mtp.depths = [5, 0, 0]
    const mixed = render()
    assert.match(mixed, /Automatic/)
    assert.match(mixed, /24 slots/)
    assert.match(mixed, /48 slots/)
    assert.match(mixed, /5 \/ 0 \/ 0/)
    assert.doesNotMatch(mixed, /MTP is inactive/)
    assert.match(mixed, /9 of 20 output tokens/)
    assert.match(mixed, /80% accepted/)
    assert.match(mixed, /20% accepted/)
    assert.match(mixed, /72.0 MB/)
  } finally {
    await server.close()
  }
})
