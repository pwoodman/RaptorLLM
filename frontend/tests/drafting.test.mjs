import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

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
