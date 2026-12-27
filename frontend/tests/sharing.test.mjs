import { test } from 'node:test'
import assert from 'node:assert/strict'
import { guestModels, complete } from '../src/api.ts'

test('guest chat uses only the guest key and works without SSE over a Quick Tunnel', async (t) => {
  for (const [name, value] of Object.entries({
    location: { protocol: 'https:', hostname: 'demo.trycloudflare.com' },
    document: { documentElement: { hasAttribute: (name) => name === 'data-guest' } },
    sessionStorage: { getItem: (name) => (name === 'raptor-guest-key' ? 'guest' : 'private') },
  })) {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, name)
    Object.defineProperty(globalThis, name, { configurable: true, value })
    t.after(() => {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor)
      else delete globalThis[name]
    })
  }
  const signal = new AbortController().signal
  let allowed = false
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(options.headers.get('Authorization'), 'Bearer guest')
    if (!allowed) return new Response(null, { status: 401 })
    if (path === '/v1/models')
      return Response.json({
        data: [
          { id: 'chat', ocak: { modalities: ['text'] } },
          { id: 'audio', ocak: { modalities: ['audio'] } },
        ],
      })
    assert.equal(path, '/v1/chat/completions')
    assert.equal(JSON.parse(options.body).stream, false)
    return Response.json({ choices: [{ message: { content: 'Hello' } }] })
  })
  await assert.rejects(guestModels(signal), /guest API key/)
  allowed = true
  assert.deepEqual((await guestModels(signal)).map((m) => m.id), ['chat'])
  assert.deepEqual(await Array.fromAsync(complete('chat', [], signal)), [{ content: 'Hello', reasoning: '' }])
})
