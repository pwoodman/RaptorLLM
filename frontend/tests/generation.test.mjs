import { test } from 'node:test'
import assert from 'node:assert/strict'
import { defaults, parameters, budget, inputMessages, readLocal, saveLocal } from '../src/generation.ts'
import { readStream, complete } from '../src/api.ts'

test('default and explicit thinking levels have finite total and cumulative limits', () => {
  assert.deepEqual(parameters(defaults, true), {
    protect_context: true,
    max_tokens: 2048,
    reasoning_max_tokens: 512,
  })
  assert.equal(parameters({ ...defaults, effort: 'high' }, true).reasoning_max_tokens, 1536)
  assert.equal(parameters({ ...defaults, effort: 'low' }, true).reasoning_effort, 'low')
  assert.equal(
    parameters({ ...defaults, effort: 'off', budget: 32 }, true).chat_template_kwargs.enable_thinking,
    false,
  )
  assert.equal(budget({ ...defaults, limit: 32, budget: 1024 }), 20)
  assert.equal(parameters(defaults, true, false).reasoning_max_tokens, undefined)
  assert.deepEqual(parameters(defaults, false), { max_tokens: 2048 })
})

test('limiting history preserves the system prompt, recent pairs and new input without reasoning', () => {
  const messages = [
    { role: 'user', content: 'old' },
    { role: 'assistant', content: 'old reply' },
    { role: 'user', content: 'recent' },
    { role: 'assistant', content: 'recent reply', reasoning: 'private', stats: { tokens: 99 } },
    { role: 'user', content: 'new' },
  ]
  assert.deepEqual(inputMessages({ ...defaults, turns: 1, system: ' Brief. ' }, messages), [
    { role: 'system', content: 'Brief.' },
    messages[2],
    { role: 'assistant', content: 'recent reply' },
    messages[4],
  ])
  assert.equal(inputMessages(defaults, messages).length, 5)
})

test('stream metadata survives the empty choices usage event', async () => {
  const chunks = [
    { choices: [{ delta: { content: 'Hi' } }] },
    { choices: [{ finish_reason: 'length' }], timings: { predicted_per_second: 25 } },
    { choices: [], usage: { prompt_tokens: 4, completion_tokens: 2 } },
  ]
  const s = new Response(chunks.map((c) => 'data: ' + JSON.stringify(c) + '\n').join('') + 'data: [DONE]\n')
    .body
  const stats = {}
  assert.deepEqual(await Array.fromAsync(readStream(s, (x) => Object.assign(stats, x))), [
    { content: 'Hi', reasoning: '' },
  ])
  assert.deepEqual(stats, { finish: 'length', speed: 25, prompt: 4, tokens: 2 })
})

test('request sends model overrides including zeros, stop strings, JSON and usage', async (t) => {
  globalThis.location = { protocol: 'http:' }
  globalThis.sessionStorage = { getItem: () => null }
  t.after(() => {
    delete globalThis.location
    delete globalThis.sessionStorage
  })
  const cfg = {
    ...defaults,
    json: true,
    stops: 'end\n\nlast',
    sampling: { temperature: 0, top_k: 4, seed: 1 },
  }
  t.mock.method(globalThis, 'fetch', async (_, opts) => {
    const b = JSON.parse(opts.body)
    assert.equal(b.temperature, 0)
    assert.equal(b.stream_options.include_usage, true)
    assert.deepEqual(b.stop, ['end', 'last'])
    assert.equal(b.response_format.type, 'json_object')
    assert.equal(b.seed, 1)
    assert.equal(b.max_tokens, 2048)
    return new Response('data: [DONE]\n')
  })
  await Array.fromAsync(complete('model', [], new AbortController().signal, parameters(cfg, true), () => {}))
})

test('storage failure keeps model defaults available', () => {
  assert.equal(readLocal('unavailable', defaults), defaults)
  assert.equal(saveLocal('unavailable', defaults), false)
})
