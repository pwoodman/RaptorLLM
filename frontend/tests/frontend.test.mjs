import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { catalog, categories, filterModels } from '../src/catalog.ts'
import { parseSource, chooseFile } from '../src/huggingface.ts'
import { api, busy, bytes, complete, foregroundDownload, percent, readStream } from '../src/api.ts'

test('catalog search combines multiple terms with a capability', () => {
  assert.equal(new Set(catalog.map((m) => m.repo)).size, catalog.length)
  const result = filterModels(catalog, '  GOOGLE  E4b ', 'Vision', 'Featured')
  assert.equal(result.length, 1)
  assert.equal(result[0].params, 'E4')
  assert.deepEqual(filterModels(catalog, 'Liquid', 'Coding', 'Featured'), [])
})

test('each category has ten distinct ranked picks with a GGUF filename and weight size', () => {
  for (const task of categories) {
    const picks = filterModels(catalog, '', task, 'Featured')
    assert.equal(picks.length, 10, task)
    assert.equal(new Set(picks.map((m) => m.repo)).size, 10)
    for (const m of picks) {
      assert.ok(m.file.endsWith('.gguf') && m.file.includes(m.quant) && m.size > 0)
      assert.ok(task === 'Top 10' || m.tasks.includes(task))
    }
    const newest = filterModels(catalog, '', task, 'Newest')
    assert.ok(newest.every((m, i) => !i || newest[i - 1].created >= m.created))
  }
  assert.equal(filterModels(catalog, '', 'Top 10', 'Featured', true).length, catalog.length)
})

test('Hugging Face input supports IDs and main-branch links without forwarding URLs', () => {
  assert.deepEqual(parseSource('demo/example'), { repo: 'demo/example' })
  assert.deepEqual(parseSource('https://huggingface.co/demo/example/tree/main'), { repo: 'demo/example' })
  assert.deepEqual(
    parseSource('https://huggingface.co/demo/example/resolve/main/Q4/demo.gguf?download=true'),
    { repo: 'demo/example', file: 'Q4/demo.gguf' },
  )
  assert.equal(parseSource('Qwen4'), undefined)
  assert.throws(() => parseSource('https://other.example/demo/example'))
  assert.throws(() => parseSource('demo/../file'))
  assert.throws(() => parseSource('https://huggingface.co/demo/example/blob/main/demo.txt'))
})

test('exact files and shard links select the right quantization without silent fallback', () => {
  const file = 'Q4/demo-00001-of-00002.gguf'
  const files = [
    { path: 'other.gguf', kind: 'model', quant: 'Q4_K_M' },
    { path: file, kind: 'model', quant: 'UD-Q4_K_M' },
  ]
  assert.deepEqual(chooseFile(files, 'Q4/demo-00002-of-00002.gguf'), [file])
  assert.deepEqual(chooseFile(files), ['other.gguf'])
  assert.throws(() => chooseFile(files, 'not-listed.gguf'))
  files[1].downloaded = true
  assert.deepEqual(chooseFile(files, file), [])
})

test('sort by size is stable and leaves the featured order intact', () => {
  const original = [...catalog]
  const sorted = filterModels(catalog, '', 'Top 10', 'Smallest first')
  assert.ok(sorted.every((model, i) => !i || sorted[i - 1].size <= model.size))
  assert.deepEqual(catalog, original)
})

test('queued and verifying jobs stay active', () => {
  for (const state of ['queued', 'running', 'verifying']) assert.ok(busy({ state }))
  for (const state of ['interrupted', 'cancelled', 'failed', 'done']) assert.ok(!busy({ state }))
})

test('background progress follows the transfer ahead of newer queued jobs', () => {
  const waiting = { state: 'queued' }
  const transfer = { state: 'running' }
  const jobs = [{ state: 'done' }, waiting, transfer]
  assert.equal(foregroundDownload(jobs), transfer)
  transfer.state = 'verifying'
  assert.equal(foregroundDownload(jobs), transfer)
  transfer.state = 'failed'
  assert.equal(foregroundDownload(jobs), waiting)
  waiting.state = 'cancelled'
  assert.equal(foregroundDownload(jobs), undefined)
  assert.equal(percent(100, 0), undefined)
  assert.equal(percent(1, 4), '25%')
  assert.equal(percent(9999, 10000), '99%')
  assert.equal(percent(10000, 10000), '100%')
  assert.equal(bytes(20000), '20.0 kB')
  assert.equal(bytes(0), '0 B')
})

function stream(text) {
  return new ReadableStream({
    start(controller) {
      for (const b of new TextEncoder().encode(text)) controller.enqueue(Uint8Array.of(b))
      controller.close()
    },
  })
}

test('SSE reads split UTF-8, reasoning and content, ignoring keepalives and usage', async () => {
  const payload = [
    ': keep-alive',
    'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}',
    'data: {"choices":[{"delta":{"content":"café 🌍"}}]}',
    'data: {"choices":[],"usage":{}}',
    'data: [DONE]',
  ].join('\r\n\r\n')
  assert.deepEqual(await Array.fromAsync(readStream(stream(payload))), [
    { reasoning: 'thinking', content: '' },
    { reasoning: '', content: 'café 🌍' },
  ])
})

test('SSE errors and incomplete replies are reported', async () => {
  await assert.rejects(
    Array.fromAsync(readStream(stream('data: {"error":{"message":"bad input"}}\n'))),
    /bad input/,
  )
  await assert.rejects(Array.fromAsync(readStream(stream(''))), /before finishing/)
})

test('offline preview refuses requests without reaching fetch', async () => {
  globalThis.location = { protocol: 'file:' }
  try {
    await assert.rejects(api('status'), /local RaptorLLM server/)
  } finally {
    delete globalThis.location
  }
})

test('the client uses relative paths, passes the tab key, and omits reasoning from chat history', async (t) => {
  globalThis.location = { protocol: 'http:' }
  const storage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage')
  Object.defineProperty(globalThis, 'sessionStorage', {
    configurable: true,
    value: { getItem: () => 'fixture' },
  })
  t.after(() => {
    delete globalThis.location
    if (storage) Object.defineProperty(globalThis, 'sessionStorage', storage)
    else delete globalThis.sessionStorage
  })
  const requests = t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(options.headers.get('Authorization'), 'Bearer fixture')
    assert.equal(options.redirect, 'error')
    if (path === '/v1/ocak/status') return Response.json({ models: [] })
    if (path === '/v1/chat/completions') return new Response('data: [DONE]\n')
    return new Response(null, { status: 401 })
  })
  assert.deepEqual(await api('status'), { models: [] })
  const messages = [{ role: 'assistant', content: 'fixture', reasoning: 'hidden' }]
  await Array.fromAsync(complete('fixture', messages, new AbortController().signal))
  const options = requests.mock.calls[1].arguments[1]
  assert.equal(options.method, 'POST')
  assert.equal(options.headers.get('X-Raptor-Source'), 'chat')
  assert.deepEqual(JSON.parse(options.body), {
    model: 'fixture',
    stream: true,
    messages: [{ role: 'assistant', content: 'fixture' }],
  })
  await assert.rejects(api('settings', undefined, { sleep_idle_seconds: 5 }), /valid API key/)
})

test('single HTML entry embeds assets and has no external script or stylesheet', () => {
  const html = readFileSync(new URL('../dist/index.html', import.meta.url), 'utf8')
  assert.match(html, /<title>RaptorLLM<\/title>/)
  assert.doesNotMatch(html, /<script[^>]+\bsrc=|<link[^>]+stylesheet|url\(\s*['"]?\.\//i)
  assert.match(html, /data:font\/woff2/)
})
