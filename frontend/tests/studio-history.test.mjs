import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'

const html = readFileSync(new URL('../../crates/ocak-server/src/ui.html', import.meta.url), 'utf8')
const source = html.slice(
  html.indexOf('function stripChatForStore'),
  html.indexOf('function current() { return chats'),
)

function studio(remote, pending = []) {
  const calls = []
  const chats = [{ id: 'one', updated: 100, messages: [{ content: 'example' }] }]
  const noop = () => {}
  const state = {
    chats,
    currentId: 'one',
    current: () => null,
    renderList: noop,
    renderThread: noop,
    renderContextMeter: noop,
    window: { addEventListener: noop },
    authHeaders: () => ({}),
    store: { get: () => pending, set: () => true },
    toast: (message) => calls.push(message),
    async fetch(url, options) {
      calls.push(options.method || 'GET')
      return { ok: true, json: async () => remote }
    },
  }
  vm.runInNewContext(source, state)
  return { state, calls }
}

test('Studio discards stale browser copies of deleted chats without uploading them', async () => {
  const { state, calls } = studio([{ id: 'one', deleted: true, revision: 2 }])
  await state.loadServerChats()
  assert.equal(state.chats.length, 0)
  assert.deepEqual(calls, ['GET'])
})

test('Studio retries offline deletes before reconciling saved messages', async () => {
  const { state, calls } = studio([{ id: 'one', deleted: true }], ['one'])
  await state.loadServerChats()
  assert.deepEqual(calls, ['DELETE', 'GET'])
})

test('Studio reports failed writes and serializes later deletes', async () => {
  const { state, calls } = studio([])
  state.fetch = async (_url, opts) => {
    calls.push(opts.method)
    return { ok: false, status: 500 }
  }
  await state.syncChatToServer(state.chats[0])
  await state.deleteChatOnServer('one')
  assert.equal(calls[0], 'PUT')
  assert.match(calls[1], /failed/)
  assert.equal(calls[2], 'DELETE')
  assert.match(calls[3], /failed/)
})
