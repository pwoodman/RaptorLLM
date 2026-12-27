// Isolated browser QA. No outbound requests, model files, or child processes.
import { createServer } from 'node:http'
import { readFileSync } from 'node:fs'
import { setTimeout as delay } from 'node:timers/promises'

const state = {
  models: [
    {
      id: 'test-fixture',
      size_bytes: 123456789,
      arch: 'fixture',
      engine: 'native-vulkan',
      requested_context: 16384,
      training_context: 131072,
      quant: 'Q4_K_M',
      modalities: ['text'],
      residency: 'cold_catalog',
    },
  ],
  requests_total: 0,
  prompt_tokens_total: 0,
  tokens_generated_total: 0,
  gpu_devices: [{ index: 0, name: 'Test GPU' }],
  host_memory: { total_bytes: 0, available_bytes: 0 },
  sleep_idle_seconds: 900,
}
const traces = [64, 69, 62, 66, 58, 56, 52, 54.8].map((gen_speed, i) => ({
  id: 'test-' + i,
  drafting: i === 7 ? {
    drive: { steps: 24, proposed: 80, accepted: 60, setup_ms: 4, verify_ms: 850, step_ms: 960 },
    mtp: { steps: 120, proposed: 214, accepted: 132, setup_ms: 430, verify_ms: 4110, step_ms: 4920 },
    plain: { steps: 21, proposed: 0, accepted: 0, setup_ms: 0, verify_ms: 0, step_ms: 350 },
  } : i === 6 ? {} : null,
  session: 'fixture',
  source: i % 3 ? 'UI Chat' : 'Local API',
  endpoint: '/v1/chat/completions',
  timestamp: Date.now() - (8 - i) * 67000,
  model: i === 4 ? 'Qwen-Coder-32B' : 'Llama-3.3-70B-Q4_K_M',
  load_id: i < 5 ? 1 : 2,
  ready_ms: 10,
  choices: 1,
  page_faults: 45,
  prompt_ms: [320, 90, 82, 242, 126, 105, 190, 144][i],
  decode_ms: ((260 + i * 14) * 1000) / gen_speed,
  quant: i === 4 ? 'Q5_K_M' : 'Q4_K_M',
  prompt_tokens: [550, 1600, 3900, 7000, 7900, 12000, 15640, 17220][i],
  gen_tokens: 260 + i * 14,
  cached_tokens: i % 3 ? 300 : 0,
  prompt_speed: 1420 - i * 46,
  gen_speed,
  ttft_ms: [380, 140, 112, 320, 166, 151, 248, 180][i],
  duration_ms: 500 + ((260 + i * 14) * 1000) / gen_speed,
  status: 'success',
  http_status: 200,
  temperature: 0.7,
  seed: '1234',
  num_ctx: 32768,
  stop_reason: 'stop',
  stream: true,
  top_p: 0.95,
  top_k: 40,
  max_tokens: 2048,
}))
traces.unshift({
  ...traces[0],
  session: 'older',
  id: 'old',
  timestamp: Date.now() - 3600000,
  status: 'error',
  http_status: 400,
})
const performanceState = {
  ...state,
  host_memory: { total_bytes: 64e9, available_bytes: 23e9 },
  telemetry: { session: 'fixture', revision: 1, last_speed: 54.8 },
  gpu_devices: [{ index: 0, name: 'Radeon RX 7900 XTX', selected: true, discrete: true, vram_bytes: 24e9 }],
  active: {
    id: 'Llama-3.3-70B-Q4_K_M',
    load_id: 2,
    pager_evictions: 11,
    raptor: { family: 'MoE', source: 'automatic', rules: 8000, proposed: 80, accepted: 60 },
    draft_memory: {
      drive_estimated_bytes: 900000, mtp_loaded: true, mtp_device_bytes: 230e6,
      mtp_host_expert_bytes: 310e6, verify_device_bytes: 57e6,
    },
    backend: 'Vulkan',
    kv_format: 'FP16',
    max_ctx: 32768,
    allocation: { weights: 15.2e9, kv: 2.4e9, scratch: 0.8e9, total_layers: 80, gpu_layers: 30 },
  },
  gpu: {
    vram_total_bytes: 24e9,
    vram_used_bytes: 18.4e9,
    gpu_busy_percent: 92,
    memory_busy_percent: 78,
    power_watts: 312,
    power_cap_watts: 450,
    temp_celsius: 64,
  },
}
const downloads = []
const default_dir = 'C:/Fixture/models'
let models_dir = default_dir
const folders = [default_dir]
const file = {
  path: 'fixture-Q4_K_M.gguf',
  name: 'fixture-Q4_K_M.gguf',
  size: 1200000,
  kind: 'model',
  quant: 'Q4_K_M',
  downloaded: false,
}
for (const port of process.env.FIXTURE_PORT ? [Number(process.env.FIXTURE_PORT)] : [4273, 4274, 4275])
  createServer(async (req, res) => {
    const url = new URL(req.url, 'http://localhost')
    if (url.pathname === '/' || url.pathname === '/ui') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8')
      const page = url.pathname === '/' ? '../dist/index.html' : '../../crates/ocak-server/src/ui.html'
      return res.end(readFileSync(new URL(page, import.meta.url)))
    }
    res.setHeader('Content-Type', 'application/json')
    const send = (v) => res.end(JSON.stringify(v))
    if (port === 4274 && req.headers.authorization !== 'Bearer test-key') {
      res.statusCode = 401
      return send({ error: 'offline' })
    }
    let text = ''
    for await (const piece of req) text += piece
    const data = JSON.parse(text || '{}')
    switch (url.pathname) {
      case '/v1/ocak/models/test-fixture/load':
        state.model_progress = { id: 'test-fixture', operation: 'loading', layers_done: 0, layers_total: 16 }
        for (let n = 1; n <= 16; n++) {
          await delay(250)
          state.model_progress.layers_done = n
        }
        delete state.model_progress
        state.models[0].residency = 'active_gpu'
        return send({})
      case '/v1/ocak/models/test-fixture/sleep':
        state.model_progress = { id: 'test-fixture', operation: 'unloading', stage: 'clearing_cache' }
        await delay(1500)
        state.model_progress.stage = 'releasing_memory'
        await delay(1500)
        delete state.model_progress
        state.models[0].residency = 'warm_sleep'
        return send({})
      case '/v1/ocak/events': {
        res.setHeader('Content-Type', 'text/event-stream')
        const tick = setInterval(() => res.write('data: ' + JSON.stringify(state) + '\n\n'), 500)
        res.on('close', () => clearInterval(tick))
        return
      }
      case '/v1/ocak/deep-dive':
        return send(port === 4275 ? {
          id: 2, file_bytes: 40e9, total_ms: 5600, open_ms: 230, plan_ms: 380, executor_ms: 4670,
          layers: Array.from({length:80}, (_,i) => ({
            ms: i === 42 ? 133 : 32 + (i * 19) % 21,
            cpu_work: false, faults: i === 42 ? 812 : 35,
            upload: { device_bytes: i < 30 ? 480e6 : 2e6, host_bytes: i < 30 ? 0 : 478e6,
              copy_ms: 16 + i%10, wait_ms: i === 42 ? 96 : i%7 }
          }))
        } : null)
      case '/v1/ocak/traces':
        return send({ session: 'fixture', rows: port === 4275 ? traces : [] })
      case '/v1/ocak/status':
        return send(port === 4275 ? performanceState : state)
      case '/v1/ocak/settings':
        if (data.gpu) state.selected_gpu = data.gpu
        state.sleep_idle_seconds = data.sleep_idle_seconds
        return send(state)
      case '/v1/ocak/hf/downloads':
        return send({
          downloads,
          models_dir,
          default_dir,
          folders,
          can_browse: true,
          can_change_folder: true,
        })
      case '/v1/ocak/folders/browse':
        return send({
          path: data.path || models_dir,
          parent: 'C:/',
          dirs: ['subfolder'],
          files: ['fixture.gguf'],
          roots: ['D:/Mock Models'],
        })
      case '/v1/ocak/folders/library':
        return send({ count: 1, issues: [] })
      case '/v1/ocak/folders':
        models_dir = data.path || default_dir
        if (!folders.includes(models_dir)) folders.push(models_dir)
        return send({ models_dir, count: 1 })
      case '/v1/ocak/hf/search':
        return send({ models: [{ id: 'fixture/demo-GGUF', downloads: 17, created: '2026-12-10' }] })
      case '/v1/ocak/hf/files':
        return send({ files: [file] })
      case '/v1/ocak/hf/download': {
        const job = {
          id: downloads.length + 1,
          repo: data.repo,
          models_dir,
          files: [file],
          state: 'running',
          done: 0,
          total: file.size,
          speed: file.size / 60,
        }
        downloads.push(job)
        const tick = setInterval(() => {
          if (job.state !== 'running') return clearInterval(tick)
          job.done += job.speed
          if (job.done >= job.total) {
            job.state = 'done'
            job.speed = 0
            clearInterval(tick)
          }
        }, 1000)
        return send(job)
      }
      case '/v1/ocak/hf/downloads/1/cancel':
        downloads[0].state = 'cancelled'
        downloads[0].speed = 0
        return send({})
      case '/v1/ocak/hf/downloads/1/resume':
        downloads[0].state = 'done'
        downloads[0].done = file.size
        return send({})
      case '/v1/ocak/hf/downloads/clear':
        downloads.length = 0
        return send({})
      case '/v1/ocak/context':
        if (data.preview)
          return send({
            ctx: data.context || 16384,
            verdict: 'fits',
            max_fit_ctx: 65536,
            kv_bytes: 536870912,
          })
        state.models[0].requested_context = data.context || 16384
        state.models[0].context_override = data.context
        return send({ context: state.models[0].requested_context })
      case '/v1/ocak/chat/estimate':
        return send({
          context: state.models[0].requested_context,
          tokens: Math.ceil(JSON.stringify(data.messages).length / 4),
          budget: true,
          effort: true,
          sampling: { temperature: 0.7 },
        })
      case '/v1/chat/completions':
        res.setHeader('Content-Type', 'text/event-stream')
        if (data.messages.at(-1).content === 'pause') {
          res.write('data: {"choices":[{"delta":{"content":"Paused fixture"}}]}\n\n')
          return
        }
        return res.end(
          'data: {"choices":[{"delta":{"content":"**Static fixture response**"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"predicted_per_second":21.3}}\n\ndata: {"choices":[],"usage":{"prompt_tokens":18,"completion_tokens":6}}\n\ndata: [DONE]\n\n',
        )
      default:
        res.statusCode = 404
        send({ error: 'Unknown fixture path' })
    }
  }).listen(port, '127.0.0.1', () => console.log('Test server at http://127.0.0.1:' + port))
