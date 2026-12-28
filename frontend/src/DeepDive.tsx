import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, Cpu, HardDrive, Layers, MemoryStick, ScanLine, Zap } from 'lucide-react'
import { api, type Status } from './api'
import { memory, type History, type Trace } from './telemetry'
import {
  comparisonRuns,
  draftNames,
  draftSources,
  stepComparison,
  stepRate,
  findings,
  generations,
  ms,
  pct,
  summarize,
  timeline,
  type Profile,
} from './diagnostics'
import { Placement } from './Placement'
import './deep.css'

const size = (n?: number | null) =>
  n == null
    ? '—'
    : n === 0
      ? '0 B'
      : n < 1e6
        ? (n / 1e3).toFixed(1) + ' KB'
        : n < 1e9
          ? (n / 1e6).toFixed(1) + ' MB'
          : (n / 1e9).toFixed(2) + ' GB'
const number = (n?: number | null) => n?.toLocaleString() ?? '—'
const rate = (v?: number | null) => (v == null ? '—' : +v.toFixed(1) + ' tok/s')
const percent = (n?: number | null) => (n == null ? '—' : Math.round(n) + '%')

function Breakdown({ parts, total }: { parts: [string, number, string][]; total: number }) {
  return (
    <>
      <div className="dd-strip">
        {parts.map(([label, v, c]) => (
          <i
            key={label}
            title={label + ' · ' + ms(v)}
            style={{ background: c, width: (total > 0 ? (100 * v) / total : 0) + '%' }}
          />
        ))}
      </div>
      <div className="dd-stages">
        {parts.map(([label, v, c]) => (
          <div key={label}>
            <small>
              <i style={{ background: c }} />
              {label}
            </small>
            <strong>{ms(v)}</strong>
          </div>
        ))}
      </div>
    </>
  )
}

export function RequestTimeline({ row }: { row: Trace }) {
  const parts = timeline(row)
  return parts.length ? <Breakdown parts={parts} total={row.duration_ms} /> : null
}

function Request({ row, previous }: { row: Trace; previous?: Trace }) {
  return (
    <>
      <div className="metric-line dd-sub">
        <span>
          {row.source} · {row.stream ? 'Streaming' : 'Non-streaming'}
        </span>
        <span>{ms(row.duration_ms)} elapsed</span>
      </div>
      <RequestTimeline row={row} />
      <dl className="dd-list">
        <dt>Prompt · reused</dt>
        <dd>
          {number(row.prompt_tokens)} · {number(row.cached_tokens)} tokens
        </dd>
        <dt>Prefill</dt>
        <dd>
          {ms(row.prompt_ms)} · {rate(row.prompt_speed)}
        </dd>
        <dt>First token</dt>
        <dd>{ms(row.ttft_ms)}</dd>
        <dt>Generated</dt>
        <dd>
          {number(row.gen_tokens)} tokens · {rate(row.gen_speed)}
        </dd>
        <dt>Decode{(row.choices ?? 0) > 1 ? ' · all choices' : ''}</dt>
        <dd>
          {ms(row.decode_ms)} · {ms(row.gen_speed ? 1000 / row.gen_speed : null)}/token
        </dd>
        <dt>Process page faults</dt>
        <dd>{number(row.page_faults)}</dd>
      </dl>
      {previous && (
        <div className="dd-list">
          <span>Previous run · {number(previous.prompt_tokens)} input tokens</span>
          <strong style={{ textAlign: 'right' }}>
            {ms(previous.ttft_ms)} TTFT · {rate(previous.gen_speed)}
          </strong>
        </div>
      )}
      <p>
        Decode can overlap the first token. The timeline uses elapsed time.{' '}
        {timeline(row).length === 4 ? 'Other startup includes queueing, preparation and first sampling.' : ''}
      </p>
    </>
  )
}

function delta(change: number) {
  const value = Math.round(change * 1000) / 10
  return value === 0 ? '0% difference' : Math.abs(value) + '%' + (value > 0 ? ' faster' : ' slower')
}

function CompareDecode({ row, history }: { row: Trace; history: History }) {
  const [id, select] = useState('')
  const options = useMemo(() => comparisonRuns(history, row), [history, row])
  const baseline = options.find((r) => r.id === id)
  if (!options.length) return null
  return (
    <div className="dd-baseline">
      <label className="filters">
        Compare decode
        <select value={baseline?.id ?? ''} onChange={(e) => select(e.target.value)}>
          <option value="">Select another run of this model</option>
          {options.map((r) => (
            <option key={r.id} value={r.id}>
              {new Date(r.timestamp).toLocaleTimeString()} · Load #{r.load_id} ·{' '}
              {draftSources(r)
                .map((s) => draftNames[s])
                .join(' + ') || 'No verified drafts'}{' '}
              · {rate(r.gen_speed)}
            </option>
          ))}
        </select>
      </label>
      {baseline && (
        <p>
          <strong>{delta(row.gen_speed! / baseline.gen_speed! - 1)}</strong> · {rate(row.gen_speed)} vs{' '}
          {rate(baseline.gen_speed)} overall. Comparison run had {number(baseline.prompt_tokens)} input,{' '}
          {number(baseline.cached_tokens)} cached and {number(baseline.gen_tokens)} output tokens. Use the
          same prompt, sampling, context and cache conditions to isolate the effect of drafting.
        </p>
      )}
    </div>
  )
}

function Drafting({ active, row, history }: { active: Status['active']; row?: Trace; history: History }) {
  const memory = active?.draft_memory
  const policy = memory?.native_policy
  const depths = row?.drafting?.mtp?.depths
  const inactiveHead = memory?.mtp_device_bytes != null && !memory.mtp_loaded
  const sources = draftSources(row)
  const plain = row?.drafting?.plain
  const accepted = sources.reduce((sum, k) => sum + row!.drafting![k]!.accepted, 0)
  const model = memory?.model
  const loaded = [
    active?.raptor && 'Raptor Drive v' + active.raptor.version,
    memory?.mtp_loaded && 'MTP',
    model && 'Draft model',
    memory?.dflash_device_bytes != null && 'DFlash',
  ].filter(Boolean)
  if (!memory && !row?.drafting && !active?.raptor) return null
  return (
    <section className="metric-panel dd-drafting">
      <div className="metric-line">
        <h2>Drafter &amp; MTP</h2>
        <small>{loaded.length ? 'Loaded · ' + loaded.join(' + ') : 'Speculative decoding'}</small>
      </div>
      {policy && memory?.mtp_loaded && (
        <div className="dd-sensors">
          <span>
            Native MTP <b>{policy.mode}</b>
          </span>
          <span>
            Draft limit <b>{policy.max_depth}</b>
          </span>
          {policy.cache_slots != null && (
            <span>
              Minimum expert cache per layer <b>{policy.cache_slots} slots</b>
            </span>
          )}
          <span>
            Prediction head cache <b>{policy.head_slots} slots</b>
          </span>
        </div>
      )}
      {depths && depths.some(Boolean) && (
        <p>
          MTP steps at depths 1 / 2 / 3 &middot; <b>{depths.slice(0, 3).map((n) => number(n)).join(' / ')}</b>
        </p>
      )}
      {inactiveHead && (
        <p>
          <strong>MTP is inactive.</strong> The head still holds memory for this load.
          {memory.verify_device_bytes == null &&
            ' No verification buffers were reported. Check available GPU memory before reloading.'}
        </p>
      )}
      {row && sources.length > 0 ? (
        <>
          <p>
            {number(accepted)} of {number(row.gen_tokens)} output tokens came from accepted drafts (
            {pct(accepted, row.gen_tokens!)}).{' '}
            {(row.choices ?? 0) > 1
              ? 'Totals across all choices.'
              : 'Selected run · ' + rate(row.gen_speed) + ' overall.'}
          </p>
          <div className="dd-draft-grid">
            {sources.map((key) => {
              const c = row.drafting![key]!
              const comparison = stepComparison(row, key)
              return (
                <article key={key}>
                  <div className="metric-line">
                    <strong>{draftNames[key]}</strong>
                    <b>{pct(c.accepted, c.proposed)} accepted</b>
                  </div>
                  <div className="dd-strip" aria-hidden="true">
                    <i style={{ width: (100 * c.accepted) / c.proposed + '%' }} />
                  </div>
                  <dl className="dd-list">
                    <dt>Accepted / proposed</dt>
                    <dd>
                      {number(c.accepted)} / {number(c.proposed)}
                    </dd>
                    <dt>Unused proposals</dt>
                    <dd>{number(c.proposed - c.accepted)}</dd>
                    <dt>Share of output</dt>
                    <dd>{pct(c.accepted, row.gen_tokens!)}</dd>
                    <dt>Verify steps</dt>
                    <dd>
                      {number(c.steps)} · {(1 + c.accepted / c.steps).toFixed(2)} tokens/step
                    </dd>
                    <dt>Draft &amp; setup</dt>
                    <dd>{ms(c.setup_ms)}</dd>
                    <dt>Verification</dt>
                    <dd>{ms(c.verify_ms)}</dd>
                    <dt>Whole steps</dt>
                    <dd>
                      {ms(c.step_ms)} · {rate(stepRate(c))}
                    </dd>
                  </dl>
                  {comparison && (
                    <p>
                      <strong className={comparison.change < 0 ? 'dd-cost' : ''}>
                        {delta(comparison.change)}
                      </strong>{' '}
                      vs {comparison.name} steps ({rate(comparison.baseline)})
                    </p>
                  )}
                </article>
              )
            })}
          </div>
          <p>
            {plain && (
              <>
                Plain decoding · {number(plain.steps)} steps at {rate(stepRate(plain))}.{' '}
              </>
            )}
            Step times include setup, verification and recovery. Comparisons need five steps per path in a
            single reply. Different parts of the reply can cost more to decode. Acceptance alone cannot
            establish a speedup.
          </p>
        </>
      ) : (
        <p>
          {!row
            ? 'Generate a reply to measure draft acceptance and speed.'
            : !row.drafting
              ? 'This run has no drafting data.'
              : inactiveHead
                ? 'No draft tokens were verified in this run.'
                : 'No draft tokens were verified in this run. Short, constrained or concurrent requests can skip drafting.'}
        </p>
      )}
      {row?.drafting && <CompareDecode key={row.id} history={history} row={row} />}
      {memory && (inactiveHead || loaded.length > 0 || memory.verify_device_bytes != null) && (
        <>
          <div className="dd-sensors">
            {memory.drive_estimated_bytes != null && (
              <span>
                Drive rules · estimated RAM <b>{size(memory.drive_estimated_bytes)}</b>
              </span>
            )}
            {(memory.mtp_loaded || memory.mtp_device_bytes != null) && (
              <span>
                MTP · device <b>{size(memory.mtp_device_bytes)}</b>
              </span>
            )}
            {memory.mtp_host_expert_bytes != null && (
              <span>
                MTP experts · host <b>{size(memory.mtp_host_expert_bytes)}</b>
              </span>
            )}
            {model && (
              <span>
                Draft model · {model.estimated ? 'estimated ' : ''}weights + KV
                {model.scratch != null ? ' + scratch' : ''}{' '}
                <b>{size(model.weights + model.kv + (model.scratch ?? 0))}</b>
              </span>
            )}
            {memory.dflash_device_bytes != null && (
              <span>
                DFlash · device <b>{size(memory.dflash_device_bytes)}</b>
              </span>
            )}
            {memory.verify_device_bytes != null && (
              <span>
                Shared verifier · device <b>{size(memory.verify_device_bytes)}</b>
              </span>
            )}
          </div>
          <p>
            Memory for this load. Device figures cover tracked buffers at setup and can overlap engine totals.
            Later cache growth and per-request allocations are excluded.
          </p>
        </>
      )}
    </section>
  )
}

function LayersChart({ layers, cache_layers }: Profile) {
  const s = summarize(layers)
  const caches = new Map(cache_layers)
  const [selected, select] = useState(s.peak)
  const cache = caches.get(selected)
  const busiest = cache_layers?.reduce(
    (best, item) => (item[1].fill_bytes > best[1].fill_bytes ? item : best),
    cache_layers[0],
  )
  const host = layers.some((l) => l.cpu_work || l.upload?.host_bytes)
  const l = layers[selected],
    u = l.upload,
    max = layers[s.peak].ms || 1
  return (
    <div className="dd-layers">
      <div className="metric-line">
        <h2>Layer loading</h2>
        <small>
          Median {ms(s.median)} · <button onClick={() => select(s.peak)}>Slowest L{s.peak}</button>
        </small>
      </div>
      <div className="dd-key">
        {s.uploads && (
          <>
            <span>
              <i />
              Host copy
            </span>
            <span>
              <i />
              Upload wait
            </span>
          </>
        )}
        <span>
          <i />
          Other setup
        </span>
        {host && <span className="host-key">Host buffers or CPU split</span>}
      </div>
      <div className="dd-plot" role="group" aria-label="Layer load times. Use arrow keys to inspect layers.">
        {layers.map(({ ms: elapsed, upload, cpu_work }, i) => {
          const copy = upload?.copy_ms ?? 0,
            wait = upload?.wait_ms ?? 0
          return (
            <button
              key={i}
              className={cpu_work || upload?.host_bytes ? 'dd-host-layer' : undefined}
              aria-label={'Layer ' + i + ' · ' + ms(elapsed)}
              aria-pressed={selected === i}
              tabIndex={selected === i ? 0 : -1}
              onFocus={() => select(i)}
              onPointerEnter={(e) => {
                if (e.pointerType === 'mouse') select(i)
              }}
              onClick={() => select(i)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                  e.preventDefault()
                  const next =
                    e.key === 'ArrowLeft'
                      ? e.currentTarget.previousElementSibling
                      : e.currentTarget.nextElementSibling
                  ;(next as HTMLButtonElement | null)?.focus()
                }
              }}
            >
              {[copy, wait, Math.max(0, elapsed - copy - wait)].map((v, k) => (
                <i key={k} style={{ height: (100 * v) / max + '%' }} />
              ))}
            </button>
          )
        })}
      </div>
      <div className="metric-line dd-axis">
        <span>L0</span>
        <span>Layer index</span>
        <span>L{layers.length - 1}</span>
      </div>
      {!!busiest && (
        <div className="dd-traffic">
          <div className="metric-line">
            <strong>Expert cache fills by layer</strong>
            <button onClick={() => select(busiest[0])}>
              L{busiest[0]} · {size(busiest[1].fill_bytes)} since load
            </button>
          </div>
          <div className="dd-plot">
            {layers.map((_, i) => {
              const fill = caches.get(i)?.fill_bytes
              return (
                <button
                  key={i}
                  aria-pressed={i === selected}
                  disabled={fill == null}
                  aria-label={'L' + i + ' cache fills ' + size(fill)}
                  onClick={() => select(i)}
                >
                  <i style={{ height: (100 * (fill ?? 0)) / (busiest[1].fill_bytes || 1) + '%' }} />
                </button>
              )
            })}
          </div>
        </div>
      )}
      <div className="dd-detail" aria-live="polite">
        <div>
          <small>
            Layer {selected}
            {l.cpu_work ? ' · CPU split' : ''}
          </small>
          <strong>{ms(l.ms)}</strong>
        </div>
        {u && (
          <>
            <div>
              <small>Host copy</small>
              <strong>{ms(u.copy_ms)}</strong>
            </div>
            <div>
              <small>Upload wait</small>
              <strong>{ms(u.wait_ms)}</strong>
            </div>
            <div>
              <small>To device</small>
              <strong>{size(u.device_bytes)}</strong>
            </div>
            <div>
              <small>To host buffers</small>
              <strong>{size(u.host_bytes)}</strong>
            </div>
          </>
        )}
        <div>
          <small>Page faults</small>
          <strong>{number(l.faults)}</strong>
        </div>
        {cache && (
          <>
            <div>
              <small>Expert hits / misses</small>
              <strong>
                {number(cache.hits)} / {number(cache.misses)}
              </strong>
            </div>
            <div>
              <small>Cache fills</small>
              <strong>{size(cache.fill_bytes)}</strong>
            </div>
          </>
        )}
      </div>
      <p>
        {s.uploads
          ? 'Copies include staging and mapped writes. Waits may include earlier asynchronous uploads. '
          : 'Layer setup includes weight preparation. This backend does not report upload timings. '}
        Faults cover the process and include soft faults. SSD reads and per-layer compute time are
        unavailable.
      </p>
    </div>
  )
}

function Load({ profile: p }: { profile: Profile }) {
  const s = summarize(p.layers)
  return (
    <>
      <div className="metric-line">
        <h2>Model startup</h2>
        <strong>{ms(p.total_ms)}</strong>
      </div>
      <Breakdown
        total={p.total_ms}
        parts={[
          ['Open GGUF', p.open_ms, '#a49af7'],
          ['Setup & plan', p.plan_ms, '#4f8ce5'],
          ['Build executor', p.executor_ms, '#55d4f9'],
          ['Finalize', Math.max(0, p.total_ms - p.open_ms - p.plan_ms - p.executor_ms), '#52dab0'],
        ]}
      />
      {p.layers.length > 0 ? (
        <>
          <div className="dd-sub">
            Layer setup took {ms(s.total)} inside executor construction
            {s.uploads && (
              <>
                {' '}
                · {size(s.device)} to device buffers · {size(s.host)} to host buffers
              </>
            )}
          </div>
          <LayersChart {...p} />
        </>
      ) : (
        <p>Individual layer timings are unavailable for this executor.</p>
      )}
    </>
  )
}

function Path({ status, profile, model }: { status: Status; profile?: Profile; model: string }) {
  const a = status.active,
    alloc = a?.allocation,
    m = memory(status)
  const ram = status.host_memory,
    gpu = status.gpu,
    c = a?.expert_cache
  const cpu = a?.backend.toLowerCase().startsWith('cpu')
  const file = status.models.find((o) => o.id === model)
  return (
    <section className="metric-panel dd-path">
      <div className="dd-node">
        <HardDrive />
        <div>
          <small>Model file · {file?.quant || 'GGUF'}</small>
          <strong>{size(profile?.file_bytes ?? file?.size_bytes)}</strong>
        </div>
      </div>
      <ArrowRight />
      <div className="dd-node">
        <MemoryStick />
        <div>
          <small>System RAM available</small>
          <strong>
            {ram?.total_bytes ? size(ram.available_bytes) + ' / ' + size(ram.total_bytes) : '—'}
          </strong>
        </div>
      </div>
      <ArrowRight />
      <div className="dd-node">
        <Cpu />
        <div>
          <small>
            {cpu ? 'CPU weights' : m.name + ' used'}
            {m.measured == null || cpu ? ' · engine' : ''}
          </small>
          <strong>
            {size(cpu ? alloc?.weights : m.used)}
            {!cpu && m.total ? ' / ' + size(m.total) : ''}
          </strong>
        </div>
      </div>
      <ArrowRight />
      <div className="dd-node">
        <Layers />
        <div>
          <small>
            {alloc?.estimated ? 'Estimated ' : ''}
            {cpu ? 'CPU layers' : 'Fully GPU-resident layers'}
          </small>
          <strong>
            {alloc ? (cpu ? alloc.total_layers : alloc.gpu_layers + ' / ' + alloc.total_layers) : '—'}
          </strong>
        </div>
      </div>
      <div className="dd-sensors">
        {!cpu && (
          <>
            <span>
              GPU now <b>{percent(gpu?.core_available === false ? null : gpu?.gpu_busy_percent)}</b>
            </span>
            <span>
              Memory busy <b>{percent(gpu?.memory_busy_percent)}</b>
            </span>
          </>
        )}
        <span>
          KV cache{' '}
          <b>
            {size(alloc?.kv)} {a?.kv_format}
          </b>
        </span>
        <span>
          KV evictions <b>{number(a?.pager_evictions)}</b>
        </span>
        {a?.experts && (
          <span>
            Experts / token <b>{a.experts.join(' of ')}</b>
          </span>
        )}
        {c && (
          <>
            <span>
              Expert hit rate <b>{pct(c.hits, c.hits + c.misses)}</b>
            </span>
            <span>
              Cache fills <b>{size(c.fill_bytes)}</b>
            </span>
          </>
        )}
        <small>Cache totals since load{a?.generating ? ' · last idle snapshot' : ''}</small>
      </div>
    </section>
  )
}

function RunPicker({ rows, run, pick }: { rows: Trace[]; run: string; pick: (id: string) => void }) {
  const size = 100
  const selected = rows.findIndex((r) => r.id === run)
  const start = Math.floor(Math.max(selected, 0) / size) * size
  return (
    <div className="filters">
      {rows.length > size && (
        <select aria-label="Run range" value={start} onChange={(e) => pick(rows[Number(e.target.value)].id)}>
          {Array.from({ length: Math.ceil(rows.length / size) }, (_, i) => {
            const end = rows.length - i * size
            return (
              <option key={i} value={i * size}>
                #{Math.max(1, end - size + 1)}–{end}
              </option>
            )
          })}
        </select>
      )}
      <select
        aria-label="Inspect request"
        value={selected >= 0 ? run : ''}
        onChange={(e) => pick(e.target.value)}
      >
        <option value="">Latest run</option>
        {rows.slice(start, start + size).map((r, i) => (
          <option key={r.id} value={r.id}>
            #{rows.length - start - i} · {new Date(r.timestamp).toLocaleString()}
          </option>
        ))}
      </select>
    </div>
  )
}

function Live({
  status,
  model,
  history,
  error,
}: {
  status?: Status
  model?: string
  history: History
  error: string
}) {
  const [profile, setProfile] = useState<Profile>()
  const [failure, fail] = useState('')
  const [run, pick] = useState('')
  const id = status?.active?.load_id
  const hits = status?.active?.expert_cache?.hits
  const misses = status?.active?.expert_cache?.misses
  const session = status?.telemetry?.session
  const rows = useMemo(() => generations(history, session, model, id), [history, session, model, id])
  useEffect(() => {
    if (id == null) return
    const ctrl = new AbortController()
    api<Profile | null>('deep-dive', AbortSignal.any([ctrl.signal, AbortSignal.timeout(10000)]))
      .then((p) => {
        if (ctrl.signal.aborted) return
        if (p?.id === id) {
          setProfile(p)
          fail('')
        } else fail('Model changed during profiling. Waiting for a fresh status.')
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message)
      })
    return () => ctrl.abort()
  }, [id, hits, misses])
  if (!status || !model)
    return (
      <section className="metric-panel dd-empty">
        <ScanLine />
        <h2>{status ? 'No model loaded' : 'Engine offline'}</h2>
        <p>
          {status
            ? 'Load a model and generate a reply to inspect the request and its weight placement.'
            : error}
        </p>
        <a href={status ? '#models' : '#settings'}>
          {status ? 'My models' : 'Connection settings'} <ArrowRight />
        </a>
        {history.rows.length > 0 && (
          <a href="#metrics">
            View saved request timings <ArrowRight />
          </a>
        )}
      </section>
    )
  const row = rows.find((r) => r.id === run) ?? rows[0]
  const notes = findings(status, profile, row)
  return (
    <>
      <div className="metric-line dd-model">
        <strong>{model}</strong>
        <small>
          {status.active?.backend ?? 'llama.cpp'} · {id != null ? 'Load #' + id : 'Session history'} ·{' '}
          {rows.length} successful {rows.length === 1 ? 'run' : 'runs'}
        </small>
      </div>
      <Path status={status} profile={profile} model={model} />
      <div className="dd-grid">
        <section className="metric-panel dd-load">
          {profile ? (
            <>
              {failure && <p role="alert">Last snapshot · {failure}</p>}
              <Load profile={profile} />
            </>
          ) : (
            <>
              <h2>Model startup</h2>
              <p>
                {failure ||
                  (id == null
                    ? 'This backend does not expose a native load profile.'
                    : 'Reading load profile…')}
              </p>
            </>
          )}
        </section>
        <section className="metric-panel dd-request">
          <div className="metric-line">
            <h2>Request timing</h2>
            {rows.length > 0 && <RunPicker rows={rows} run={run} pick={pick} />}
          </div>
          {error && <p role="alert">Trace history unavailable · {error}</p>}
          {row ? (
            <Request row={row} previous={rows[rows.indexOf(row) + 1]} />
          ) : (
            !error && (
              <p>
                {status.active?.generating ? (
                  'Waiting for the first completed generation…'
                ) : (
                  <>
                    Send a prompt in <a href="#chat">Chat</a> to measure first-token latency, prefill and
                    decode.
                  </>
                )}
              </p>
            )
          )}
        </section>
      </div>
      <Drafting active={status.active} row={row} history={history} />
      <section className="metric-panel dd-advice">
        <div className="metric-line">
          <h2>
            <Zap /> Findings &amp; next tests
          </h2>
          <small>Heuristics · no settings changed</small>
        </div>
        {notes.length ? (
          <div>
            {notes.map(([title, detail]) => (
              <article key={title}>
                <strong>{title}</strong>
                <p>{detail}</p>
              </article>
            ))}
          </div>
        ) : (
          <p>
            {row
              ? 'No strong signal in the available counters. Compare the same prompt with and without a cached prefix.'
              : 'Waiting for more measurements.'}
          </p>
        )}
      </section>
    </>
  )
}

export function DeepDive({
  compare,
  ...props
}: {
  compare: boolean
  status?: Status
  model?: string
  history: History
  error: string
}) {
  return (
    <div className="deep">
      <h1>{compare ? 'Compare architectures' : 'Deep Dive · Model processing'}</h1>
      {compare ? <Placement /> : <Live {...props} />}
    </div>
  )
}
