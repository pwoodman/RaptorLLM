import { useState, useEffect, useRef, useMemo } from 'react'
import {
  ArrowDown,
  ArrowUp,
  Download,
  Search,
  X,
  ChevronLeft,
  ChevronRight,
  Plus,
  ArrowLeftRight,
} from 'lucide-react'
import { benchmark, pinnedRuns, type Trace } from './telemetry'
import { comparisonWarnings, draftEfficiency, draftNames, draftSources, pct, ms } from './diagnostics'
import { RequestTimeline } from './DeepDive'

const columns = {
  timestamp: 'Timestamp',
  source: 'Source',
  model: 'Model & Quant',
  prompt_tokens: 'Prompt Tokens',
  gen_tokens: 'Gen Tokens',
  prompt_speed: 'Prompt Eval (tok/s)',
  gen_speed: 'Gen Speed (tok/s)',
  ttft_ms: 'TTFT',
  status: 'Status',
}
type Column = keyof typeof columns
const keys = Object.keys(columns) as Column[]
export const latency = (n: number | null) =>
  n == null ? '—' : n < 1000 ? Math.round(n) + ' ms' : (n / 1000).toFixed(2) + ' s'
const clock = new Intl.DateTimeFormat(undefined, {
  year: 'numeric',
  month: 'short',
  day: 'numeric',
  hourCycle: 'h23',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
})
function value(t: Trace, k: Column) {
  const v = t[k]
  if (v == null) return '—'
  if (k === 'timestamp') return clock.format(t.timestamp)
  if (k === 'ttft_ms') return latency(t.ttft_ms)
  if (k === 'model') return [t.model, quantLabel(t)].filter(Boolean).join(' · ') || '—'
  if (k === 'prompt_speed' || k === 'gen_speed') return Number(v).toFixed(1)
  return v.toLocaleString()
}

function quantLabel(t: Trace) {
  return t.quant && !t.model.toLowerCase().includes(t.quant.toLowerCase()) ? t.quant : ''
}

type Reading = number | null | undefined
const measured = (v: Reading): v is number => v != null && Number.isFinite(v) && v >= 0

export function TraceComparison({
  a,
  b,
  swap,
  close,
}: {
  a: Trace
  b: Trace
  swap: () => void
  close: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  const warnings = comparisonWarnings(a, b)
  const sources = new Set([...draftSources(a), ...draftSources(b)])
  function metric(name: string, left: Reading, right: Reading, digits = 0) {
    const format = (v: Reading) =>
      measured(v) ? v.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—'
    const change =
      !warnings.length && measured(left) && left > 0 && measured(right) ? (right / left - 1) * 100 : null
    return (
      <tr>
        <th scope="row">{name}</th>
        <td>{format(left)}</td>
        <td>{format(right)}</td>
        <td>
          {change != null && Number.isFinite(change)
            ? change.toLocaleString(undefined, { maximumFractionDigits: 1, signDisplay: 'exceptZero' }) + '%'
            : '—'}
        </td>
      </tr>
    )
  }
  return (
    <dialog
      ref={ref}
      className="run-compare"
      aria-label="Compare saved runs"
      onClose={close}
      onClick={(e) => {
        if (e.target === ref.current) ref.current.close()
      }}
    >
      <section>
        <div className="metric-line">
          <h2>Compare saved runs</h2>
          <button onClick={swap}>
            <ArrowLeftRight /> Swap A/B
          </button>
          <button aria-label="Close comparison" onClick={() => ref.current?.close()}>
            <X />
          </button>
        </div>
        <div className="run-pair">
          {[a, b].map((t, i) => (
            <div key={t.id}>
              <strong>
                {i ? 'B' : 'A'} · {value(t, 'model')}
              </strong>
              <span>
                {value(t, 'timestamp')} · {t.source}
              </span>
              <span>
                {t.status} · {t.choices ?? '—'} {t.choices === 1 ? 'choice' : 'choices'} · {t.id.slice(0, 8)}
              </span>
            </div>
          ))}
        </div>
        {warnings.length > 0 && <p className="run-warning">Changes hidden. {warnings.join(' ')}</p>}
        <p>
          These runs may use different prompts or hardware. History cannot confirm speedup, memory use or
          output parity.
        </p>
        <table aria-label="Recorded run metrics">
          <thead>
            <tr>
              <th scope="col">Metric</th>
              <th scope="col">A</th>
              <th scope="col">B</th>
              <th scope="col">B vs A</th>
            </tr>
          </thead>
          <tbody>
            {metric('Prefill (tok/s)', a.prompt_speed, b.prompt_speed, 2)}
            {metric('Decode (tok/s)', a.gen_speed, b.gen_speed, 2)}
            {metric('First token (ms)', a.ttft_ms, b.ttft_ms, 1)}
            {metric('Prompt tokens', a.prompt_tokens, b.prompt_tokens)}
            {metric('Cached tokens', a.cached_tokens, b.cached_tokens)}
            {metric('Generated tokens', a.gen_tokens, b.gen_tokens)}
          </tbody>
          {[...sources].map((source) => {
            const x = a.drafting?.[source],
              y = b.drafting?.[source]
            const left = draftEfficiency(x),
              right = draftEfficiency(y)
            return (
              <tbody key={source}>
                <tr>
                  <th colSpan={4} scope="rowgroup">
                    {draftNames[source]}
                  </th>
                </tr>
                {metric('Verify steps', x?.steps, y?.steps)}
                {metric('Accepted drafts', x?.accepted, y?.accepted)}
                {metric('Accepted / step', left.perStep, right.perStep, 2)}
                {metric('AT/ms', left.perMs, right.perMs, 5)}
                {metric('Draft & setup (ms)', x?.setup_ms, y?.setup_ms, 2)}
                {metric('Verification (ms)', x?.verify_ms, y?.verify_ms, 2)}
                {metric('Whole steps (ms)', x?.step_ms, y?.step_ms, 2)}
              </tbody>
            )
          })}
        </table>
        {sources.size > 0 ? (
          <p>
            AT/ms counts accepted drafts per millisecond of whole steps, including setup, verification and
            recovery.
          </p>
        ) : (
          <p>Neither run recorded draft proposals.</p>
        )}
        <p>— indicates missing data or an unavailable comparison.</p>
      </section>
    </dialog>
  )
}

function Drawer({ trace: t, close }: { trace: Trace; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  function save(format: 'json' | 'md') {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(
      new Blob([benchmark(t, format)], { type: format === 'json' ? 'application/json' : 'text/markdown' }),
    )
    link.download = 'raptorllm-benchmark-' + t.id + '.' + format
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }
  const params = {
    temperature: t.temperature,
    num_ctx: t.num_ctx,
    seed: t.seed,
    stop_reason: t.stop_reason,
    max_tokens: t.max_tokens,
    reasoning_effort: t.reasoning_effort,
    reasoning_max_tokens: t.reasoning_max_tokens,
    top_p: t.top_p,
    top_k: t.top_k,
    stream: t.stream,
  }
  const detail = {
    Time: new Date(t.timestamp).toLocaleString(),
    Source: t.source,
    Endpoint: t.endpoint,
    'Context tokens':
      t.context_tokens ??
      (t.prompt_tokens != null && t.gen_tokens != null ? t.prompt_tokens + t.gen_tokens : null),
    HTTP: t.http_status,
    'Prompt tokens': t.prompt_tokens,
    'Cached tokens': t.cached_tokens,
    'Generated tokens': t.gen_tokens,
    'Prompt eval (tok/s)': t.prompt_speed?.toFixed(2),
    'Generation (tok/s)': t.gen_speed?.toFixed(2),
    'Model ready': latency(t.ready_ms ?? null),
    Prefill: latency(t.prompt_ms ?? null),
    Decode: latency(t.decode_ms ?? null),
    TTFT: latency(t.ttft_ms),
    Duration: latency(t.duration_ms),
  }
  function fields(data: object) {
    return (
      <dl>
        {Object.entries(data).map(([key, v]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{String(v ?? '—')}</dd>
          </div>
        ))}
      </dl>
    )
  }
  return (
    <dialog
      ref={ref}
      className="trace-drawer"
      aria-label="Inference trace"
      onClose={close}
      onClick={(e) => {
        if (e.target === ref.current) ref.current.close()
      }}
    >
      <section>
        <div className="metric-line">
          <h2>Inference trace</h2>
          <button aria-label="Close trace" onClick={() => ref.current?.close()}>
            <X />
          </button>
        </div>
        <h3>{value(t, 'model')}</h3>
        <span className={'result ' + t.status}>{t.status}</span>
        <h2 className="parameter-title">Request timing &amp; source</h2>
        <RequestTimeline row={t} />
        {fields(detail)}
        {draftSources(t).map((key) => {
          const c = t.drafting![key]!
          const efficiency = draftEfficiency(c)
          return (
            <div key={key}>
              <h2>{draftNames[key]}</h2>
              {fields({
                'Accepted / proposed': c.accepted + ' / ' + c.proposed + ' · ' + pct(c.accepted, c.proposed),
                'Output share': pct(c.accepted, t.gen_tokens ?? 0),
                'Verify steps': c.steps,
                'Accepted drafts / step': efficiency.perStep?.toFixed(2),
                'Accepted drafts / ms': efficiency.perMs?.toFixed(5),
                'Draft & setup': ms(c.setup_ms),
                Verification: ms(c.verify_ms),
                'Total step time': ms(c.step_ms),
              })}
            </div>
          )
        })}
        <h2>Request parameters</h2>
        {fields(params)}
        <h2>Export benchmark</h2>
        <div className="export-buttons">
          <button onClick={() => save('json')}>
            <Download />
            JSON
          </button>
          <button onClick={() => save('md')}>
            <Download />
            Markdown
          </button>
        </div>
      </section>
    </dialog>
  )
}

export function TraceLog({
  rows,
  live,
  loading,
  reset,
}: {
  rows: Trace[]
  live: boolean
  loading: boolean
  reset?: () => void
}) {
  const [sort, order] = useState<Column>('timestamp')
  const [desc, reverse] = useState(true)
  const [search, query] = useState('')
  const [selected, open] = useState<Trace>()
  const [pins, pin] = useState<string[]>([])
  const [comparing, compare] = useState(false)
  const pair = useMemo(() => pinnedRuns(rows, pins), [rows, pins])
  function pinButton(t: Trace) {
    const index = pair.findIndex((r) => r.id === t.id)
    const label = index >= 0 ? 'Remove ' + (index === 0 ? 'A' : 'B') : 'Compare'
    return (
      <button
        className="run-pin"
        aria-pressed={index >= 0}
        title={label}
        aria-label={label + ' · ' + t.model + ' · ' + value(t, 'timestamp') + ' · ' + t.id.slice(0, 8)}
        disabled={index < 0 && pair.length === 2}
        onClick={(e) => {
          e.stopPropagation()
          const ids = pair.map((r) => r.id)
          if (index >= 0) ids.splice(index, 1)
          else ids.push(t.id)
          pin(ids)
          compare(ids.length === 2)
        }}
      >
        {index === 0 ? 'A' : index === 1 ? 'B' : <Plus />}
      </button>
    )
  }
  const [page, go] = useState(0)
  const limit = 50
  const q = search.trim().toLowerCase()
  const searching = !!q
  const index = useMemo(
    () =>
      searching
        ? rows.map((r) =>
            [r.endpoint, r.id, r.stop_reason, ...keys.map((k) => value(r, k))].join(' ').toLowerCase(),
          )
        : null,
    [rows, searching],
  )
  const filtered = useMemo(() => {
    const matches = rows.filter((_, i) => !index || index[i].includes(q))
    return matches.sort((a, b) => {
      const l = a[sort],
        r = b[sort]
      if (l == null || r == null) return l == null ? Number(r != null) : -1
      const d = typeof l === 'number' ? l - Number(r) : value(a, sort).localeCompare(value(b, sort))
      return desc ? -d : d
    })
  }, [rows, index, q, sort, desc])
  const current = Math.min(page, Math.max(0, Math.ceil(filtered.length / limit) - 1))
  const visible = filtered.slice(current * limit, (current + 1) * limit)
  const table = useRef<HTMLDivElement>(null)
  useEffect(() => {
    table.current?.scrollTo(0, 0)
  }, [current, q, sort, desc])
  return (
    <section className="metric-panel trace-log">
      <div className="metric-line">
        <h2>
          Request history <small>{filtered.length.toLocaleString()}</small>
        </h2>
        <div className="trace-tools">
          {live && (
            <span>
              <i className="online" /> Live
            </span>
          )}
          <label>
            <Search />
            <input
              type="search"
              aria-label="Search traces"
              placeholder="Search traces…"
              autoComplete="off"
              value={search}
              onChange={(e) => {
                query(e.target.value)
                go(0)
              }}
            />
          </label>
        </div>
      </div>
      {!!rows.length && (
        <div className="run-tools">
          <span role="status">
            {pair.length === 0
              ? 'Select two runs to compare'
              : pair.length === 1
                ? 'A selected · Choose run B'
                : 'Two runs selected'}
          </span>
          {pair.length === 2 && (
            <button aria-haspopup="dialog" onClick={() => compare(true)}>
              Compare A/B
            </button>
          )}
          {pair.length > 0 && <button onClick={() => pin([])}>Clear</button>}
        </div>
      )}
      <div className="trace-sort filters">
        <select
          aria-label="Sort request history"
          value={sort}
          onChange={(e) => {
            order(e.target.value as Column)
            go(0)
          }}
        >
          {keys.map((key) => (
            <option value={key} key={key}>
              Sort by {columns[key]}
            </option>
          ))}
        </select>
        <button
          aria-label={desc ? 'Sort ascending' : 'Sort descending'}
          onClick={() => {
            reverse(!desc)
            go(0)
          }}
        >
          {desc ? <ArrowDown /> : <ArrowUp />}
        </button>
      </div>
      <div className="trace-table" ref={table}>
        <div className="trace-cards">
          {visible.map((t) => (
            <div key={t.id}>
              {pinButton(t)}
              <button aria-haspopup="dialog" onClick={() => open(t)}>
                <strong>{value(t, 'model')}</strong>
                <span className={'result ' + t.status}>{t.status}</span>
                <span>
                  {value(t, 'timestamp')} · {t.source}
                </span>
                <span>{t.gen_speed != null && value(t, 'gen_speed') + ' tok/s'}</span>
              </button>
            </div>
          ))}
        </div>
        <table aria-label="Inference traces">
          <thead>
            <tr>
              <th scope="col">A/B</th>
              {keys.map((k) => (
                <th key={k} aria-sort={k === sort ? (desc ? 'descending' : 'ascending') : 'none'}>
                  <button
                    onClick={() => {
                      reverse(k === sort ? !desc : false)
                      order(k)
                      go(0)
                    }}
                  >
                    {columns[k]}
                    {k === sort && (desc ? <ArrowDown /> : <ArrowUp />)}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map((t) => (
              <tr key={t.id} onClick={() => open(t)}>
                <td>{pinButton(t)}</td>
                {keys.map((k) => (
                  <td key={k}>
                    {k === 'model' ? (
                      <div title={value(t, k)}>
                        {t.model || '—'} {quantLabel(t) && <small>{quantLabel(t)}</small>}
                      </div>
                    ) : k === 'status' ? (
                      <span className={'result ' + t.status}>{t.status}</span>
                    ) : k === 'timestamp' ? (
                      <button
                        aria-haspopup="dialog"
                        title={'View trace · ' + new Date(t.timestamp).toLocaleString()}
                      >
                        {value(t, k)}
                      </button>
                    ) : (
                      value(t, k)
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!filtered.length && (
        <p className="no-rows" role="status">
          {loading ? (
            'Loading request history…'
          ) : q ? (
            'No traces match your search.'
          ) : !live ? (
            'Request history unavailable.'
          ) : reset ? (
            'No requests match these filters.'
          ) : (
            <>
              No saved runs yet. Send a message in <a href="#chat">Chat</a> or run inference with the CLI.
            </>
          )}
          {live && !q && reset && <button onClick={reset}>Show all saved runs</button>}
        </p>
      )}
      {filtered.length > limit && (
        <div className="pager">
          <button aria-label="Previous page" disabled={!current} onClick={() => go(current - 1)}>
            <ChevronLeft />
          </button>
          Page {current + 1} of {Math.ceil(filtered.length / limit)}
          <button
            aria-label="Next page"
            disabled={(current + 1) * limit >= filtered.length}
            onClick={() => go(current + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      )}
      {selected && <Drawer trace={selected} close={() => open(undefined)} />}
      {comparing && pair.length === 2 && (
        <TraceComparison
          a={pair[0]}
          b={pair[1]}
          close={() => compare(false)}
          swap={() => pin([pair[1].id, pair[0].id])}
        />
      )}
    </section>
  )
}
