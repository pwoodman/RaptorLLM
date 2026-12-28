import { useMemo, useEffect, useRef, useState, type ReactNode } from 'react'
import { ArrowUp, Boxes, Check, Copy, Download, MessageSquare, RefreshCw, Square } from 'lucide-react'
import { Drive } from './Drive'
import { Folder } from './Folder'
import { Sharing } from './Sharing'
import { LibraryFolders } from './LibraryFolders'
import { ContextButton, Effort, Tune } from './Controls'
import { Conversations } from './Conversations'
import {
  budget,
  defaults,
  inputMessages,
  parameters,
  readLocal,
  saveLocal,
  type Config,
  type Estimate,
} from './generation'
import Markdown from 'react-markdown'
import {
  api,
  busy,
  bytes,
  complete,
  percent,
  type LocalModel,
  type Message,
  type ModelProgress,
  type Queue,
  type Status,
} from './api'
import { DownloadProgress, modelLabel } from './Activity'

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty">
      {children}
      <a className="primary" href="#hub">
        Explore models
      </a>
    </div>
  )
}

export function Library({
  driveVersion,
  models,
  pending,
  action,
  error,
  queue,
  companions,
  active,
  refresh,
  chat,
}: {
  driveVersion?: string
  models: LocalModel[]
  pending?: ModelProgress
  action: (id: string, loaded: boolean) => void
  error: string
  queue: Queue
  active?: Status['active']
  companions: LocalModel[]
  refresh: () => void
  chat: (id: string) => void
}) {
  return (
    <>
      <div className="row">
        <h1>My models</h1>
        <a className="primary" href="#hub">
          <Download />
          Browse models
        </a>
      </div>
      <LibraryFolders queue={queue} refresh={refresh} companions={companions} count={models.length} />
      {error && <p role="alert">{error}</p>}
      {!models.length && (
        <Empty>
          <Boxes />
          <h2>No local models</h2>
          <p>Add a folder with existing GGUF files or download a model from the hub.</p>
        </Empty>
      )}
      {models.map((m, i) => {
        const duplicate = models.findIndex((other) => other.id.toLowerCase() === m.id.toLowerCase()) !== i
        const loaded = m.residency === 'active_gpu'
        const changing = !duplicate && pending?.id === m.id ? modelLabel(pending) : ''
        return (
          <article className="row panel" key={m.path || m.id}>
            <div className="model-info">
              <h2>{m.id}</h2>
              {m.path && <small>{m.path}</small>}
              {duplicate && (
                <p role="alert">
                  Another model uses this name. Rename the file and rescan to select it separately.
                </p>
              )}
              <p>
                {m.arch} · {m.quant} · {bytes(m.size_bytes)} · {changing || (loaded ? 'Loaded' : 'On disk')}
                {!!m.requested_context && (
                  <>
                    {' '}
                    · {(active?.id === m.id
                      ? active.max_ctx
                      : m.requested_context
                    ).toLocaleString()} tokens {active?.id === m.id ? 'loaded' : 'requested'}
                  </>
                )}
              </p>
            </div>
            {!duplicate && (
              <div className="actions">
                <ContextButton
                  model={m}
                  active={active?.id === m.id ? active.max_ctx : undefined}
                  refresh={refresh}
                  disabled={!!pending}
                />
                {m.modalities.includes('text') && (
                  <button className="secondary" onClick={() => chat(m.id)}>
                    <MessageSquare />
                    Chat
                  </button>
                )}
                <button className="secondary" disabled={!!pending} onClick={() => action(m.id, loaded)}>
                  {changing ? changing + '…' : loaded ? 'Unload' : 'Load'}
                </button>
              </div>
            )}
            {!duplicate && driveVersion && m.engine === 'native-vulkan' && m.modalities.includes('text') && (
              <Drive
                key={m.id}
                id={m.id}
                version={driveVersion}
                active={active?.id === m.id ? active : undefined}
                refresh={refresh}
              />
            )}
          </article>
        )
      })}
    </>
  )
}

export function Downloads({ queue, refresh }: { queue: Queue; refresh: () => void }) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  async function update(op: string) {
    setPending(true)
    setError('')
    try {
      await api('hf/downloads/' + op, undefined, {})
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  return (
    <>
      <div className="row">
        <h1>Downloads</h1>
        {queue.downloads.some((j) => !busy(j)) && (
          <button className="secondary" disabled={pending} onClick={() => update('clear')}>
            Clear history
          </button>
        )}
      </div>
      <Folder queue={queue} refresh={refresh} />
      <p>
        <a className="link" href="#hub">
          Find models in the hub
        </a>
      </p>
      {error && <p role="alert">{error}</p>}
      {!queue.downloads.length && (
        <Empty>
          <Download />
          <h2>No downloads yet</h2>
        </Empty>
      )}
      {queue.downloads.map((j) => (
        <article className="panel" key={j.id}>
          <div className="row">
            <div>
              <h2>{j.repo}</h2>
              {j.models_dir && <small>{j.models_dir}</small>}
            </div>
            {j.state === 'done' ? (
              <a href="#models">My models</a>
            ) : (
              <button
                className="secondary"
                disabled={pending}
                onClick={() => update(j.id + (busy(j) ? '/cancel' : '/resume'))}
              >
                {busy(j) ? 'Cancel' : 'Resume'}
              </button>
            )}
          </div>
          <p>{j.files.map((f) => f.name).join(', ')}</p>
          <DownloadProgress job={j} />
          <p>
            {j.state} · {j.total > 0 && percent(j.done, j.total) + ' · '}
            {bytes(j.done)}
            {j.total > 0 && ' / ' + bytes(j.total)} {j.speed > 0 && ' · ' + bytes(j.speed) + '/s'}
          </p>
          {j.error && <p role="alert">{j.error}</p>}
        </article>
      ))}
    </>
  )
}

export function selectedChatModel(models: LocalModel[], selected: string) {
  return models.find((m) => m.id === selected) || models.find((m) => m.residency === 'active_gpu') || models[0]
}

export function Chat({
  models,
  onColdStart,
  selected,
  select,
  visible,
  active,
  refresh,
}: {
  active?: Status['active']
  refresh?: () => void
  onColdStart?: (id: string) => void
  models: LocalModel[]
  selected: string
  select: (id: string) => void
  visible: boolean
}) {
  const [history, setHistory] = useState<Message[]>([])
  const [text, setText] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState('')
  const controller = useRef<AbortController | null>(null)
  const log = useRef<HTMLDivElement>(null)
  const current = selectedChatModel(models, selected)
  useEffect(() => () => controller.current?.abort(), [])
  useEffect(() => {
    if (visible && log.current) log.current.scrollTop = log.current.scrollHeight
  }, [history, visible])
  const id = current?.id || ''
  const native = current?.engine === 'native-vulkan'
  const guest = !refresh
  const key = 'raptor-generation-v1:' + id
  const [configs, setConfigs] = useState<Map<string, Config>>(() => new Map())
  const cfg = useMemo(
    () => configs.get(key) ?? (guest ? defaults : readLocal(key, defaults)),
    [key, configs, guest],
  )
  const [editing, setEditing] = useState<number>()
  const [count, setCount] = useState<{ id: string; key: string; result?: Estimate }>()
  const [copied, setCopied] = useState<number>()
  const prior = editing == null ? history : history.slice(0, editing)
  const windowSize = active?.id === id ? active?.max_ctx : current?.max_ctx || current?.requested_context
  const estimateKey = JSON.stringify([
    id,
    windowSize,
    current?.residency,
    editing,
    history.length,
    history.at(-1)?.content.length,
    text,
    cfg,
  ])
  const estimate = count?.key === estimateKey ? count.result : undefined
  const capabilities = count?.id === id ? count.result : undefined
  const capacity = estimate?.context || windowSize
  const room = estimate ? estimate.context - estimate.tokens : undefined
  const full = room != null && room <= 0
  const limited = room != null && room < cfg.limit
  function apply(next: Config) {
    setConfigs((old) => new Map(old).set(key, next))
    if (!guest && !saveLocal(key, next)) setError('Settings are only available until this tab closes.')
  }
  useEffect(() => {
    if (!visible || guest || !native || !id || streaming) return
    const ctrl = new AbortController()
    const timer = setTimeout(() => {
      const draft: Message = { role: 'user', content: text.trim() }
      api<Estimate>('chat/estimate', ctrl.signal, {
        model: id,
        messages: inputMessages(cfg, [...prior, draft]),
        ...parameters(cfg, true),
      }).then(
        (result) => {
          if (!ctrl.signal.aborted) setCount({ id, key: estimateKey, result })
        },
        () => {
          if (!ctrl.signal.aborted) setCount({ id, key: estimateKey })
        },
      )
    }, 400)
    return () => {
      clearTimeout(timer)
      ctrl.abort()
    }
  }, [estimateKey, visible, guest, native, streaming, history])
  async function send(retry = false) {
    if ((!retry && !text.trim()) || streaming || !current || (!retry && full)) return
    const ctrl = new AbortController()
    controller.current = ctrl
    const messages: Message[] = retry
      ? history.slice(0, -1)
      : [...prior, { role: 'user', content: text.trim() }]
    const answer: Message = { role: 'assistant', model: id, content: '', reasoning: '' }
    const start = performance.now()
    let timedOut = false
    const timer = cfg.timeout
      ? setTimeout(() => {
          timedOut = true
          ctrl.abort()
        }, cfg.timeout * 1000)
      : undefined
    select(id)
    if (current.residency !== 'active_gpu') onColdStart?.(id)
    setStreaming(true)
    setHistory(messages)
    if (!retry) setText('')
    setEditing(undefined)
    setError('')
    function show() {
      setHistory([...messages, { ...answer }])
    }
    try {
      const params = parameters(cfg, native, capabilities?.budget)
      for await (const part of complete(id, inputMessages(cfg, messages), ctrl.signal, params, (stats) => {
        answer.stats = { ...answer.stats, ...stats }
      })) {
        if (!part.content && !part.reasoning) continue
        if (answer.stats?.first == null) {
          onColdStart?.('')
          answer.stats = { ...answer.stats, first: performance.now() - start }
        }
        answer.content += part.content
        answer.reasoning += part.reasoning
        show()
      }
      if (!answer.content && !answer.reasoning)
        throw new Error('No text returned. Try a larger reply limit or remove stop sequences.')
      show()
    } catch (e) {
      if (timedOut) setError('Time limit reached. Increase the time limit in generation settings to retry.')
      else if (!ctrl.signal.aborted) setError((e as Error).message)
      if (!answer.content) {
        if (!retry) {
          setText(text)
          setEditing(editing)
        }
        setHistory(history)
      } else {
        answer.stats = { ...answer.stats, finish: ctrl.signal.aborted ? 'Stopped' : 'Interrupted' }
        show()
      }
    } finally {
      clearTimeout(timer)
      onColdStart?.('')
      setStreaming(false)
      refresh?.()
    }
  }
  return (
    <div className="chat">
      <div className="row">
        <h1>Chat</h1>
        <div className="actions">
          {!guest && (
            <Conversations
              model={id}
              history={history}
              disabled={streaming}
              restore={(c) => {
                setHistory(c.messages)
                setText('')
                setEditing(undefined)
                setCount(undefined)
                if (models.some((m) => m.id === c.model)) {
                  select(c.model)
                  setError('')
                } else setError('Saved model unavailable. Choose another model before sending.')
              }}
            />
          )}
          <button
            className="secondary"
            disabled={streaming}
            onClick={() => {
              if (
                (history.length || text.trim()) &&
                !window.confirm('Start a new chat? Unsaved messages and your draft will be cleared.')
              )
                return
              setHistory([])
              setEditing(undefined)
              setText('')
              setError('')
            }}
          >
            New chat
          </button>
        </div>
      </div>
      {!current ? (
        <Empty>
          <MessageSquare />
          <h2>No chat model available</h2>
          <p>Get a text model to start a conversation.</p>
        </Empty>
      ) : (
        <>
          <div className="chat-options">
            <select
              aria-label="Chat model"
              value={current.id}
              disabled={streaming}
              onChange={(e) => select(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id}>{m.id}</option>
              ))}
            </select>
            <Effort cfg={cfg} change={apply} disabled={streaming} />
            <Tune
              cfg={cfg}
              apply={apply}
              guest={guest}
              native={native}
              estimate={capabilities}
              disabled={streaming}
            />
          </div>
          <div className="messages" ref={log} role="log">
            {!history.length && (
              <div className="empty">
                <MessageSquare />
                <h2>Start a conversation</h2>
                <p>
                  Sending loads the model.{' '}
                  {guest ? (
                    'This chat stays in this tab.'
                  ) : (
                    <>
                      Use History to save a copy.{' '}
                      <a href="/ui">Open Studio for documents, images and audio.</a>
                    </>
                  )}
                </p>
              </div>
            )}
            {history.map((m, i) => (
              <article key={i} className={m.role}>
                <div className="row">
                  <strong>{m.role === 'user' ? 'You' : m.model || 'Assistant'}</strong>
                  {!streaming && (
                    <div className="actions">
                      {m.content && (
                        <button
                          onClick={async () => {
                            try {
                              await navigator.clipboard.writeText(m.content)
                              setCopied(i)
                              setTimeout(() => setCopied(undefined), 1600)
                            } catch {
                              setError('Clipboard unavailable. Select the text to copy it.')
                            }
                          }}
                        >
                          {copied === i ? 'Copied' : 'Copy'}
                        </button>
                      )}
                      {m.role === 'user' && (
                        <button
                          onClick={() => {
                            setText(m.content)
                            setEditing(i)
                            setError('')
                          }}
                        >
                          Edit
                        </button>
                      )}
                      {m.role === 'assistant' && i === history.length - 1 && editing == null && (
                        <button onClick={() => void send(true)}>Retry</button>
                      )}
                    </div>
                  )}
                </div>
                {m.reasoning && (
                  <details>
                    <summary>Reasoning</summary>
                    {m.reasoning}
                  </details>
                )}
                {m.role === 'user' ? (
                  <p>{m.content}</p>
                ) : (
                  <Markdown
                    skipHtml
                    components={{
                      img: () => null,
                      a: ({ href, children }) =>
                        href && /^https?:\/\//.test(href) ? (
                          <a href={href} target="_blank" rel="noreferrer">
                            {children}
                          </a>
                        ) : (
                          <>{children}</>
                        ),
                    }}
                  >
                    {m.content}
                  </Markdown>
                )}
                {m.stats && (
                  <small className="run-stats">
                    {[
                      m.stats.prompt != null && m.stats.prompt + ' in',
                      m.stats.tokens != null && m.stats.tokens + ' out',
                      m.stats.first != null && (m.stats.first / 1000).toFixed(2) + ' s to first token',
                      m.stats.speed && m.stats.speed.toFixed(1) + ' tok/s',
                      m.stats.finish === 'length'
                        ? 'Token limit reached'
                        : m.stats.finish !== 'stop' && m.stats.finish,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </small>
                )}
                {!streaming && m.role === 'assistant' && !m.content && (
                  <p role="alert">No final answer. Lower thinking or increase the reply limit, then retry.</p>
                )}
              </article>
            ))}
            {streaming && <p role="status">Generating…</p>}
          </div>
          {error && <p role="alert">{error}</p>}
          {editing != null && (
            <div className="row">
              Sending replaces this turn and later replies.
              <button
                onClick={() => {
                  setEditing(undefined)
                  setText('')
                }}
              >
                Cancel edit
              </button>
            </div>
          )}
          <div className="usage">
            <div>
              {estimate && (
                <progress aria-label="Prompt tokens" value={estimate.tokens} max={estimate.context} />
              )}
              <small>
                {estimate ? estimate.tokens.toLocaleString() + ' / ' : ''}
                {capacity
                  ? capacity.toLocaleString() +
                    ' ' +
                    (estimate?.loaded || active?.id === id ? 'loaded' : 'requested')
                  : 'Context unavailable'}
                {' · '}
                {cfg.limit.toLocaleString()} reply max
                {budget(cfg) > 0 && capabilities?.budget
                  ? ' · ' +
                    budget({
                      ...cfg,
                      limit: Math.min(cfg.limit, Math.max(0, room ?? cfg.limit)),
                    }).toLocaleString() +
                    ' reasoning max'
                  : ''}
                {cfg.turns > 0 ? ' · Last ' + cfg.turns + ' turns' : ''}
                {cfg.json ? ' · JSON' : ''}
              </small>
              {!streaming && limited && (
                <p role="alert">
                  {full
                    ? 'Prompt too long. Limit previous turns or enlarge the context.'
                    : 'Only ' + room + ' tokens left for this reply, including reasoning.'}
                </p>
              )}
              {!streaming && native && count?.key === estimateKey && !estimate && (
                <p>Count unavailable. The server will check before generation.</p>
              )}
              {capabilities?.always && <p>This model requires reasoning.</p>}
              {native && !guest && capabilities && !capabilities.effort && capabilities.budget && (
                <p>Effort levels set a token budget for this template.</p>
              )}
              {(!native || capabilities?.budget === false) && (
                <p>Separate reasoning limits unavailable. Thinking depends on the template.</p>
              )}
            </div>
            {refresh && (
              <ContextButton
                key={id}
                model={current}
                active={active?.id === id ? active.max_ctx : undefined}
                refresh={refresh}
                disabled={streaming}
              />
            )}
          </div>
          <form
            className="compose"
            onSubmit={(e) => {
              e.preventDefault()
              void send()
            }}
          >
            <textarea
              rows={2}
              disabled={streaming}
              aria-label="Message"
              placeholder="Message the selected model…"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault()
                  void send()
                }
              }}
            />
            {streaming ? (
              <button
                type="button"
                className="primary"
                aria-label="Stop generation"
                onClick={() => controller.current?.abort()}
              >
                <Square />
              </button>
            ) : (
              <button className="primary" disabled={!text.trim() || full} aria-label="Send message">
                <ArrowUp />
              </button>
            )}
          </form>
        </>
      )}
    </div>
  )
}

export function Monitor({ status }: { status: Status }) {
  const [copied, setCopied] = useState(false)
  const { active, gpu, host_memory: ram } = status
  const endpoint = location.origin + '/v1'
  return (
    <>
      <h1>API server</h1>
      <p>Full-access API base URL · Keep this address private</p>
      <div className="panel row">
        <code>{endpoint}</code>
        <button
          className="secondary"
          onClick={async () => {
            await navigator.clipboard.writeText(endpoint)
            setCopied(true)
          }}
        >
          {copied ? <Check /> : <Copy />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <Sharing />
      <section className="panel">
        <h2>Engine activity</h2>
        <dl>
          {Object.entries({
            'Active native model': active?.id || 'None',
            Backend: active?.backend || '—',
            'Context window': active?.max_ctx.toLocaleString() || '—',
            Requests: status.requests_total,
            'Prompt tokens': status.prompt_tokens_total,
            'Generated tokens': status.tokens_generated_total,
            'GPU utilization': gpu ? gpu.gpu_busy_percent + '%' : 'Unavailable',
            VRAM:
              gpu && gpu.vram_total_bytes
                ? bytes(gpu.vram_used_bytes) + ' / ' + bytes(gpu.vram_total_bytes)
                : 'Unavailable',
            'Available RAM': ram.total_bytes
              ? bytes(ram.available_bytes) + ' / ' + bytes(ram.total_bytes)
              : 'Unavailable',
          }).map(([k, v]) => (
            <div className="row" key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>
    </>
  )
}

const idleMinutes = [2, 5, 10, 15, 30, 60]

function IdleTimeout({ seconds }: { seconds: number }) {
  const [choice, setChoice] = useState(
    seconds === 0 || idleMinutes.includes(seconds / 60) ? String(seconds) : 'custom',
  )
  return (
    <>
      <label>
        Unload idle models after
        <select
          name={choice === 'custom' ? undefined : 'timeout'}
          value={choice}
          onChange={(e) => setChoice(e.target.value)}
        >
          {idleMinutes.map((minutes) => (
            <option key={minutes} value={minutes * 60}>
              {minutes} minutes{minutes === 15 ? ' (default)' : ''}
            </option>
          ))}
          <option value="0">Never</option>
          <option value="custom">Custom…</option>
        </select>
      </label>
      {choice === 'custom' && (
        <label>
          Idle time in seconds
          <input type="number" name="timeout" required min="1" max="86400" defaultValue={seconds || 900} />
        </label>
      )}
      <small>The timer restarts after each reply. This setting applies to everyone using this server.</small>
    </>
  )
}

export function Settings({
  queue,
  status,
  refresh,
  reason,
}: {
  queue: Queue
  status?: Status
  refresh: () => void
  reason: string
}) {
  const [key, setKey] = useState(sessionStorage.getItem('raptor-key') || '')
  const [result, setResult] = useState('')
  const [pending, setPending] = useState(false)
  async function save(form: HTMLFormElement) {
    setPending(true)
    setResult('')
    const fields = new FormData(form)
    try {
      const gpu = fields.get('gpu')
      const changed = gpu !== null && gpu !== (status?.selected_gpu ?? 'auto')
      const res = await api<{ unloaded: boolean }>('settings', undefined, {
        sleep_idle_seconds: Number(fields.get('timeout')),
        gpu: changed ? gpu : undefined,
      })
      setResult(res.unloaded ? 'Settings saved. The previous model was unloaded.' : 'Settings saved.')
      refresh()
    } catch (e) {
      setResult((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  return (
    <>
      <h1>Settings</h1>
      {status && (
        <p>
          <a className="link" href="#server">
            Manage online sharing and guest API keys →
          </a>
        </p>
      )}
      {status && <Folder queue={queue} refresh={refresh} />}
      <form
        className="panel settings"
        onSubmit={(e) => {
          e.preventDefault()
          sessionStorage.setItem('raptor-key', key.trim())
          refresh()
        }}
      >
        <h2>Engine connection</h2>
        <p>{status ? 'Connected to ' + location.origin : reason}</p>
        {!status && (
          <p>
            When you’re ready, start <code>RaptorLLM.exe</code> and open <code>http://127.0.0.1:8090/</code>{' '}
            in your browser.
          </p>
        )}
        <label>
          API key (optional)
          <input type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} />
        </label>
        <small>Stored for this browser tab only.</small>
        <button className="secondary">
          <RefreshCw />
          Save and reconnect
        </button>
      </form>
      {status && (
        <form
          className="panel settings"
          onSubmit={(e) => {
            e.preventDefault()
            void save(e.currentTarget)
          }}
        >
          <h2>Runtime settings</h2>
          <IdleTimeout key={status.sleep_idle_seconds} seconds={status.sleep_idle_seconds} />
          {!!status.gpu_devices.length && (
            <label>
              GPU (changing this unloads the model)
              <select name="gpu" defaultValue={status.selected_gpu ?? 'auto'}>
                <option value="auto">Automatic</option>
                {status.gpu_devices.map((d) => (
                  <option key={d.index} value={String(d.index)}>
                    {d.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button className="primary" disabled={pending}>
            Apply settings
          </button>
          {result && <p role="status">{result}</p>}
        </form>
      )}
    </>
  )
}
