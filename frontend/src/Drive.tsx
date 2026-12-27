import { useEffect, useState } from 'react'
import { Cpu, Download, HardDrive, RotateCcw } from 'lucide-react'
import { api, type Status } from './api'
import './drive.css'

type Info = {
  model: string
  family: string
  source: 'local' | 'github' | 'automatic' | 'off' | 'invalid'
  rules?: number
  github?: string
  unloaded: boolean
  version: string
}
const modes = {
  automatic: 'Automatic',
  local: 'Built locally',
  github: 'GitHub pack',
  off: 'Off',
  invalid: 'Saved pack incompatible',
}
const actions = {
  build: 'Build locally',
  download: 'Download from GitHub',
  auto: 'Restore automatic',
  off: 'Turn off',
}

export function Drive({
  status,
  selected,
  select,
  refresh,
}: {
  status: Status
  selected: string
  select: (s: string) => void
  refresh: () => void
}) {
  const models = status.models.filter(
    (m, i, all) =>
      !m.is_mmproj &&
      m.engine === 'native-vulkan' &&
      m.modalities.includes('text') &&
      all.findIndex((v) => v.id.toLowerCase() === m.id.toLowerCase()) === i,
  )
  const id =
    models.find((m) => m.id === selected)?.id ??
    models.find((m) => m.id === status.active?.id)?.id ??
    models[0]?.id
  const [info, setInfo] = useState<Info>()
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState('')
  const [examples, setExamples] = useState('')
  const [revision, retry] = useState(0)
  const current = info?.model === id ? info : undefined
  const active = id === status.active?.id ? status.active : undefined
  const live = active?.raptor
  useEffect(() => {
    setNote('')
    setError('')
    setInfo(undefined)
    setExamples('')
    if (!id || !status.drive_available) return
    const ctrl = new AbortController()
    api<Info>('drive', ctrl.signal, { model: id, action: 'inspect' }).then(
      (data) => {
        if (!ctrl.signal.aborted) setInfo(data)
      },
      (err) => {
        if (!ctrl.signal.aborted) setError(err.message)
      },
    )
    return () => ctrl.abort()
  }, [id, revision, status.drive_available])
  async function change(action: keyof typeof actions) {
    if (!id || busy || !current) return
    if (
      (active || current.source === 'local' || current.source === 'github') &&
      !confirm(
        'Apply this change to ' +
          id +
          '? This replaces its saved drafter and unloads the model if it is active.',
      )
    )
      return
    setBusy(actions[action])
    setError('')
    setNote('')
    try {
      const result = await api<Info>('drive', undefined, {
        model: id,
        action,
        ...(action === 'build' ? { examples } : {}),
      })
      setInfo(result)
      setNote((result.unloaded ? 'Model unloaded. ' : '') + 'Saved. The next load will use this setting.')
      setExamples('')
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy('')
    }
  }
  return (
    <section className="drive">
      <h1>Raptor Drive</h1>
      <p>
        Manage coding drafters for downloaded models. The engine checks every suggestion against the loaded
        model.
      </p>
      {!status.drive_available ? (
        <p>Open the local Windows Vulkan server to manage drafters.</p>
      ) : !id ? (
        <div className="empty">
          <HardDrive />
          <h2>No compatible models found</h2>
          <a className="secondary" href="#models">
            Add a model folder
          </a>
        </div>
      ) : (
        <>
          <div className="panel settings">
            <label>
              Downloaded model
              <select value={id} disabled={!!busy} onChange={(e) => select(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id}>{m.id}</option>
                ))}
              </select>
            </label>
            {!current && !error && <p role="status">Checking the model and tokenizer…</p>}
            {current && (
              <>
                <div className="drive-status">
                  <span>
                    Architecture<strong>{current.family}</strong>
                  </span>
                  <span>
                    Drafter<strong>{modes[current.source]}</strong>
                  </span>
                  <span>
                    Rules<strong>{(live?.rules ?? current.rules)?.toLocaleString() ?? 'On load'}</strong>
                  </span>
                </div>
                {active && (
                  <p>
                    {live
                      ? 'Since load · ' +
                        live.accepted.toLocaleString() +
                        ' of ' +
                        live.proposed.toLocaleString() +
                        ' proposed tokens accepted.'
                      : 'Raptor drafting is inactive for this load.'}
                  </p>
                )}
                <small>
                  Automatic mode learns token patterns from 60 coding examples. Native MTP remains available.
                  For coding in Chat, use Thinking Off and temperature 0. Constrained or concurrent requests
                  may skip drafting.
                </small>
                <div className="actions">
                  {current.source !== 'automatic' && (
                    <button className="secondary" disabled={!!busy} onClick={() => change('auto')}>
                      <RotateCcw /> Restore automatic
                    </button>
                  )}
                  {current.source !== 'off' && (
                    <button className="secondary" disabled={!!busy} onClick={() => change('off')}>
                      Turn off
                    </button>
                  )}
                </div>
              </>
            )}
          </div>
          {current && (
            <div className="drive-grid">
              <section className="panel settings">
                <h2>
                  <Cpu /> Build on this PC
                </h2>
                <p>
                  Fit a small token prediction model with this GGUF’s tokenizer. Add optional code examples to
                  the built-in set.
                </p>
                <label>
                  Extra code samples
                  <textarea
                    value={examples}
                    onChange={(e) => setExamples(e.target.value)}
                    disabled={!!busy}
                    rows={4}
                    maxLength={65536}
                    placeholder="One example per line"
                    spellCheck={false}
                  />
                </label>
                <small>
                  Up to 64 KiB. Patterns can retain parts of your code. Leave out secrets. Nothing is
                  uploaded.
                </small>
                <button className="primary" disabled={!!busy} onClick={() => change('build')}>
                  Build locally
                </button>
              </section>
              <section className="panel settings">
                <h2>
                  <Download /> Prebuilt pack
                </h2>
                <p>
                  {current.github
                    ? 'A compatible drafter is available from the RaptorLLM GitHub release.'
                    : 'There is no matching GitHub pack for this tokenizer. Build one locally or use automatic mode.'}
                </p>
                {current.github && (
                  <>
                    <strong>{current.github}</strong>
                    <button className="secondary" disabled={!!busy} onClick={() => change('download')}>
                      Download from GitHub
                    </button>
                  </>
                )}
                <small>
                  Windows {current.version} · Close RaptorLLM and run Update RaptorLLM from Start to update
                  the engine and its pack catalog.
                </small>
                <a href="https://github.com/pwoodman/RaptorLLM/releases" target="_blank" rel="noreferrer">
                  View releases ↗
                </a>
              </section>
            </div>
          )}
          <div className="drive-message" role="status">
            {busy ? busy + '…' : note}
          </div>
          {error && (
            <div role="alert">
              {error}{' '}
              <button className="secondary" onClick={() => retry((v) => v + 1)}>
                Retry check
              </button>
            </div>
          )}
        </>
      )}
    </section>
  )
}
