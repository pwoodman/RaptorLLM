import { useEffect, useState } from 'react'
import { ChevronDown, Cpu, Download, HardDrive, RotateCcw } from 'lucide-react'
import { api, type Status } from './api'
import './drive.css'

type Measurement = { baseline: number; output: number; accepted: number; proposed: number; matched: boolean }
type Offer = {
  id: string
  version: string
  sha256: string
  size: number
  rules: number
  gpu: string
  code: Measurement
  audit: Measurement
}
const library = 'https://github.com/pwoodman/RaptorLLM/tree/main/drive'
type Info = {
  model: string
  family: string
  source: 'local' | 'github' | 'automatic' | 'off' | 'invalid'
  rules?: number
  offers: Offer[]
  installed_sha256?: string
  unloaded: boolean
  pack_version?: string | null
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
  check: 'Check GitHub',
  download: 'Download from GitHub',
  auto: 'Restore automatic',
  off: 'Turn off',
}

export function Drive({
  id,
  version,
  active,
  refresh,
}: {
  id: string
  version: string
  active: Status['active']
  refresh: () => void
}) {
  const [open, setOpen] = useState(false)
  const [info, setInfo] = useState<Info>()
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState('')
  const [examples, setExamples] = useState('')
  const [revision, retry] = useState(0)
  const current = info?.model === id ? info : undefined
  const [checked, setChecked] = useState(false)
  const [chosen, setChosen] = useState('')
  const pack = current?.offers.find((o) => o.sha256 === chosen)
  const installed = current?.offers.find((o) => o.sha256 === current.installed_sha256)
  const live = active?.raptor
  const savedVersion = current?.pack_version ?? installed?.version
  const shownVersion = active ? live?.pack_version : savedVersion
  useEffect(() => {
    if (!open) return
    setNote('')
    setError('')
    setInfo(undefined)
    setChecked(false)
    setChosen('')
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
  }, [id, revision, open])
  async function change(action: keyof typeof actions) {
    if (!id || busy || !current) return
    if (
      action !== 'check' &&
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
        ...(action === 'download' ? { sha256: pack?.sha256 } : {}),
        ...(action === 'build' ? { examples } : {}),
      })
      setInfo(result)
      setChecked(action === 'check' || action === 'download')
      if (action === 'check') {
        setChosen(result.offers[0]?.sha256 ?? '')
        setNote(
          result.offers.length
            ? ''
            : 'No matching release. Automatic mode and local builds remain available.',
        )
        return
      }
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
      <button
        type="button"
        className="drive-toggle"
        aria-expanded={open}
        disabled={!!busy}
        onClick={() => setOpen(!open)}
      >
        <HardDrive aria-hidden="true" />
        Raptor Drive v{version}
        {shownVersion && <span>Pack v{shownVersion}</span>}
        {active && <span>{live ? 'Loaded' : 'Inactive'}</span>}
        <ChevronDown aria-hidden="true" />
      </button>
      {open && (
        <>
          <div className="settings">
            {!current && !error && <p role="status">Checking the model and tokenizer…</p>}
            {current && (
              <>
                <div className="drive-status">
                  <span>
                    Architecture<strong>{current.family}</strong>
                  </span>
                  <span>
                    Drafter
                    <strong>
                      {modes[current.source]}
                      {savedVersion
                        ? ' · Pack v' + savedVersion
                        : current.installed_sha256
                          ? ' · ' + current.installed_sha256.slice(0, 8)
                          : ''}
                    </strong>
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
                <h3>
                  <Cpu /> Build on this PC
                </h3>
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
                <h3>
                  <Download /> Drafter releases
                </h3>
                <p>
                  Check for compatible packs without updating the engine. Your model and code stay on this PC.
                </p>
                <div className="actions">
                  <button className="secondary" disabled={!!busy} onClick={() => change('check')}>
                    {checked ? 'Check again' : 'Check GitHub'}
                  </button>
                  <a href={library} target="_blank" rel="noreferrer">
                    All models &amp; tests ↗
                  </a>
                </div>
                {pack && (
                  <>
                    <label>
                      Pack version
                      <select
                        value={pack.sha256}
                        disabled={!!busy}
                        onChange={(e) => setChosen(e.target.value)}
                      >
                        {current.offers.map((o, i) => (
                          <option key={o.sha256} value={o.sha256}>
                            {o.id} · v{o.version}
                            {i === 0 ? ' · latest' : ''}
                            {o === installed ? ' · installed' : ''}
                          </option>
                        ))}
                      </select>
                    </label>
                    <small>
                      {pack.rules.toLocaleString()} rules · {Math.ceil(pack.size / 1024)} KiB · {pack.gpu}
                    </small>
                    <table className="drive-results">
                      <caption>Output tokens/s on the test GPU</caption>
                      <thead>
                        <tr>
                          <th>Test</th>
                          <th>Drive off</th>
                          <th>With pack</th>
                          <th>Output</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(['code', 'audit'] as const).map((k) => (
                          <tr key={k}>
                            <th>{k === 'code' ? 'Rust' : 'Audit'}</th>
                            <td>{pack[k].baseline.toFixed(1)}</td>
                            <td>{pack[k].output.toFixed(1)}</td>
                            <td>{pack[k].matched ? 'Matched' : 'Differed'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <a
                      href={library + '/models/' + pack.id + '/' + pack.version}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Test details and acceptance ↗
                    </a>
                    <button
                      className="primary"
                      disabled={!!busy || pack === installed}
                      onClick={() => change('download')}
                    >
                      {pack === installed ? 'Installed' : 'Download v' + pack.version + ' from GitHub'}
                    </button>
                  </>
                )}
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
