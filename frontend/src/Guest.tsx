import { useEffect, useState } from 'react'
import { KeyRound, RefreshCw } from 'lucide-react'
import { guestModels, type LocalModel } from './api'
import { Chat, selectedChatModel } from './Engine'
import logo from './raptor.svg?inline'
import release from '../../drive/version.txt?raw'

export function Guest() {
  const [models, setModels] = useState<LocalModel[]>()
  const [selected, select] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(false)
  const [checking, setChecking] = useState(true)
  useEffect(() => {
    document.title = 'Shared chat · RaptorLLM'
    const ctrl = new AbortController()
    setChecking(true)
    setError('')
    guestModels(AbortSignal.any([ctrl.signal, AbortSignal.timeout(15000)])).then(
      (data) => {
        if (ctrl.signal.aborted) return
        setModels(data)
        setEditing(false)
        setChecking(false)
      },
      (e) => {
        if (ctrl.signal.aborted) return
        setError(e.message)
        setEditing(true)
        setChecking(false)
      },
    )
    return () => ctrl.abort()
  }, [attempt])

  const model = !editing && models ? selectedChatModel(models, selected)?.id : undefined
  return (
    <div className="guest">
      <div className="row">
        <strong>
          <img src={logo} alt="" /> RaptorLLM · Shared chat
        </strong>
        <button className="secondary" onClick={() => setEditing(!editing)} disabled={!models || checking}>
          <KeyRound /> Connection
        </button>
      </div>
      {editing && (
        <form
          className="settings panel"
          onSubmit={(e) => {
            e.preventDefault()
            const key = String(new FormData(e.currentTarget).get('key')).trim()
            if (key) sessionStorage.setItem('raptor-guest-key', key)
            else sessionStorage.removeItem('raptor-guest-key')
            e.currentTarget.reset()
            setAttempt((n) => n + 1)
          }}
        >
          <h2>Connect to this engine</h2>
          <p>Ask the host for a guest key. Leave it blank for open access. The key stays in this tab.</p>
          <label>
            Guest API key
            <input name="key" type="password" autoComplete="off" />
          </label>
          {error && <p role="alert">{error}</p>}
          <button className="primary" disabled={checking}>
            Connect
          </button>
        </form>
      )}
      {checking && <p role="status">Connecting…</p>}
      {models && (
        <div hidden={editing}>
          {models.length ? (
            <Chat models={models} selected={selected} select={select} visible={!editing} />
          ) : (
            <div className="empty">
              <h2>No chat models available</h2>
              <p>Ask the host to add a text model, then refresh.</p>
              <button className="secondary" onClick={() => setAttempt((n) => n + 1)}>
                <RefreshCw />
                Refresh
              </button>
            </div>
          )}
        </div>
      )}
      <footer className="statusbar">
        <div className="model-link">
          {model && <strong title={model}>{model}</strong>}
          <small>RaptorLLM v{release.trim()}</small>
        </div>
      </footer>
    </div>
  )
}
