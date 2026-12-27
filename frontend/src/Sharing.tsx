import { useEffect, useState } from 'react'
import { Check, Copy, Eye, EyeOff, Globe, KeyRound, Plus, Square } from 'lucide-react'
import { api } from './api'

type Info = { available: boolean } & (
  { running: false } | { running: true; port: number; lan: boolean; keys: { id: string; label: string }[] }
)

function CopyValue({ value, name }: { value: string; name: string }) {
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState(false)
  useEffect(() => {
    setCopied(false)
    setError(false)
  }, [value])
  return (
    <button
      type="button"
      className="secondary"
      aria-label={'Copy ' + name}
      disabled={!value}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value)
          setCopied(true)
          setError(false)
        } catch {
          setError(true)
        }
      }}
    >
      {copied ? (
        <>
          <Check /> Copied
        </>
      ) : (
        <>
          <Copy />
          {error ? 'Copy manually' : 'Copy'}
        </>
      )}
    </button>
  )
}

function Instructions({ port, lan }: { port: number; lan: boolean }) {
  const url = 'http://127.0.0.1:' + port
  const command = 'cloudflared tunnel --url ' + url
  return (
    <div className="share-help">
      <div className="row">
        <strong>Guest chat</strong>
        <a href={url} target="_blank" rel="noreferrer">
          Test locally ↗
        </a>
      </div>
      {lan ? (
        <>
          <p>
            Listening on all IPv4 interfaces over plain HTTP. On a trusted network, replace the host below
            with this computer’s LAN address.
          </p>
          <code>http://&lt;LAN-IP&gt;:{port}</code>
        </>
      ) : (
        <>
          <p>
            For a temporary internet link, install{' '}
            <a
              href="https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/"
              target="_blank"
              rel="noreferrer"
            >
              cloudflared
            </a>{' '}
            and run this command in a terminal. Traffic passes through Cloudflare.
          </p>
          <div className="row">
            <code>{command}</code>
            <CopyValue value={command} name="tunnel command" />
          </div>
          <p>
            Send guests the HTTPS link printed in the terminal. Keep it running while sharing and press Ctrl+C
            to close the tunnel. For a permanent setup, point an HTTPS reverse proxy at <code>{url}</code>.
          </p>
        </>
      )}
      <small>
        For API clients, append <code>/v1</code> to the guest link. Send keys separately. Quick Tunnels
        require <code>stream: false</code> in API clients.
      </small>
    </div>
  )
}

export function Sharing() {
  const [info, setInfo] = useState<Info>()
  const [lan, setLan] = useState(false)
  const [port, setPort] = useState('8091')
  const [open, setOpen] = useState(false)
  const [label, setLabel] = useState('')
  const [secret, setSecret] = useState('')
  const [reveal, setReveal] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (busy) return
    const ctrl = new AbortController()
    const refresh = () => {
      api<Info>('sharing', ctrl.signal).then(
        (data) => {
          if (!ctrl.signal.aborted) setInfo(data)
        },
        (e) => {
          if (!ctrl.signal.aborted) setError(e.message)
        },
      )
    }
    refresh()
    window.addEventListener('focus', refresh)
    return () => {
      ctrl.abort()
      window.removeEventListener('focus', refresh)
    }
  }, [busy])
  async function update(data: unknown) {
    setBusy(true)
    setError('')
    try {
      setInfo(await api<Info>('sharing', undefined, data))
      setOpen(false)
      setLabel('')
      setSecret('')
      setReveal(false)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  if (!info) return error ? <p role="alert">{error}</p> : null
  if (!info.available)
    return (
      <section className="panel">
        <h2>Remote administration enabled</h2>
        <p role="alert">
          We strongly recommend using an API key. Restart with local-only administration to share guest access
          separately.
        </p>
      </section>
    )
  const keyless = info.running ? !info.keys.length : open
  return (
    <section className="panel settings share">
      <div className="row">
        <h2>
          <Globe /> Online sharing
        </h2>
        {info.running ? (
          <button
            type="button"
            className="secondary"
            disabled={busy}
            onClick={() => update({ action: 'stop' })}
          >
            <Square /> Stop sharing
          </button>
        ) : (
          <small>Off</small>
        )}
      </div>
      <div>
        <p>
          Guests can use all your models through chat and the API. Your settings, saved chats and downloads
          stay private. Sharing and guest keys last until you stop sharing or exit RaptorLLM.
        </p>
        <p className={keyless ? 'share-warning' : 'share-tip'}>
          We strongly recommend an API key when sharing online.{' '}
          {keyless && 'Anyone who can reach this server can use your models without a key.'}
        </p>
      </div>
      {info.running && (
        <>
          <Instructions {...info} />
          <h2>{keyless ? 'Open access' : 'Active guest keys'}</h2>
          {info.keys.map((key) => (
            <div className="row share-entry" key={key.id}>
              <strong>
                <KeyRound /> {key.label}
              </strong>
              <button
                type="button"
                disabled={busy || info.keys.length === 1}
                className="secondary"
                onClick={() => update({ action: 'revoke', id: key.id })}
              >
                Revoke
              </button>
            </div>
          ))}
          {info.keys.length === 1 && (
            <small>Add another key before revoking the last one, or stop sharing.</small>
          )}
        </>
      )}
      <form
        className="settings"
        onSubmit={(e) => {
          e.preventDefault()
          const key = { label, secret }
          void update(
            info.running
              ? { action: 'add', key }
              : { action: 'start', port: Number(port), lan, open, keys: open ? [] : [key] },
          )
        }}
      >
        {!info.running && (
          <>
            <div className="share-fields">
              <label>
                Connection
                <select value={lan ? 'lan' : 'tunnel'} onChange={(e) => setLan(e.target.value === 'lan')}>
                  <option value="tunnel">HTTPS tunnel or proxy</option>
                  <option value="lan">Direct network access</option>
                </select>
              </label>
              <label>
                Guest port
                <input
                  required
                  type="number"
                  min="1"
                  max="65535"
                  value={port}
                  onChange={(e) => setPort(e.target.value)}
                />
              </label>
              <label>
                Access
                <select value={open ? 'open' : 'key'} onChange={(e) => setOpen(e.target.value === 'open')}>
                  <option value="key">Require API key</option>
                  <option value="open">No key · Open access</option>
                </select>
              </label>
            </div>
            <small>
              {lan
                ? 'Opens plain HTTP on every IPv4 interface. Use only on a trusted network.'
                : 'Starts a local guest port. Connect an HTTPS tunnel or reverse proxy to publish it online.'}
            </small>
          </>
        )}
        {(info.running || !open) && (
          <>
            <label>
              Key name
              <input
                required
                maxLength={64}
                value={label}
                onChange={(e) => setLabel(e.target.value)}
                placeholder="Person or device"
              />
            </label>
            <div className="share-secret">
              <label htmlFor="share-secret">Guest API key</label>
              <div className="actions">
                <input
                  id="share-secret"
                  type={reveal ? 'text' : 'password'}
                  autoComplete="off"
                  required
                  maxLength={512}
                  value={secret}
                  onChange={(e) => setSecret(e.target.value)}
                  placeholder="Paste or generate a key"
                />
                <button
                  type="button"
                  aria-label={reveal ? 'Hide key' : 'Show key'}
                  onClick={() => setReveal(!reveal)}
                >
                  {reveal ? <EyeOff /> : <Eye />}
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => setSecret('rlm-' + crypto.randomUUID().replaceAll('-', ''))}
                >
                  Generate
                </button>
                <CopyValue name="guest key" value={secret} />
              </div>
            </div>
            <small>
              Copy this key before saving. You won’t be able to view it again. You can add a separate key for
              each guest.
            </small>
          </>
        )}
        {error && <p role="alert">{error}</p>}
        <button className="primary" disabled={busy}>
          {info.running ? (
            <>
              <Plus />
              Add guest key
            </>
          ) : open ? (
            'Start sharing without a key'
          ) : (
            'Start sharing'
          )}
        </button>
      </form>
    </section>
  )
}
