import { useState } from 'react'
import { Picker } from './Picker'
import { FolderOpen, RotateCcw } from 'lucide-react'
import { api, type Queue } from './api'

export function Folder({
  queue,
  refresh,
  onEdit,
}: {
  queue: Queue
  refresh: () => void
  onEdit?: (value: boolean) => void
}) {
  const [editing, setEditing] = useState(false)
  const [path, setPath] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [browsing, setBrowsing] = useState(false)
  async function save(value: string) {
    setPending(true)
    setError('')
    try {
      const updated = await api<{ models_dir: string; count: number }>('folders', undefined, { path: value })
      setEditing(false)
      onEdit?.(false)
      setMessage(
        'New downloads will go to ' + updated.models_dir + '. Library models found · ' + updated.count,
      )
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  if (!queue.models_dir) return null
  return (
    <section className="panel folder">
      <div className="row">
        <h2>
          <FolderOpen /> Model folder
        </h2>
        {!editing && queue.can_change_folder && (
          <button
            className="secondary"
            onClick={() => {
              setPath(queue.models_dir!)
              setMessage('')
              setEditing(true)
              onEdit?.(true)
            }}
          >
            Change folder
          </button>
        )}
      </div>
      {editing ? (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (path.trim()) void save(path.trim())
          }}
        >
          <div className="path">
            <input
              aria-label="Download folder path"
              required
              value={path}
              onChange={(e) => setPath(e.target.value)}
              list="known-folders"
              placeholder="Enter a full folder path"
            />
            <datalist id="known-folders">
              {queue.folders?.map((d) => (
                <option value={d} key={d} />
              ))}
            </datalist>
            {queue.can_browse && (
              <button
                className="secondary"
                type="button"
                disabled={pending}
                onClick={() => setBrowsing(true)}
              >
                Browse…
              </button>
            )}
          </div>
          <p>
            New downloads use this folder. Existing files stay in place and remain in My models. Missing
            folders are created when you save.
          </p>
          <p>Default · {queue.default_dir}</p>
          <div className="actions">
            <button className="primary" disabled={pending || !path.trim()}>
              {pending ? 'Scanning…' : 'Save folder'}
            </button>
            <button type="button" className="secondary" disabled={pending} onClick={() => save('')}>
              <RotateCcw />
              Use default
            </button>
            <button
              type="button"
              disabled={pending}
              onClick={() => {
                setEditing(false)
                onEdit?.(false)
                setError('')
              }}
            >
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <>
          <p>
            {queue.models_dir}
            {queue.default_dir === queue.models_dir ? ' · Default' : ''}
          </p>
          {!queue.can_change_folder && <p>Change the model folder from a local-only server.</p>}
        </>
      )}
      {error && <p role="alert">{error}</p>}
      {browsing && (
        <Picker
          queue={queue}
          close={() => setBrowsing(false)}
          choose={(value) => {
            setPath(value)
            setError('')
            setBrowsing(false)
          }}
        />
      )}
      {message && (
        <p role="status">
          {message} ·{' '}
          <a className="link" href="#models">
            View My models
          </a>
        </p>
      )}
    </section>
  )
}
