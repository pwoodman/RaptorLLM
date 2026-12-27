import { useState, useEffect } from 'react'
import { FolderPlus, RefreshCw } from 'lucide-react'
import { api, type LocalModel, type Queue } from './api'
import { Picker } from './Picker'

type Issue = { path: string; reason: string }

export function LibraryFolders({
  queue,
  companions,
  count,
  refresh,
}: {
  queue: Queue
  companions: LocalModel[]
  count: number
  refresh: () => void
}) {
  const [show, setShow] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [issues, setIssues] = useState<Issue[]>([])
  const [updated, setUpdated] = useState(0)
  const folders = queue.folders?.join('\n')
  useEffect(() => {
    if (!queue.can_browse) return
    const ctrl = new AbortController()
    api<{ issues: Issue[] }>('folders/library', ctrl.signal)
      .then((data) => {
        if (!ctrl.signal.aborted) setIssues(data.issues)
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message)
      })
    return () => ctrl.abort()
  }, [queue.can_browse, folders, count, updated])
  async function scan(path?: string, remove = false) {
    setShow(false)
    setPending(true)
    setError('')
    setNotice('')
    try {
      const result = await api<{ count: number }>('folders/library', undefined, { path, remove })
      setNotice(
        (remove ? 'Folder unlinked. Files left on disk. ' : 'Scan complete. ') +
          result.count +
          ' models in the library.',
      )
      setUpdated((v) => v + 1)
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  return (
    <section className="panel library">
      <div className="row">
        <h2>Local folders</h2>
        {queue.can_browse && (
          <div className="actions">
            <button className="secondary" disabled={pending} onClick={() => setShow(true)}>
              <FolderPlus />
              Add folder
            </button>
            <button className="secondary" disabled={pending} onClick={() => void scan()}>
              <RefreshCw />
              {pending ? 'Scanning…' : 'Rescan'}
            </button>
          </div>
        )}
      </div>
      <p>Scans include all nested folders. Adding a folder leaves your download location unchanged.</p>
      {queue.folders?.map((dir) => (
        <div key={dir} className="row location">
          <small>{dir}</small>
          {dir === queue.models_dir ? (
            <a className="link" href="#downloads">
              Download folder
            </a>
          ) : (
            queue.can_browse &&
            queue.library?.includes(dir) && (
              <button
                className="link"
                title="Stop scanning this folder and leave files on disk"
                disabled={pending}
                onClick={() => void scan(dir, true)}
              >
                Unlink
              </button>
            )
          )}
        </div>
      ))}
      {show && (
        <Picker library queue={queue} close={() => setShow(false)} choose={(path) => void scan(path)} />
      )}
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {!!issues.length && (
        <details className="scan-details">
          <summary>Skipped files or folders ({issues.length})</summary>
          {issues.map((issue, i) => (
            <p key={i}>
              {issue.path}
              <br />
              {issue.reason}
            </p>
          ))}
        </details>
      )}
      {!!companions.length && (
        <details className="scan-details">
          <summary>Companion GGUF files ({companions.length})</summary>
          {companions.map((m) => (
            <p key={m.path || m.id}>{m.path || m.id}</p>
          ))}
        </details>
      )}
    </section>
  )
}
