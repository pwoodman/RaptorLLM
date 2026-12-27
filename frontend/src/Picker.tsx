import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ArrowUp, FileBox, FolderOpen, X } from 'lucide-react'
import { api, type Queue } from './api'

type Listing = { path: string; parent: string | null; dirs: string[]; files: string[]; roots: string[] }

export function Picker({
  queue,
  close,
  choose,
  library = false,
}: {
  queue: Queue
  close: () => void
  choose: (path: string) => void
  library?: boolean
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [folder, setFolder] = useState<Listing>()
  const [input, setInput] = useState('')
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const request = useRef<AbortController | null>(null)
  async function open(path?: string) {
    request.current?.abort()
    const ctrl = new AbortController()
    request.current = ctrl
    setError('')
    setPending(true)
    try {
      const next = await api<Listing>(
        'folders/browse',
        AbortSignal.any([ctrl.signal, AbortSignal.timeout(15000)]),
        { path },
      )
      if (ctrl.signal.aborted) return
      setFolder(next)
      setInput(next.path)
    } catch (e) {
      if (!ctrl.signal.aborted) setError((e as Error).message)
    } finally {
      if (!ctrl.signal.aborted) setPending(false)
    }
  }
  useEffect(() => {
    dialog.current?.showModal()
    void open()
    return () => request.current?.abort()
  }, [])
  const shortcuts = Array.from(new Set([...(folder?.roots || []), ...(queue.folders || [])]))
  return createPortal(
    <dialog
      className="picker"
      aria-label="Browse folders"
      ref={dialog}
      onCancel={close}
      onClick={(e) => {
        e.stopPropagation()
        if (e.target === dialog.current) close()
      }}
    >
      <div className="modal">
        <div className="row">
          <h2>{library ? 'Browse for local models' : 'Choose download folder'}</h2>
          <button aria-label="Close folder browser" type="button" onClick={close}>
            <X />
          </button>
        </div>
        <select aria-label="Drives and saved folders" value="" onChange={(e) => void open(e.target.value)}>
          <option value="" disabled>
            Drives and saved folders
          </option>
          {shortcuts.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
        <form
          className="path"
          onSubmit={(e) => {
            e.stopPropagation()
            e.preventDefault()
            if (input.trim()) void open(input.trim())
          }}
        >
          <button
            className="secondary"
            type="button"
            disabled={!folder?.parent || pending}
            onClick={() => void open(folder!.parent!)}
            aria-label="Parent folder"
          >
            <ArrowUp />
          </button>
          <input
            aria-label="Folder location"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Full folder path"
          />
          <button className="secondary" disabled={!input.trim() || pending}>
            Go
          </button>
        </form>
        {error && <p role="alert">{error}</p>}
        {pending ? (
          <p role="status">Reading folder…</p>
        ) : (
          folder && (
            <>
              <div className="entries" key={folder.path}>
                {folder.dirs.map((name) => (
                  <button
                    type="button"
                    key={name}
                    onClick={() =>
                      void open(
                        folder.path.replace(/[\\/]+$/, '') + (folder.path.includes('\\') ? '\\' : '/') + name,
                      )
                    }
                  >
                    <FolderOpen />
                    {name}
                  </button>
                ))}
                {folder.files.map((name) => (
                  <div key={name}>
                    <FileBox />
                    {name}
                  </div>
                ))}
                {!folder.files.length && !folder.dirs.length && <p>No subfolders or GGUF files here.</p>}
              </div>
              <small>{folder.files.length} GGUF files here. Scans include nested folders.</small>
              {!folder.parent && <small>Select a folder below the drive root.</small>}
            </>
          )
        )}
        <div className="actions">
          <button
            type="button"
            className="primary"
            disabled={!folder?.parent || pending || input !== folder.path || !!error}
            onClick={() => choose(folder!.path)}
          >
            {library ? 'Add to library' : 'Select folder'}
          </button>
          <button type="button" className="secondary" onClick={close}>
            Cancel
          </button>
        </div>
      </div>
    </dialog>,
    document.body,
  )
}
