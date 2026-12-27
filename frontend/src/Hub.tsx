import { useEffect, useRef, useState } from 'react'
import {
  ArrowDownToLine,
  ArrowUpRight,
  Bookmark,
  Bot,
  Brain,
  Check,
  ChevronDown,
  Code2,
  Download,
  Eye,
  HardDrive,
  LayoutGrid,
  List,
  Search,
  X,
} from 'lucide-react'
import meta from '@lobehub/icons-static-svg/icons/meta-color.svg'
import nvidia from '@lobehub/icons-static-svg/icons/nvidia-color.svg'
import huggingface from '@lobehub/icons-static-svg/icons/huggingface-color.svg'
import liquid from '@lobehub/icons-static-svg/icons/liquid.svg'
import zai from '@lobehub/icons-static-svg/icons/zai.svg'
import { parseSource, orders, chooseFile, type Source, type Repo } from './huggingface'
import qwen from '@lobehub/icons-static-svg/icons/qwen-color.svg'
import gemma from '@lobehub/icons-static-svg/icons/gemma-color.svg'
import mistral from '@lobehub/icons-static-svg/icons/mistral-color.svg'
import { Terrain } from './Terrain'
import { Folder } from './Folder'
import { catalog, categories, snapshot, filterModels, type Model, type Category } from './catalog'
import { api, busy, bytes, offline, type Job, type Queue, type FileOption } from './api'

const icons: Record<string, string> = { meta, nvidia, qwen, gemma, mistral, liquid, zai }
const tags = { General: Bot, Coding: Code2, Reasoning: Brain, Vision: Eye, 'Top 10': LayoutGrid }

function ModelIcon({ model }: { model: Model }) {
  return (
    <span className={'logo ' + model.icon}>
      {model.icon === 'cpm' ? <b>CPM</b> : <img alt="" src={icons[model.icon]} width="32" height="32" />}
    </span>
  )
}

type Props = {
  refresh: () => void
  queue: Queue
  onlySaved: boolean
  saved: string[]
  toggle: (id: string) => void
  online: boolean
  queued: (job: Job) => void
  settings: () => void
}

export function Hub({ queue, refresh, onlySaved, saved, toggle, online, queued, settings }: Props) {
  const [task, setTask] = useState<Category>('Top 10')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('Featured')
  const [list, setList] = useState(localStorage.getItem('layout') === 'list')
  const [source, setSource] = useState<Source>()
  const [order, setOrder] = useState<keyof typeof orders>('Trending')
  const [browsing, setBrowsing] = useState(false)
  const repo = source?.repo
  const [remote, setRemote] = useState<Repo[]>()
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const search = useRef<HTMLInputElement>(null)
  const lookup = useRef<AbortController | null>(null)
  const extraSaved =
    onlySaved && task === 'Top 10'
      ? saved.filter(
          (id) =>
            !catalog.some((m) => m.repo === id) && id.toLowerCase().includes(query.trim().toLowerCase()),
        )
      : []
  const models = filterModels(
    catalog.filter((m) => !onlySaved || saved.includes(m.repo)),
    query,
    task,
    sort,
    onlySaved,
  )
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.key === '/' &&
        !repo &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !(e.target instanceof HTMLElement && e.target.closest('input,textarea,select,[contenteditable]'))
      ) {
        e.preventDefault()
        search.current?.focus()
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [repo])
  useEffect(() => () => lookup.current?.abort(), [])
  function reset(value: string) {
    lookup.current?.abort()
    setLoading(false)
    setError('')
    setQuery(value)
    setRemote(undefined)
  }
  async function searchHF(nextOrder = order) {
    if (onlySaved) return
    lookup.current?.abort()
    setLoading(false)
    setError('')
    try {
      const direct = parseSource(query)
      if (direct) {
        setSource(direct)
        return
      }
    } catch (e) {
      setError((e as Error).message)
      return
    }
    if (query.trim().length > 200) {
      setError('Search terms can be up to 200 characters.')
      return
    }
    setBrowsing(true)
    setRemote(undefined)
    if (!online) {
      setError(offline)
      return
    }
    const ctrl = new AbortController()
    lookup.current = ctrl
    setError('')
    setLoading(true)
    try {
      const result = await api<{ models: Repo[] }>(
        'hf/search?sort=' + orders[nextOrder] + '&q=' + encodeURIComponent(query.trim()),
        ctrl.signal,
      )
      setRemote(result.models)
    } catch (e) {
      if (!ctrl.signal.aborted) setError((e as Error).message)
    } finally {
      if (!ctrl.signal.aborted) setLoading(false)
    }
  }
  function layout(value: boolean) {
    localStorage.setItem('layout', value ? 'list' : 'grid')
    setList(value)
  }
  return (
    <>
      <div className="hero">
        <div className="art">
          <Terrain />
        </div>
        <h1>{onlySaved ? 'Saved models' : 'Model Hub'}</h1>
        <p>
          {onlySaved ? 'Your bookmarked models on this device.' : 'Explore our top 10 models for each task.'}
        </p>
        <form
          className="search"
          onSubmit={(e) => {
            e.preventDefault()
            void searchHF()
          }}
        >
          <Search size={20} />
          <input
            aria-label="Search models"
            autoComplete="off"
            spellCheck={false}
            ref={search}
            maxLength={1024}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                e.preventDefault()
                void searchHF()
              }
            }}
            value={query}
            onChange={(e) => reset(e.target.value)}
            placeholder={onlySaved ? 'Search saved models…' : 'Search models or paste a URL…'}
          />
          {query ? (
            <button
              type="button"
              aria-label="Clear search"
              onClick={() => {
                reset('')
                setBrowsing(false)
                search.current?.focus()
              }}
            >
              <X />
            </button>
          ) : (
            <kbd>/</kbd>
          )}
        </form>
      </div>
      <div className="toolbar">
        <div className="tabs">
          {categories.map((c) => (
            <button
              key={c}
              aria-pressed={task === c && !browsing}
              onClick={() => {
                setTask(c)
                if (browsing || query.includes('/')) reset('')
                setBrowsing(false)
              }}
            >
              {onlySaved && c === 'Top 10' ? 'All saved' : c}
            </button>
          ))}
          {!onlySaved && (
            <button aria-pressed={browsing} onClick={() => void searchHF()}>
              <img className="hf-icon" src={huggingface} alt="" width="20" height="20" />
              Hugging Face
            </button>
          )}
        </div>
        {browsing ? (
          <label className="sort">
            {order}
            <ChevronDown />
            <select
              aria-label="Sort Hugging Face"
              value={order}
              onChange={(e) => {
                const next = e.target.value as keyof typeof orders
                setOrder(next)
                void searchHF(next)
              }}
            >
              {Object.keys(orders).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        ) : (
          <div className="tools">
            <label className="sort">
              {sort}
              <ChevronDown size={15} />
              <select aria-label="Sort models" value={sort} onChange={(e) => setSort(e.target.value)}>
                {['Featured', 'Newest', 'Most downloaded', 'Smallest first', 'Largest first', 'Name'].map(
                  (s) => (
                    <option key={s}>{s}</option>
                  ),
                )}
              </select>
            </label>
            <div className="switch">
              <button aria-label="Grid view" aria-pressed={!list} onClick={() => layout(false)}>
                <LayoutGrid />
              </button>
              <button aria-label="List view" aria-pressed={list} onClick={() => layout(true)}>
                <List />
              </button>
            </div>
          </div>
        )}
      </div>
      {!onlySaved && (query.trim() || browsing) && (
        <div className="row lookup">
          <button className="link" disabled={loading} onClick={() => void searchHF()}>
            {loading
              ? 'Searching…'
              : query.includes('/')
                ? 'Open Hugging Face repository'
                : remote
                  ? 'Refresh Hugging Face results'
                  : 'Search Hugging Face'}
            <ArrowUpRight />
          </button>
          {browsing && (
            <small>
              {queue.token ? 'HF token configured' : 'Public GGUF repositories'} · Check model compatibility
              before downloading.
            </small>
          )}
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {browsing ? (
        <section className="results">
          {remote?.map((r) => (
            <div key={r.id} className="row panel">
              <strong>
                <button onClick={() => setSource({ repo: r.id })}>{r.id}</button>
              </strong>
              <div className="actions">
                <span>
                  {r.gated && 'Gated · '}
                  {r.created?.slice(0, 10)} · {(r.downloads ?? 0).toLocaleString()} downloads
                </span>
                <button
                  className="save"
                  aria-pressed={saved.includes(r.id)}
                  aria-label={'Bookmark ' + r.id}
                  onClick={() => toggle(r.id)}
                >
                  <Bookmark fill={saved.includes(r.id) ? 'currentColor' : 'none'} />
                </button>
                <button className="download" onClick={() => setSource({ repo: r.id })}>
                  Files
                  <ArrowUpRight />
                </button>
              </div>
            </div>
          ))}
          {remote && !remote.length && <p>No GGUF repositories found.</p>}
          {!remote && !loading && !error && (
            <p>Press Enter to search for GGUFs or open an owner/repository link.</p>
          )}
          {!online && (
            <a className="link" href="#settings">
              Connection settings
            </a>
          )}
        </section>
      ) : (
        <div className={list ? 'cards list' : 'cards'}>
          {models.map((m) => {
            const bookmarked = saved.includes(m.repo)
            const tag = task === 'Top 10' ? m.tasks[0] : task
            const TaskIcon = tags[tag]
            return (
              <article className="card" key={m.repo}>
                <div className="card-title">
                  <ModelIcon model={m} />
                  <div>
                    <h2>
                      <button onClick={() => setSource({ repo: m.repo })}>{m.name}</button>
                    </h2>
                    <span>{m.author}</span>
                  </div>
                  <button
                    className="save"
                    aria-label={(bookmarked ? 'Unsave ' : 'Save ') + m.name + ' ' + m.params + 'B'}
                    aria-pressed={bookmarked}
                    onClick={() => toggle(m.repo)}
                  >
                    <Bookmark fill={bookmarked ? 'currentColor' : 'none'} />
                  </button>
                </div>
                <p>{m.description}</p>
                <div className="tags">
                  <span>{m.params}B</span>
                  <span>{m.quant}</span>
                  <span className={tag}>
                    <TaskIcon size={14} />
                    {tag}
                  </span>
                </div>
                <div className="card-foot">
                  <span title={m.quant + ' weights'}>
                    <HardDrive size={16} />
                    {bytes(m.size)}
                  </span>
                  <button className="download" onClick={() => setSource({ repo: m.repo })}>
                    <Download size={16} />
                    Download
                  </button>
                </div>
              </article>
            )
          })}
          {extraSaved.map((id) => (
            <article key={id} className="card saved-repo">
              <h2>{id}</h2>
              <p>Hugging Face repository</p>
              <div className="actions">
                <button className="download" onClick={() => setSource({ repo: id })}>
                  Choose files
                </button>
                <button onClick={() => toggle(id)}>Unsave</button>
              </div>
            </article>
          ))}
          {!models.length && !extraSaved.length && (
            <div className="empty">
              {onlySaved && !saved.length ? (
                <>
                  <Bookmark />
                  <h2>No saved models</h2>
                  <p>Use the bookmark on a model in the hub to save it here.</p>
                  <a href="#hub">Explore models</a>
                </>
              ) : (
                <>
                  <Search />
                  <h2>No matching models</h2>
                  <button
                    className="secondary"
                    onClick={() => {
                      reset('')
                      setTask('Top 10')
                    }}
                  >
                    Reset filters
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      )}
      {!onlySaved && !browsing && (
        <p className="source-note">
          RaptorLLM picks · {snapshot} · Selected for task fit, release date, and hardware range. Sizes
          exclude optional projectors.
        </p>
      )}
      {source && (
        <Details
          key={source.repo}
          source={source}
          refresh={refresh}
          queue={queue}
          online={online}
          close={() => setSource(undefined)}
          queued={queued}
          settings={settings}
        />
      )}
    </>
  )
}

function Details({
  source,
  refresh,
  queue,
  online,
  close,
  queued,
  settings,
}: Pick<Props, 'online' | 'queued' | 'settings' | 'queue' | 'refresh'> & {
  source: Source
  close: () => void
}) {
  const { repo, file } = source
  const model = catalog.find((m) => m.repo === repo)
  const dialog = useRef<HTMLDialogElement>(null)
  const [files, setFiles] = useState<FileOption[]>()
  const [selected, setSelected] = useState<string[]>([])
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const [editingFolder, setEditingFolder] = useState(false)
  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal()
    setError('')
    setSelected([])
    setFiles(undefined)
    if (!online) return
    const ctrl = new AbortController()
    api<{ files: FileOption[] }>('hf/files?repo=' + encodeURIComponent(repo), ctrl.signal)
      .then((r) => {
        if (ctrl.signal.aborted) return
        setFiles(r.files)
        setSelected(chooseFile(r.files, file ?? model?.file))
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message)
      })
    return () => ctrl.abort()
  }, [repo, online, file, model, queue.models_dir])
  async function download() {
    setSending(true)
    setError('')
    try {
      const job = await api<Job>('hf/download', undefined, {
        repo,
        files: chosen.map((f) => f.path),
        expected_dir: queue.models_dir,
      })
      queued(job)
      close()
    } catch (e) {
      setSending(false)
      setError((e as Error).message)
    }
  }
  const active = new Set(
    queue.downloads
      .filter((j) => busy(j) && j.repo === repo && j.models_dir === queue.models_dir)
      .flatMap((j) => j.files.map((f) => f.path ?? f.name)),
  )
  const chosen = files?.filter((f) => f.path && selected.includes(f.path) && !active.has(f.path)) ?? []
  const total = chosen.reduce((n, f) => n + f.size, 0)
  return (
    <dialog
      aria-label="Model details"
      ref={dialog}
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close()
      }}
    >
      <div className="modal">
        <div className="row">
          <h2>Download model</h2>
          <button aria-label="Close" onClick={close}>
            <X />
          </button>
        </div>
        {model && (
          <>
            <div className="card-title">
              <ModelIcon model={model} />
              <div>
                <h2>
                  {model.name} · {model.params}B
                </h2>
                {model.author}
              </div>
            </div>
            <p>
              {model.description}{' '}
              {model.tasks.includes('Vision') &&
                'Include a matching mmproj file for image input in RaptorLLM Studio.'}
            </p>
          </>
        )}
        <a className="link" href={'https://huggingface.co/' + repo} target="_blank" rel="noreferrer">
          {repo}
          <ArrowUpRight />
        </a>
        {online ? (
          <>
            <Folder queue={queue} refresh={refresh} onEdit={setEditingFolder} />
            {files ? (
              <div className="files">
                {files.map((f) => (
                  <label key={f.name}>
                    <input
                      type="checkbox"
                      disabled={!f.path || f.downloaded || active.has(f.path) || sending}
                      checked={chosen.includes(f)}
                      onChange={() =>
                        setSelected((ids) =>
                          ids.includes(f.path!) ? ids.filter((id) => id !== f.path) : [...ids, f.path!],
                        )
                      }
                    />
                    <span>{f.name}</span>
                    {f.downloaded ? (
                      <Check aria-label="On disk" />
                    ) : f.path && active.has(f.path) ? (
                      'In queue'
                    ) : (
                      bytes(f.size)
                    )}
                  </label>
                ))}
                {!files.length && <p>No GGUF files found.</p>}
              </div>
            ) : (
              !error && <p>Loading available files…</p>
            )}
            {chosen.length > 8 && <p role="alert">Choose up to eight files at once.</p>}
            <p>Downloads continue in the background while the local server is running.</p>
            <button
              className="primary"
              disabled={!chosen.length || chosen.length > 8 || sending || editingFolder || !queue.models_dir}
              onClick={download}
            >
              <ArrowDownToLine />
              {sending ? 'Queuing…' : 'Download'} {total ? bytes(total) : ''}
            </button>
          </>
        ) : (
          <>
            <p>{offline} You can still browse the catalog and save models.</p>
            <button className="primary" onClick={settings}>
              Connection settings
            </button>
          </>
        )}
        {error && <p role="alert">{error}</p>}
      </div>
    </dialog>
  )
}
