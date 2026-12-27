import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowUpRight,
  Bookmark,
  ChartLine,
  RefreshCw,
  Boxes,
  Compass,
  Cpu,
  HardDrive,
  Download,
  MessageSquare,
  ScanLine,
  Server,
  Settings2,
  Workflow,
} from 'lucide-react'
import { api, busy, offline, type Status, type Queue, type ModelProgress } from './api'
import { Activity } from './Activity'
import { Hub } from './Hub'
import { Chat, Downloads, Library, Monitor, Settings } from './Engine'
import { Guest } from './Guest'
import { Drive } from './Drive'
import './sharing.css'
import logo from './raptor.svg?inline'
import './style.css'
import { Metrics, StatusBar } from './Metrics'

const pages = {
  hub: ['Model Hub', Compass],
  models: ['My models', Boxes],
  saved: ['Saved', Bookmark],
  downloads: ['Downloads', Download],
  chat: ['Chat', MessageSquare],
  metrics: ['Metrics & Observability', ChartLine],
  'deep-dive': ['Deep Dive', ScanLine],
  architectures: ['Compare architectures', Workflow],
  server: ['API server', Server],
  settings: ['Settings', Settings2],
  drive: ['Raptor Drive', HardDrive],
} as const
type Page = keyof typeof pages
function getPage() {
  const hash = location.hash.slice(1)
  return Object.hasOwn(pages, hash) ? (hash as Page) : 'hub'
}

function App() {
  const [page, setPage] = useState(getPage)
  const [saved, setSaved] = useState<string[]>(() => JSON.parse(localStorage.getItem('raptor-saved') || '[]'))
  const [status, setStatus] = useState<Status>()
  const [queue, setQueue] = useState<Queue>({ downloads: [] })
  const [reason, setReason] = useState(offline)
  const [interrupted, setInterrupted] = useState(false)
  const [queueError, setQueueError] = useState('')
  const [revision, setRevision] = useState(0)
  const [selected, select] = useState('')
  const [driveModel, setDriveModel] = useState('')
  const [pending, setPending] = useState<ModelProgress>()
  const [modelError, setModelError] = useState('')
  const [chatLoad, setChatLoad] = useState('')
  const refresh = () => setRevision((n) => n + 1)
  const models = status?.models.filter((m) => !m.is_mmproj) || []
  const running = queue.downloads.filter(busy).length
  const cold = models.find((m) => m.id === chatLoad && m.residency !== 'active_gpu')
  const activity =
    status?.model_progress ?? pending ?? (cold && { id: cold.id, operation: 'loading' as const })
  const waiting = !!pending || !!cold

  async function changeModel(id: string, loaded: boolean) {
    setPending({ id, operation: loaded ? 'unloading' : 'loading' })
    setModelError('')
    try {
      await api('models/' + encodeURIComponent(id) + (loaded ? '/sleep' : '/load'), undefined, {})
    } catch (e) {
      setModelError((e as Error).message)
    } finally {
      setPending(undefined)
      refresh()
    }
  }

  useEffect(() => {
    const change = () => {
      setPage(getPage())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    document.title = pages[page][0] + ' · RaptorLLM'
  }, [page])
  useEffect(() => {
    if (location.protocol === 'file:' || import.meta.env.DEV) return
    const ctrl = new AbortController()
    let timer: number
    async function poll() {
      let delay = 10000
      const signal = AbortSignal.any([ctrl.signal, AbortSignal.timeout(8000)])
      try {
        const state = await api<Status>('status', signal)
        if (ctrl.signal.aborted) return
        setStatus(state)
        setInterrupted(false)
        delay = waiting || state.model_progress ? 500 : 3000
        try {
          const jobs = await api<Queue>('hf/downloads', signal)
          if (ctrl.signal.aborted) return
          setQueue(jobs)
          setQueueError('')
          if (jobs.downloads.some(busy)) delay = Math.min(delay, 1000)
        } catch (e) {
          if (!ctrl.signal.aborted) setQueueError((e as Error).message)
        }
      } catch (e) {
        if (!ctrl.signal.aborted) {
          setStatus(undefined)
          setInterrupted(e instanceof TypeError || (e instanceof DOMException && e.name === 'TimeoutError'))
          setQueue({ downloads: [] })
          setReason((e as Error).message)
        }
      }
      if (!ctrl.signal.aborted) timer = window.setTimeout(poll, delay)
    }
    void poll()
    return () => {
      ctrl.abort()
      clearTimeout(timer)
    }
  }, [revision, waiting])
  function toggle(id: string) {
    const next = saved.includes(id) ? saved.filter((x) => x !== id) : [...saved, id]
    localStorage.setItem('raptor-saved', JSON.stringify(next))
    setSaved(next)
  }
  const hub = page === 'hub' || page === 'saved'
  const inModels = hub || page === 'models' || page === 'downloads'
  const inSettings = page === 'settings' || page === 'server' || page === 'drive'
  const inMetrics = page === 'metrics' || page === 'deep-dive' || page === 'architectures'
  function item(id: Page, count?: number, title?: string, active = id === page) {
    const [name, Icon] = pages[id]
    return (
      <a href={'#' + id} aria-current={active ? 'page' : undefined}>
        <Icon aria-hidden="true" />
        <span>{title || name}</span>
        {!!count && <small>{count}</small>}
      </a>
    )
  }
  return (
    <div className="shell">
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main')?.focus()
        }}
      >
        Skip to content
      </a>
      <header className="appbar">
        <a className="wordmark" href="#hub">
          <img src={logo} alt="" width="31" height="31" />
          <span>
            Raptor<b>LLM</b>
          </span>
        </a>
        <nav aria-label="Workspace">
          {item('chat')}
          {item('hub', undefined, 'Models', inModels)}
          <a href="#metrics" aria-current={inMetrics ? 'page' : undefined}>
            <ChartLine aria-hidden="true" />
            <span>
              Metrics<span className="nav-detail"> &amp; Observability</span>
            </span>
          </a>
          {item('settings', undefined, undefined, inSettings)}
        </nav>
        <a className="device" href="#settings">
          <Cpu />
          <span>
            {status?.gpu_devices.find((g) => g.selected)?.name || (status ? 'Local engine' : 'Offline')}
          </span>
        </a>
        <button aria-label="Refresh engine status" title="Refresh engine status" onClick={refresh}>
          <RefreshCw />
        </button>
      </header>
      {inModels && (
        <nav className="subnav" aria-label="Models">
          {item('hub')}
          {item('models', models.length)}
          {item('saved', saved.length)}
          {item('downloads', running)}
        </nav>
      )}
      {inSettings && (
        <nav className="subnav" aria-label="Settings">
          {item('settings')}
          {status?.drive_available && item('drive')}
          {item('server')}
          {status && (
            <a href="/ui">
              <ArrowUpRight />
              RaptorLLM Studio
            </a>
          )}
        </nav>
      )}
      {inMetrics && (
        <nav className="subnav metrics-nav" aria-label="Metrics">
          {item('metrics', undefined, 'Overview')}
          {item('deep-dive')}
          {item('architectures', undefined, 'Architectures')}
        </nav>
      )}
      <main id="main" tabIndex={-1}>
        <div className={'content' + (hub ? '' : inMetrics ? ' metrics-page' : ' inner')}>
          {inMetrics && (
            <Metrics
              page={page}
              status={status}
              reason={reason}
              interrupted={interrupted}
              refreshKey={revision}
            />
          )}
          {location.protocol === 'file:' && !inMetrics && (
            <div className="preview">
              Offline catalog preview · Start RaptorLLM.exe to browse local folders and download models.{' '}
              <a href="http://127.0.0.1:8090/">Open local app</a>
            </div>
          )}
          {hub && (
            <Hub
              key={page}
              onlySaved={page === 'saved'}
              saved={saved}
              queue={queue}
              refresh={refresh}
              toggle={toggle}
              online={!!status}
              queued={(job) => {
                setQueue((q) => ({ ...q, downloads: [job, ...q.downloads.filter((j) => j.id !== job.id)] }))
                refresh()
              }}
              settings={() => (location.hash = 'settings')}
            />
          )}
          {page === 'settings' && (
            <Settings queue={queue} status={status} refresh={refresh} reason={reason} />
          )}
          {!status && !hub && page !== 'settings' && !inMetrics && (
            <>
              <h1>{pages[page][0]}</h1>
              <div className="empty">
                <Cpu />
                <h2>Engine offline</h2>
                <p>{reason}</p>
                <a href="#settings" className="secondary">
                  Connection settings
                </a>
              </div>
            </>
          )}
          {status && page === 'server' && <Monitor status={status} />}
          {status && page === 'drive' && (
            <Drive status={status} selected={driveModel} select={setDriveModel} refresh={refresh} />
          )}
          {status &&
            page === 'downloads' &&
            (queueError ? <p role="alert">{queueError}</p> : <Downloads queue={queue} refresh={refresh} />)}
          {status && page === 'models' && (
            <Library
              drive={
                status.drive_available
                  ? (id) => {
                      setDriveModel(id)
                      location.hash = 'drive'
                    }
                  : undefined
              }
              models={models}
              pending={activity}
              action={changeModel}
              error={modelError}
              queue={queue}
              active={status.active}
              companions={status.models.filter((m) => m.is_mmproj)}
              refresh={refresh}
              chat={(id) => {
                select(id)
                location.hash = 'chat'
              }}
            />
          )}
          <div hidden={!status || page !== 'chat'}>
            <Chat
              models={models.filter(
                (m, i) =>
                  m.modalities.includes('text') &&
                  models.findIndex((o) => o.id.toLowerCase() === m.id.toLowerCase()) === i,
              )}
              refresh={refresh}
              active={status?.active}
              selected={selected}
              onColdStart={setChatLoad}
              select={select}
              visible={page === 'chat'}
            />
          </div>
        </div>
      </main>
      <Activity model={activity} jobs={queue.downloads} />
      <StatusBar status={status} />
    </div>
  )
}
const favicon = document.createElement('link')
favicon.rel = 'icon'
favicon.href = logo
document.head.append(favicon)
createRoot(document.getElementById('root')!).render(
  document.documentElement.hasAttribute('data-guest') ? <Guest /> : <App />,
)
