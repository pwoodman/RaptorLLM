import { useEffect, useRef, useState } from 'react'
import { ArrowUpRight, Boxes, Download } from 'lucide-react'
import { busy, bytes, foregroundDownload, percent, type Job, type ModelProgress } from './api'

export function modelLabel(model: ModelProgress) {
  return model.operation === 'loading' ? 'Loading' : 'Unloading'
}

function ModelActivity({ model }: { model: ModelProgress }) {
  const { layers_done: done = 0, layers_total: total = 0, stage } = model
  const label = modelLabel(model) + ' ' + model.id
  const layers = total > 0 && done < total
  const detail = layers
    ? `${done}/${total} layers`
    : total > 0
      ? 'Finalizing'
      : stage === 'clearing_cache'
        ? 'Clearing cache'
        : stage === 'releasing_memory'
          ? 'Releasing memory'
          : ''
  return (
    <a href="#models" title={label}>
      <Boxes />
      <strong role="status">{label}</strong>
      {detail && <span>{detail}</span>}
      <progress aria-label={label} value={layers ? done : undefined} max={layers ? total : undefined} />
      <ArrowUpRight />
    </a>
  )
}

export function DownloadProgress({ job }: { job: Job }) {
  const known = job.total > 0
  return (
    <progress
      aria-label={'Download ' + job.repo}
      max={known ? job.total : undefined}
      value={known ? job.done : undefined}
    />
  )
}

export function Activity({ model, jobs }: { model?: ModelProgress; jobs: Job[] }) {
  const job = foregroundDownload(jobs)
  const previous = useRef(new Set<number>())
  const [notice, setNotice] = useState<Job>()
  useEffect(() => {
    const finished = jobs.find((j) => ['done', 'failed'].includes(j.state) && previous.current.has(j.id))
    if (finished || job) setNotice(finished)
    previous.current = new Set(jobs.filter(busy).map((j) => j.id))
  }, [jobs, job])
  useEffect(() => {
    if (!notice) return
    const timer = setTimeout(() => setNotice(undefined), 6000)
    return () => clearTimeout(timer)
  }, [notice])

  const queued = jobs.filter((j) => busy(j) && j !== job).length
  const name = job && (job.current || job.files[0]?.name || job.repo)
  const action = job?.state === 'verifying' ? 'Verifying' : job?.state === 'queued' ? 'Queued' : 'Downloading'
  return (
    <aside className="activity" aria-label="Model activity">
      {model && <ModelActivity model={model} />}
      {job && (
        <a href="#downloads" title={job.repo + ' · ' + name}>
          <Download />
          <strong>
            {action} {name}
          </strong>
          {!!queued && <span>+{queued} queued</span>}
          <span className="transfer-size">
            {bytes(job.done)}
            {job.total > 0 && ' / ' + bytes(job.total)}
            {job.speed > 0 && ' · ' + bytes(job.speed) + '/s'}
          </span>
          <DownloadProgress job={job} />
          <b>{percent(job.done, job.total)}</b>
          <ArrowUpRight />
        </a>
      )}
      {!job && notice && (
        <a href={notice.state === 'done' ? '#models' : '#downloads'} onClick={() => setNotice(undefined)}>
          <Download />
          <strong role="status">
            {notice.state === 'done' ? 'Downloaded' : 'Download failed'} · {notice.repo}
          </strong>
          <ArrowUpRight />
        </a>
      )}
    </aside>
  )
}
