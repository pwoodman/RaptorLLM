import { useState, useRef, useEffect, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { X, SlidersHorizontal } from 'lucide-react'
import { api, bytes, type LocalModel } from './api'
import {
  defaults,
  levels,
  fields,
  budget,
  readLocal,
  saveLocal,
  type Config,
  type Estimate,
  type Sampling,
} from './generation'
import './controls.css'

export function Sheet({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    dialog.current?.showModal()
  }, [])
  return createPortal(
    <dialog ref={dialog} className="controls" aria-label={title} onCancel={close}>
      <div className="modal">
        <div className="row">
          <h2>{title}</h2>
          <button aria-label="Close" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>,
    document.body,
  )
}

type Fit = { ctx: number; max_fit_ctx: number; kv_bytes: number; verdict: string; free_vram?: number }
export function ContextButton({
  model,
  active,
  refresh,
  disabled,
}: {
  model: LocalModel
  active?: number
  refresh: () => void
  disabled?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [fit, setFit] = useState<Fit>()
  const [preview, setPreview] = useState('')
  const max = Math.min(model.training_context || 262144, 262144)
  const valid = !value || (Number.isInteger(+value) && +value >= 2048 && +value <= max)
  useEffect(() => {
    setFit(undefined)
    setPreview('')
    if (!open || !valid) return
    const ctrl = new AbortController()
    const timer = setTimeout(() => {
      setPreview('Estimating memory…')
      api<Fit>('context', ctrl.signal, { model: model.id, context: +value, preview: true }).then(
        (result) => {
          if (!ctrl.signal.aborted) {
            setFit(result)
            setPreview('')
          }
        },
        () => {
          if (!ctrl.signal.aborted) setPreview('Memory estimate unavailable.')
        },
      )
    }, 350)
    return () => {
      clearTimeout(timer)
      ctrl.abort()
    }
  }, [model.id, open, value, valid])
  async function save() {
    setBusy(true)
    setError('')
    try {
      await api('context', undefined, { model: model.id, context: +value })
      refresh()
      setOpen(false)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  if (model.engine !== 'native-vulkan' || !model.modalities.includes('text')) return null
  return (
    <>
      <button
        className="secondary"
        disabled={disabled}
        onClick={() => {
          setError('')
          setValue(String(model.context_override || ''))
          setOpen(true)
        }}
      >
        Context
      </button>
      {open && (
        <Sheet
          title="Context window"
          close={() => {
            if (!busy) setOpen(false)
          }}
        >
          <p>{model.id}</p>
          <div className="readings">
            <span>
              Training <b>{model.training_context?.toLocaleString() || 'Unknown'}</b>
            </span>
            <span>
              Requested <b>{model.requested_context?.toLocaleString()}</b>
            </span>
            <span>
              Loaded <b>{active?.toLocaleString() || '—'}</b>
            </span>
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              if (valid && !busy) void save()
            }}
          >
            <label>
              Window in tokens
              <input
                type="number"
                min={2048}
                max={max}
                value={value}
                placeholder="Server default"
                onChange={(e) => setValue(e.target.value)}
              />
            </label>
            <div className="chips">
              {[0, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
                .filter((n) => n <= max)
                .map((n) => (
                  <button
                    key={n}
                    type="button"
                    aria-pressed={+value === n}
                    onClick={() => setValue(String(n || ''))}
                  >
                    {n ? n / 1024 + 'K' : 'Default'}
                  </button>
                ))}
            </div>
            {!valid && <p role="alert">Choose 2,048 to {max.toLocaleString()} tokens or clear the field.</p>}
            {preview && <p>{preview}</p>}
            {fit && (
              <div className="preview">
                <strong>
                  Estimated window {fit.ctx.toLocaleString()} · KV cache {bytes(fit.kv_bytes)}
                </strong>
                <p>
                  {fit.verdict.replaceAll('_', ' ')} ·{' '}
                  {fit.free_vram != null ? bytes(fit.free_vram) + ' free VRAM' : 'VRAM unknown'}
                </p>
                {fit.verdict === 'too_big' && <p role="alert">This model may exceed available memory.</p>}
                {fit.max_fit_ctx >= 2048 && (
                  <button
                    type="button"
                    className="link"
                    onClick={() => setValue(String(Math.min(max, fit.max_fit_ctx)))}
                  >
                    Use estimated fit ({Math.min(max, fit.max_fit_ctx).toLocaleString()})
                  </button>
                )}
              </div>
            )}
            <p>
              Applies to all clients of this server. Changing the window unloads this model. Its next load may
              reduce the window to fit memory.
            </p>
            {error && <p role="alert">{error}</p>}
            <button className="primary" disabled={busy || !valid}>
              {busy ? 'Saving…' : 'Save context'}
            </button>
          </form>
        </Sheet>
      )}
    </>
  )
}

export function Effort({
  cfg,
  change,
  disabled,
}: {
  cfg: Config
  change: (c: Config) => void
  disabled?: boolean
}) {
  return (
    <select
      aria-label="Thinking"
      value={cfg.effort}
      disabled={disabled}
      onChange={(e) => change({ ...cfg, effort: e.target.value as Config['effort'], budget: undefined })}
    >
      {Object.keys(levels).map((k) => (
        <option key={k} value={k}>
          Thinking · {k === 'xhigh' ? 'Extra high' : k[0].toUpperCase() + k.slice(1)}
        </option>
      ))}
    </select>
  )
}

export function Tune({
  cfg,
  apply,
  guest,
  estimate,
  native,
  disabled,
}: {
  cfg: Config
  apply: (c: Config) => void
  guest: boolean
  estimate?: Estimate
  native: boolean
  disabled: boolean
}) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button
        className="secondary"
        aria-label="Generation settings"
        title="Generation settings"
        disabled={disabled}
        onClick={() => setOpen(true)}
      >
        <SlidersHorizontal />
        <span>Generation</span>
      </button>
      {open && (
        <Sheet title="Generation settings" close={() => setOpen(false)}>
          <Editor
            initial={cfg}
            guest={guest}
            native={native}
            estimate={estimate}
            save={(next) => {
              apply(next)
              setOpen(false)
            }}
          />
        </Sheet>
      )}
    </>
  )
}
type Preset = { name: string; config: Config }
const key = 'raptor-chat-presets-v1'
function Editor({
  initial,
  guest,
  native,
  estimate,
  save,
}: {
  initial: Config
  guest: boolean
  native: boolean
  estimate?: Estimate
  save: (cfg: Config) => void
}) {
  const [cfg, set] = useState(initial)
  const [presets, setPresets] = useState<Preset[]>(() => (guest ? [] : readLocal(key, [])))
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const chosen = presets.find((p) => p.name === name.trim())
  const update = (next: Preset[]) => {
    if (!saveLocal(key, next)) {
      setError('Cannot store presets in this browser.')
      return false
    }
    setPresets(next)
    return true
  }
  const separate = native && estimate?.budget !== false
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        if (
          name.trim() &&
          !guest &&
          !update([...presets.filter((p) => p !== chosen), { name: name.trim(), config: cfg }])
        )
          return
        save(cfg)
      }}
    >
      {!guest && (
        <div className="preset-row">
          <select
            aria-label="Apply preset"
            value=""
            onChange={(e) => {
              const p = presets.find((p) => p.name === e.target.value)
              if (p) {
                set(p.config)
                setName(p.name)
              }
            }}
          >
            <option value="">Load preset…</option>
            {presets.map((p) => (
              <option key={p.name}>{p.name}</option>
            ))}
          </select>
          <input
            aria-label="Preset name"
            maxLength={60}
            placeholder="Optional preset name"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          {chosen && (
            <button
              type="button"
              className="link"
              onClick={() => {
                if (update(presets.filter((p) => p !== chosen))) setName('')
              }}
            >
              Delete
            </button>
          )}
        </div>
      )}
      <label>
        System prompt
        <textarea
          rows={3}
          placeholder="Optional instructions"
          value={cfg.system}
          onChange={(e) => set({ ...cfg, system: e.target.value })}
        />
      </label>
      <div className="numbers">
        <label>
          Max reply tokens
          <input
            type="number"
            min={4}
            max={65536}
            required
            value={cfg.limit || ''}
            onChange={(e) => set({ ...cfg, limit: +e.target.value })}
          />
        </label>
        <label>
          Thinking
          <Effort cfg={cfg} change={set} />
        </label>
        <label>
          Reasoning tokens
          <input
            type="number"
            min={1}
            max={65536}
            disabled={!separate || cfg.effort === 'off'}
            placeholder={separate ? String(levels[cfg.effort]) : 'Template controlled'}
            value={cfg.budget ?? ''}
            onChange={(e) => set({ ...cfg, budget: +e.target.value || undefined })}
          />
        </label>
        <label>
          Time limit in seconds
          <input
            type="number"
            min={1}
            max={86400}
            placeholder="No timer"
            value={cfg.timeout || ''}
            onChange={(e) => set({ ...cfg, timeout: +e.target.value })}
          />
        </label>
      </div>
      <p>
        {estimate?.always ? 'This architecture requires reasoning. ' : ''}
        {!estimate?.effort ? 'This template may ignore effort levels. ' : ''}
        {separate && cfg.effort !== 'off'
          ? 'Up to ' +
            budget(cfg) +
            ' reasoning tokens on supported models. At least 25% of the reply limit is reserved for the answer and closing tag.'
          : 'The reply limit includes reasoning. Off depends on the template.'}
      </p>
      <div className="numbers">
        <label>
          Previous turns to send
          <input
            type="number"
            min={1}
            max={10000}
            placeholder="All turns"
            value={cfg.turns || ''}
            onChange={(e) => set({ ...cfg, turns: +e.target.value })}
          />
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={cfg.json}
            onChange={(e) => set({ ...cfg, json: e.target.checked })}
          />
          JSON output
        </label>
      </div>
      <h3>Sampling</h3>
      <p>Clear a field to use the model default. A fixed seed helps repeat a run.</p>
      <div className="numbers">
        {(Object.keys(fields) as (keyof Sampling)[]).map((k) => {
          const [label, min, max, step] = fields[k]
          return (
            <label key={k}>
              {label}
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                placeholder={String(estimate?.sampling[k] ?? 'Default')}
                value={cfg.sampling[k] ?? ''}
                onChange={(e) =>
                  set({
                    ...cfg,
                    sampling: { ...cfg.sampling, [k]: e.target.value === '' ? undefined : +e.target.value },
                  })
                }
              />
            </label>
          )
        })}
      </div>
      <label>
        Stop sequences
        <textarea
          rows={2}
          placeholder="One per line"
          value={cfg.stops}
          onChange={(e) => set({ ...cfg, stops: e.target.value })}
        />
      </label>
      <p>
        {guest
          ? 'Settings last for this session.'
          : 'Settings and named presets, including system prompts, are saved in this browser.'}
      </p>
      {error && <p role="alert">{error}</p>}
      <div className="row">
        <button
          type="button"
          className="secondary"
          onClick={() => {
            set(defaults)
            setName('')
          }}
        >
          Reset
        </button>
        <button className="primary">
          {chosen ? 'Update preset & apply' : name.trim() ? 'Save preset & apply' : 'Apply'}
        </button>
      </div>
    </form>
  )
}
