import { useEffect, useMemo, useRef, useState } from 'react'
import { plotIndices, type Trace } from './telemetry'

const label = (n: number) => (n >= 1000 ? +(n / 1000).toFixed(1) + 'k' : +n.toFixed(1))
function ceiling(n: number) {
  const step = 10 ** Math.floor(Math.log10(Math.max(n, 1) / 4))
  return Math.max(1, Math.ceil(n / (step * 4))) * step * 4
}

export function Performance({ rows }: { rows: Trace[] }) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(560)
  const [hover, highlight] = useState<number>()
  useEffect(() => {
    const resize = new ResizeObserver(([entry]) => setWidth(Math.max(220, entry.contentRect.width)))
    resize.observe(ref.current!)
    return () => resize.disconnect()
  }, [])
  const left = 40,
    right = width - 43,
    top = 14,
    bottom = 166
  const { points, speed, context, sMax, cMax } = useMemo(() => {
    const points = rows.filter(
      (r) => r.status === 'success' && r.gen_speed != null && r.prompt_tokens != null,
    )
    const speed = points.map((p) => p.gen_speed!)
    const context = points.map((p) => p.context_tokens ?? p.prompt_tokens! + (p.gen_tokens ?? 0))
    return {
      points,
      speed,
      context,
      sMax: ceiling(Math.max(0, ...speed)),
      cMax: ceiling(Math.max(0, ...context)),
    }
  }, [rows])
  const n = points.length
  const x = (i: number) => (n === 1 ? (left + right) / 2 : left + (i * (right - left)) / Math.max(1, n - 1))
  const y = (v: number, max: number) => bottom - ((bottom - top) * v) / max
  const ticks = Math.max(2, Math.floor((right - left) / 62))
  const index = hover == null || !n ? undefined : Math.max(0, Math.min(hover, n - 1))
  const point = index == null ? undefined : points[index]
  const lines = useMemo(() => {
    const line = (values: number[], max: number) =>
      plotIndices(values, right - left)
        .map((i) => x(i).toFixed(1) + ',' + y(values[i], max).toFixed(1))
        .join(' ')
    return { speed: line(speed, sMax), context: line(context, cMax) }
  }, [speed, context, sMax, cMax, right])
  function series(values: number[], max: number, id: keyof typeof lines, color: string) {
    const line = lines[id]
    const markers = n <= 32 ? values.map((_, i) => i) : index == null ? [] : [index]
    return (
      <g key={id}>
        <defs>
          <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity=".22" />
            <stop offset="100%" stopColor={color} stopOpacity=".015" />
          </linearGradient>
        </defs>
        {n > 1 && (
          <>
            <polygon
              points={left + ',' + bottom + ' ' + line + ' ' + right + ',' + bottom}
              fill={'url(#' + id + ')'}
            />
            <polyline
              points={line}
              stroke={color}
              strokeWidth="2.2"
              strokeDasharray={id === 'context' ? '4 4' : undefined}
              strokeLinejoin="round"
              strokeLinecap="round"
              fill="none"
            />
          </>
        )}
        {markers.map((i) => (
          <circle
            key={i}
            cx={x(i)}
            cy={y(values[i], max)}
            r={index === i ? 5 : 3.8}
            fill={color}
            stroke={index === i ? 'white' : '#15202a'}
            strokeWidth="1.5"
          />
        ))}
      </g>
    )
  }
  return (
    <div ref={ref} className="plot">
      <svg
        width={width}
        height="198"
        role="img"
        tabIndex={n ? 0 : undefined}
        aria-label="Generation speed and context tokens by inference turn. Use arrow keys to inspect turns."
        onPointerMove={(e) =>
          highlight(
            Math.max(
              0,
              Math.min(
                n - 1,
                Math.round(
                  ((e.clientX - e.currentTarget.getBoundingClientRect().left - left) / (right - left)) *
                    (n - 1),
                ),
              ),
            ),
          )
        }
        onPointerLeave={() => highlight(undefined)}
        onBlur={() => highlight(undefined)}
        onFocus={() => highlight(n - 1)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
            e.preventDefault()
            highlight(Math.min(n - 1, Math.max(0, (index ?? 0) + (e.key === 'ArrowLeft' ? -1 : 1))))
          }
        }}
      >
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <line
              x1={left}
              x2={right}
              y1={y(i, 4)}
              y2={y(i, 4)}
              stroke="#303740"
              strokeDasharray={i ? '3 4' : undefined}
            />
            {!!n && (
              <>
                <text textAnchor="end" x={left - 9} y={y(i, 4) + 4}>
                  {label((i * sMax) / 4)}
                </text>
                <text x={right + 9} y={y(i, 4) + 4}>
                  {label((i * cMax) / 4)}
                </text>
              </>
            )}
          </g>
        ))}
        {Array.from({ length: Math.min(ticks, n) }, (_, t) => {
          const i = Math.round((t * (n - 1)) / Math.max(1, Math.min(ticks, n) - 1))
          return (
            <g key={i}>
              <line x1={x(i)} x2={x(i)} y1={top} y2={bottom} stroke="#2b313a" strokeDasharray="3 4" />
              <text x={x(i)} y={bottom + 22} textAnchor="middle">
                Run {i + 1}
              </text>
            </g>
          )
        })}
        {point && <line x1={x(index!)} x2={x(index!)} y1={top} y2={bottom} stroke="#788594" />}
        {series(speed, sMax, 'speed', '#55d5ff')}
        {series(context, cMax, 'context', '#ffa851')}
      </svg>
      {point && index != null && (
        <div
          role="status"
          className="plot-tip"
          style={{ left: Math.max(0, Math.min(width - 202, x(index) - 100)) }}
        >
          <strong>
            Run {index + 1} · {new Date(point.timestamp).toLocaleString()}
          </strong>
          <div>{point.model}</div>
          <span>{speed[index].toFixed(1)} tok/s</span> · <b>{context[index].toLocaleString()} tokens</b>
        </div>
      )}
      {!n && <div className="plot-empty">No generation data for this selection</div>}
    </div>
  )
}
