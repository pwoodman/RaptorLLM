import { useState } from 'react'
import { Cpu, LockKeyhole, MemoryStick } from 'lucide-react'

function Blocks({ labels, active }: { labels: string[]; active: string[] }) {
  return (
    <div className="dd-blocks">
      {labels.map((label) => (
        <span key={label} className={active.includes(label) ? 'lit' : ''}>
          {label}
        </span>
      ))}
    </div>
  )
}
const dense = Array.from({ length: 8 }, (_, i) => 'L' + i)
const experts = Array.from({ length: 8 }, (_, i) => 'E' + i)

export function Placement() {
  const [miss, setMiss] = useState(true)
  const scenarios = [
    {
      name: 'Dense · fits in VRAM',
      gpu: dense,
      ram: [],
      bus: 'No weight transfer',
      limit: 'VRAM bandwidth',
      desc: 'The GPU reads every layer locally for each token. All eight blocks participate.',
      memory: 46,
      speed: 98,
    },
    {
      name: 'Dense · offloaded',
      gpu: dense.slice(0, 4),
      ram: dense.slice(4),
      bus: 'Every offloaded layer',
      limit: 'PCIe traffic & CPU work',
      desc: 'Each token uses every layer. Host weights cross PCIe for GPU work, or the CPU runs its share and exchanges activations.',
      memory: 72,
      speed: 24,
    },
    {
      name: 'MoE · hybrid',
      gpu: miss ? ['E1', 'E3'] : ['E1', 'E6'],
      ram: experts,
      bus: miss ? 'E6 cache miss' : 'Both cached',
      limit: miss ? 'Expert transfer' : 'Local expert bandwidth',
      desc: miss
        ? 'The router selects E1 and E6. E1 is cached. Only E6 needs a transfer here. Some backends run cold experts on the CPU.'
        : 'Both selected experts are in VRAM. The other six stay idle. No expert weights cross the bus for this token.',
      memory: 96,
      speed: miss ? 67 : 89,
    },
  ]
  return (
    <>
      <section className="metric-line dd-intro">
        <div>
          <h2>One token through three memory layouts</h2>
          <p>
            Example for a discrete GPU with shared components pinned in VRAM. Lit blocks show active weights.
            The bars illustrate relative tradeoffs. Actual placement and speed vary by model and device.
          </p>
        </div>
        <div className="dd-switch">
          <button aria-pressed={miss} onClick={() => setMiss(true)}>
            MoE miss
          </button>
          <button aria-pressed={!miss} onClick={() => setMiss(false)}>
            MoE hit
          </button>
        </div>
      </section>
      <div className="dd-comparison">
        {scenarios.map((s, i) => {
          const moe = i === 2,
            traffic = i === 1 || (moe && miss)
          return (
            <section key={s.name} className="metric-panel">
              <h2>{s.name}</h2>
              <small>{moe ? '2 of 8 experts active' : '8 of 8 layers active'}</small>
              <div className="dd-device">
                <b>
                  <Cpu />
                  GPU · VRAM
                </b>
                <div className="dd-lock">
                  <LockKeyhole /> KV cache <span /> Embeddings <span /> Attention
                </div>
                <Blocks labels={s.gpu} active={moe ? ['E1', 'E6'] : s.gpu} />
              </div>
              <div className="dd-bus">
                <span>PCIe</span>
                <svg viewBox="0 0 56 70" aria-hidden="true">
                  <path d="M1 0 L14 14 V56 L1 70 H55 L42 56 V14 L55 0" fill="#293340" />
                  {traffic &&
                    (moe ? [28] : [19, 25, 31, 37]).map((x) => (
                      <path
                        key={x}
                        d={'M' + x + ' 64v-56m-4 6 4-6 4 6'}
                        stroke={moe ? '#55e8bf' : '#f3a759'}
                        strokeWidth={moe ? 2 : 4}
                        fill="none"
                      />
                    ))}
                </svg>
                <span>{s.bus}</span>
              </div>
              <div className="dd-device host">
                <b>
                  <MemoryStick />
                  CPU · System RAM
                </b>
                {s.ram.length ? (
                  <Blocks labels={s.ram} active={moe ? (miss ? ['E6'] : []) : s.ram} />
                ) : (
                  <div className="dd-none">No offloaded weights</div>
                )}
              </div>
              <strong>Likely limit · {s.limit}</strong>
              <p>{s.desc}</p>
              <div className="dd-relative">
                <small>Relative memory footprint</small>
                <div>
                  <i style={{ width: s.memory + '%' }} />
                </div>
                <small>Relative speed (tok/s)</small>
                <div>
                  <i style={{ width: s.speed + '%' }} />
                </div>
              </div>
            </section>
          )
        })}
      </div>
    </>
  )
}
