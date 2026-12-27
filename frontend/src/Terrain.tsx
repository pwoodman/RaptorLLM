import { useEffect, useRef } from 'react'

// A static projection of a folded surface. Redraw only when the header changes size.
export function Terrain() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d')!
    const observer = new ResizeObserver(() => {
      const w = canvas.clientWidth,
        h = canvas.clientHeight
      const dpr = Math.min(2, devicePixelRatio)
      canvas.width = w * dpr
      canvas.height = h * dpr
      ctx.scale(dpr, dpr)
      let seed = 524
      const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
      for (let i = 0; i < 900; i++) {
        const x = rand() * w,
          y = rand() * h
        ctx.fillStyle = 'rgba(123,248,230,' + rand() * 0.44 + ')'
        ctx.fillRect(x, y, rand() * 1.7, 1.2)
      }
      const bell = (x: number, width: number) => Math.exp(-(x * x) / (width * width))
      function point(x: number, z: number) {
        const u = x / w,
          v = u + 0.13 * z
        const ridge = 0.19 * bell(v - 0.39, 0.12) + 0.45 * bell(v - 0.73, 0.137) + 0.31 * bell(v - 1.06, 0.1)
        const folds =
          Math.sin(26 * v + z * 4) * 0.046 +
          Math.sin(12 * v - z * 7) * 0.072 +
          Math.sin(43 * u + 5 * z) * 0.029
        return (
          h *
          (0.72 +
            z * 0.52 -
            (ridge + folds) * (0.7 + 0.3 * Math.cos(z * 5)) -
            0.14 * Math.sin(12 * u - 5 * z))
        )
      }
      for (let row = 0; row < 86; row++) {
        const z = row / 85
        const bright = 0.5 + 0.5 * Math.cos(11 * z)
        ctx.beginPath()
        for (let x = 0; x <= w + 4; x += 2) ctx.lineTo(x, point(x, z))
        ctx.strokeStyle = 'rgba(58,236,209,' + (0.16 + 0.37 * bright) + ')'
        ctx.lineWidth = 0.65
        ctx.stroke()
        for (let x = 0; x <= w + 4; x += 5) {
          const y = point(x, z)
          ctx.fillStyle = 'rgba(112,255,223,' + (0.34 + bright * 0.5) + ')'
          const r = (rand() > 0.99 ? 2 : 1.1) + bright * 0.36
          ctx.fillRect(x, y - r / 2, r, r)
          if (row % 2 === 0) {
            ctx.beginPath()
            ctx.moveTo(x, y)
            ctx.lineTo(x, point(x, (row + 2) / 85))
            ctx.strokeStyle = 'rgba(36,205,203,.22)'
            ctx.stroke()
          }
        }
      }
    })
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [])
  return <canvas ref={ref} aria-hidden="true" />
}
