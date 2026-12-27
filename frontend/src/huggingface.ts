import type { FileOption } from './api'

export type Source = { repo: string; file?: string }
export type Repo = { id: string; downloads: number; gated: boolean; created?: string }
export const orders = {
  Trending: 'trendingScore',
  Newest: 'createdAt',
  'Most downloaded': 'downloads',
} as const

// Only repository IDs reach the server. Never forward arbitrary URLs or query parameters.
export function parseSource(text: string): Source | undefined {
  const value = text.trim()
  if (!value.includes('/')) return
  let path = value
  if (value.includes('://')) {
    const url = new URL(value)
    if (url.origin !== 'https://huggingface.co' || url.username || url.password)
      throw new Error('Use a huggingface.co model link or owner/repository.')
    path = url.pathname.slice(1)
  }
  const [owner, name, ...rest] = path.replace(/\/+$/, '').split('/')
  if (![owner, name].every((s) => s && /^[\w-][\w.-]{0,95}$/.test(s)))
    throw new Error('Enter a Hugging Face repository as owner/repository.')
  const repo = owner + '/' + name
  if (!rest.length || rest.join('/') === 'tree/main') return { repo }
  if (!['resolve', 'blob'].includes(rest[0]) || rest[1] !== 'main')
    throw new Error('Use the repository or a GGUF file on its main branch.')
  const file = decodeURIComponent(rest.slice(2).join('/'))
  if (!file.toLowerCase().endsWith('.gguf') || file.includes('..')) throw new Error('Choose a GGUF file.')
  return { repo, file }
}

export function chooseFile(files: FileOption[], requested?: string) {
  if (requested) {
    const partOne = requested.replace(/-\d{5}-of-(\d{5}\.gguf)$/i, '-00001-of-$1')
    const match = files.find((f) => f.path === requested || f.path === partOne)
    if (!match) throw new Error('The requested file is no longer listed. Choose an available file below.')
    return match.downloaded ? [] : [match.path!]
  }
  const standard = files.find((f) => f.kind === 'model' && f.path && f.quant === 'Q4_K_M' && !f.downloaded)
  return standard?.path ? [standard.path] : []
}
