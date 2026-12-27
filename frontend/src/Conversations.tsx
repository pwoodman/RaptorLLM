import { useState } from 'react'
import { History } from 'lucide-react'
import { Sheet } from './Controls'
import { readLocal, saveLocal } from './generation'
import type { Message } from './api'

type Chat = { id: number; model: string; messages: Message[] }
const key = 'raptor-saved-chats-v1'
export function Conversations({
  model,
  history,
  restore,
  disabled,
}: {
  model: string
  history: Message[]
  restore: (c: Chat) => void
  disabled: boolean
}) {
  const [open, setOpen] = useState(false)
  const [items, setItems] = useState<Chat[]>([])
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  function update(next: Chat[]) {
    if (saveLocal(key, next)) {
      setItems(next)
      setError('')
    } else setError('Cannot save in this browser. Export the conversation or free some storage.')
  }
  function exportChat() {
    const text = history
      .map((m) => '## ' + (m.role === 'user' ? 'You' : m.model || 'Assistant') + '\n\n' + m.content)
      .join('\n\n')
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }))
    a.download = 'raptor-chat-' + Date.now() + '.md'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }
  return (
    <>
      <button
        className="secondary"
        aria-label="Saved conversations"
        disabled={disabled}
        title="Saved conversations"
        onClick={() => {
          setItems(readLocal(key, []))
          setQuery('')
          setOpen(true)
        }}
      >
        <History />
        <span>History</span>
      </button>
      {open && (
        <Sheet title="Saved conversations" close={() => setOpen(false)}>
          <p>
            Save a copy of the visible messages in this browser. Reasoning and system prompts are excluded.
            Opening a copy replaces the current chat.
          </p>
          <div className="actions">
            <button
              className="primary"
              disabled={!history.length}
              onClick={() => {
                setQuery('')
                update([
                  { id: Date.now(), model, messages: history.map(({ reasoning, ...m }) => m) },
                  ...items,
                ])
              }}
            >
              Save copy
            </button>
            <button className="secondary" disabled={!history.length} onClick={exportChat}>
              Export Markdown
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          <input
            aria-label="Search conversations"
            placeholder="Search messages"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {!items.length && <p>No saved conversations yet.</p>}
          {items
            .filter((c) => c.messages.some((m) => m.content.toLowerCase().includes(query.toLowerCase())))
            .map((c) => (
              <div key={c.id} className="row saved-chat">
                <div>
                  <button
                    className="link"
                    onClick={() => {
                      restore(c)
                      setOpen(false)
                    }}
                  >
                    {c.messages[0].content.slice(0, 72)}
                  </button>
                  <small>
                    {c.model} · {new Date(c.id).toLocaleString()}
                  </small>
                </div>
                <button
                  onClick={() => {
                    if (confirm('Delete this saved copy?')) update(items.filter((x) => x.id !== c.id))
                  }}
                >
                  Delete
                </button>
              </div>
            ))}
        </Sheet>
      )}
    </>
  )
}
