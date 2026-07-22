import { useState, useRef, useEffect } from 'react'
import { useAuth } from '../context/AuthContext'
import { assistantAPI } from '../services/api'
import { Send, Bot, User, RefreshCw, Clock } from 'lucide-react'

const SUGGESTIONS = [
  "Quel est l'ECL total du portefeuille ?",
  "Quelle est la définition du Stage 2 selon IFRS 9 ?",
  "Quels facteurs augmentent le plus la PD ?",
  "Quel est le RAROC global du portefeuille ?",
  "Nos provisions sont-elles conformes à la BCEAO ?",
]

const ROUTE_COLORS = {
  REGULATORY: 'bg-purple-100 text-purple-700',
  PORTFOLIO:  'bg-blue-100 text-blue-700',
  CASE:       'bg-green-100 text-green-700',
  EXPLAIN:    'bg-orange-100 text-orange-700',
  HYBRID:     'bg-pink-100 text-pink-700',
}

const WELCOME_MSG = {
  role: 'assistant',
  content: "Bonjour ! Je suis votre assistant bancaire UEMOA. Je peux répondre à vos questions sur les normes IFRS 9, le portefeuille de crédit, les décisions, et expliquer les modèles de risque.",
  route: null,
  ts: new Date().toISOString(),
}

const fmtTime = (iso) => {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
  } catch { return '' }
}

export default function AssistantPage() {
  const { user } = useAuth()
  const storageKey = `assistant_messages_${user?.username || 'guest'}`

  // Initialisation depuis sessionStorage — clé par utilisateur
  const [messages, setMessages] = useState(() => {
    try {
      const saved = sessionStorage.getItem(`assistant_messages_${user?.username || 'guest'}`)
      return saved ? JSON.parse(saved) : [WELCOME_MSG]
    } catch {
      return [WELCOME_MSG]
    }
  })

  const [input,   setInput]   = useState('')
  const [loading, setLoading] = useState(false)
  const endRef  = useRef(null)
  const inputRef = useRef(null)

  // Sauvegarder dans sessionStorage à chaque changement
  useEffect(() => {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(messages))
    } catch {}
  }, [messages])

  // Scroll automatique vers le bas
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const send = async (question = input) => {
    if (!question.trim() || loading) return

    const userMsg = {
      role:    'user',
      content: question,
      ts:      new Date().toISOString(),
    }
    setMessages(prev => [...prev, userMsg])
    setInput('')
    setLoading(true)

    try {
      const { data } = await assistantAPI.ask(question)
      setMessages(prev => [...prev, {
        role:       'assistant',
        content:    data.answer,
        route:      data.route,
        confidence: data.route_confidence,
        sources:    data.sources,
        score:      data.overall_score,
        engine:     data.engine_used,
        ts:         new Date().toISOString(),
      }])
    } catch {
      setMessages(prev => [...prev, {
        role:    'assistant',
        content: "Une erreur s'est produite. Veuillez réessayer.",
        route:   null,
        ts:      new Date().toISOString(),
      }])
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }

  const reset = async () => {
    try { await assistantAPI.resetSession() } catch {}
    sessionStorage.removeItem(storageKey)
    setMessages([WELCOME_MSG])
  }

  const userMessages = messages.filter(m => m.role === 'user').length

  return (
    <div className="flex flex-col h-full p-6">
      {/* Header */}
      <div className="flex items-center justify-between mb-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 flex items-center gap-2">
            <Bot size={24} className="text-blue-600" />
            Assistant IA
          </h1>
          <p className="text-gray-500 text-sm mt-1">
            IFRS 9 · Portefeuille · Risque crédit · BCEAO
            {userMessages > 0 && (
              <span className="ml-2 text-blue-500">
                · {userMessages} question{userMessages > 1 ? 's' : ''} cette session
              </span>
            )}
          </p>
        </div>
        <button
          onClick={reset}
          className="btn-secondary flex items-center gap-2 text-sm"
          title="Effacer l'historique et démarrer une nouvelle session"
        >
          <RefreshCw size={14} />
          Nouvelle session
        </button>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-auto space-y-4 mb-4 pr-1">
        {messages.map((msg, i) => (
          <div key={i} className={`flex gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}>
            {/* Avatar */}
            <div className={`w-8 h-8 rounded-full flex-shrink-0 flex items-center justify-center text-white text-sm ${
              msg.role === 'user' ? 'bg-blue-600' : 'bg-gray-700'
            }`}>
              {msg.role === 'user' ? <User size={14} /> : <Bot size={14} />}
            </div>

            {/* Bubble */}
            <div className={`max-w-[75%] flex flex-col gap-1 ${
              msg.role === 'user' ? 'items-end' : 'items-start'
            }`}>
              <div className={`rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                msg.role === 'user'
                  ? 'bg-blue-600 text-white rounded-tr-sm'
                  : 'bg-white border border-gray-100 text-gray-800 rounded-tl-sm shadow-sm'
              }`}>
                {msg.content}
              </div>

              {/* Timestamp */}
              {msg.ts && (
                <div className={`flex items-center gap-1 px-1 ${
                  msg.role === 'user' ? 'flex-row-reverse' : ''
                }`}>
                  <Clock size={10} className="text-gray-300" />
                  <span className="text-xs text-gray-300">{fmtTime(msg.ts)}</span>
                </div>
              )}

              {/* Metadata (assistant only) */}
              {msg.role === 'assistant' && msg.route && (
                <div className="flex items-center gap-2 px-1 flex-wrap">
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                    ROUTE_COLORS[msg.route] || 'bg-gray-100 text-gray-600'
                  }`}>
                    {msg.route}
                  </span>
                  {msg.engine && (
                    <span className="text-xs text-gray-400">{msg.engine}</span>
                  )}
                  {msg.score != null && (
                    <span className="text-xs text-gray-400">
                      score {msg.score.toFixed(2)}
                    </span>
                  )}
                </div>
              )}

              {/* Sources */}
              {msg.sources?.length > 0 && (
                <p className="text-xs text-gray-400 px-1">
                  Sources : {[...new Set(msg.sources.map(s => s.source || s))]
                    .slice(0, 3).join(' · ')}
                </p>
              )}
            </div>
          </div>
        ))}

        {/* Loading indicator */}
        {loading && (
          <div className="flex gap-3">
            <div className="w-8 h-8 rounded-full bg-gray-700 flex items-center justify-center">
              <Bot size={14} className="text-white" />
            </div>
            <div className="bg-white border border-gray-100 rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm">
              <div className="flex gap-1 items-center">
                {[0, 1, 2].map(i => (
                  <div key={i}
                    className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"
                    style={{ animationDelay: `${i * 0.15}s` }}
                  />
                ))}
                <span className="text-xs text-gray-400 ml-2">Analyse en cours...</span>
              </div>
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      {/* Suggestions — uniquement au début */}
      {userMessages === 0 && (
        <div className="mb-3 flex flex-wrap gap-2">
          {SUGGESTIONS.map((s, i) => (
            <button
              key={i}
              onClick={() => send(s)}
              className="text-xs px-3 py-1.5 bg-white border border-gray-200 hover:border-blue-300 hover:text-blue-600 rounded-full transition-colors text-gray-600"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {/* Input */}
      <div className="flex gap-3">
        <input
          ref={inputRef}
          className="input flex-1"
          placeholder="Posez votre question sur le risque de crédit..."
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && !e.shiftKey && send()}
          disabled={loading}
        />
        <button
          onClick={() => send()}
          disabled={!input.trim() || loading}
          className="btn-primary px-4 disabled:opacity-50"
        >
          <Send size={16} />
        </button>
      </div>
    </div>
  )
}
