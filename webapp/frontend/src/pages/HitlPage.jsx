import { useEffect, useState } from 'react'
import { hitlAPI } from '../services/api'
import { AlertTriangle, CheckCircle, XCircle, ChevronLeft, ChevronRight } from 'lucide-react'

const PAGE_SIZE = 20

const STATUS_STYLES = {
  PENDING:   'bg-yellow-100 text-yellow-700',
  APPROVED:  'bg-green-100 text-green-700',
  REJECTED:  'bg-red-100 text-red-700',
  CORRECTED: 'bg-blue-100 text-blue-700',
}

const PRIORITY_STYLES = {
  HIGH:   'bg-red-50 text-red-600 border border-red-200',
  MEDIUM: 'bg-gray-50 text-gray-600 border border-gray-200',
}

export default function HitlPage() {
  const [tickets,  setTickets]  = useState([])
  const [filter,   setFilter]   = useState('PENDING')
  const [priority, setPriority] = useState('')
  const [loading,  setLoading]  = useState(true)
  const [selected, setSelected] = useState(null)
  const [decision, setDecision] = useState('')
  const [reason,   setReason]   = useState('')
  const [saving,   setSaving]   = useState(false)
  const [page,     setPage]     = useState(0)
  const [total,    setTotal]    = useState(0)
  const [segment,  setSegment]  = useState('')
  const [search,   setSearch]   = useState('')

  const load = async (p = 0) => {
    setLoading(true)
    try {
      const params = new URLSearchParams({ limit: PAGE_SIZE, offset: p * PAGE_SIZE })
      if (filter)   params.append('status', filter)
      if (priority) params.append('priority', priority)

      const { data } = await hitlAPI.listTickets(
        filter || undefined,
        PAGE_SIZE,
        p * PAGE_SIZE,
        segment,
        search,
      )
      setTickets(data)
      setPage(p)
      if (data.length === PAGE_SIZE) setTotal((p + 2) * PAGE_SIZE)
      else setTotal(p * PAGE_SIZE + data.length)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    setSelected(null)
    setDecision('')
    setReason('')
    load(0)
  }, [filter, priority, segment, search])

  const resolve = async () => {
    if (!selected || !decision) return
    setSaving(true)
    try {
      await hitlAPI.resolveTicket(selected.ticket_id, { decision, reason })
      setSelected(null); setDecision(''); setReason('')
      load(page)
    } catch (e) {
      alert(e.response?.data?.detail || 'Erreur')
    } finally {
      setSaving(false)
    }
  }

  // Stats rapides depuis les tickets chargés
  const pendingCount = tickets.filter(t => t.status === 'PENDING').length
  const highCount    = tickets.filter(t => t.priority === 'HIGH').length

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-2">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">File HITL</h1>
          <p className="text-gray-500 text-sm mt-1">
            Validation humaine des décisions en zone grise
          </p>
        </div>
        {filter === 'PENDING' && (
          <div className="flex gap-3">
            <div className="card py-2 px-4 text-center">
              <p className="text-xs text-gray-400">Cette page</p>
              <p className="text-lg font-bold text-yellow-600">{pendingCount}</p>
            </div>
            <div className="card py-2 px-4 text-center">
              <p className="text-xs text-gray-400">Priorité haute</p>
              <p className="text-lg font-bold text-red-600">{highCount}</p>
            </div>
          </div>
        )}
      </div>

      {/* Filtres */}
      <div className="flex gap-2 mb-4 flex-wrap">
        {/* Filtre statut */}
        <div className="flex gap-1">
          {['PENDING', 'APPROVED', 'REJECTED', 'CORRECTED'].map(s => (
            <button key={s} onClick={() => { setFilter(s); setPage(0) }}
              className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                filter === s
                  ? 'bg-blue-600 text-white'
                  : 'bg-white border border-gray-200 text-gray-600 hover:bg-gray-50'
              }`}>
              {s}
            </button>
          ))}
        </div>

        {/* Recherche client */}
        <input
          className="input text-sm py-1.5 w-40"
          placeholder="ID client..."
          value={search}
          onChange={e => { setSearch(e.target.value); setPage(0) }}
        />

        {/* Filtre segment */}
        <select className="input text-sm py-1.5 w-36"
          value={segment} onChange={e => { setSegment(e.target.value); setPage(0) }}>
          <option value="">Tous segments</option>
          <option value="RETAIL">Retail</option>
          <option value="CORPORATE">Corporate</option>
        </select>

        {/* Filtre priorité */}
        <div className="flex gap-1 ml-2">
          {[['', 'Toutes'], ['HIGH', 'Haute'], ['MEDIUM', 'Moyenne']].map(([val, label]) => (
            <button key={val} onClick={() => { setPriority(val); setPage(0) }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                priority === val
                  ? 'bg-gray-700 text-white'
                  : 'bg-white border border-gray-200 text-gray-500 hover:bg-gray-50'
              }`}>
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Liste tickets */}
        <div>
          {/* Pagination info */}
          <div className="flex items-center justify-between mb-2 text-xs text-gray-500">
            <span>
              {page * PAGE_SIZE + 1}–{Math.min(page * PAGE_SIZE + tickets.length, total)} tickets
            </span>
            <div className="flex gap-1">
              <button onClick={() => load(page - 1)} disabled={page === 0 || loading}
                className="p-1 rounded hover:bg-gray-100 disabled:opacity-30">
                <ChevronLeft size={14} />
              </button>
              <span className="px-2 py-0.5">Page {page + 1}</span>
              <button onClick={() => load(page + 1)}
                disabled={tickets.length < PAGE_SIZE || loading}
                className="p-1 rounded hover:bg-gray-100 disabled:opacity-30">
                <ChevronRight size={14} />
              </button>
            </div>
          </div>

          {/* Liste */}
          <div className="space-y-2">
            {loading && (
              <div className="card text-center py-8 text-gray-400">Chargement...</div>
            )}
            {!loading && tickets.length === 0 && (
              <div className="card text-center py-8 text-gray-400">
                <AlertTriangle size={32} className="mx-auto mb-2 opacity-40" />
                Aucun ticket {filter.toLowerCase()}
              </div>
            )}
            {tickets.map(t => (
              <div key={t.ticket_id}
                onClick={() => setSelected(t)}
                className={`card cursor-pointer transition-all py-3 ${
                  selected?.ticket_id === t.ticket_id
                    ? 'ring-2 ring-blue-500'
                    : 'hover:shadow-md'
                }`}>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <p className="font-mono text-sm text-blue-600 font-medium truncate">
                        {t.client_id}
                      </p>
                      {t.priority && (
                        <span className={`text-xs px-1.5 py-0.5 rounded font-medium ${
                          PRIORITY_STYLES[t.priority] || ''
                        }`}>
                          {t.priority}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-gray-600 truncate">{t.reason}</p>
                    <p className="text-xs text-gray-400 mt-1">
                      Confiance : {t.confidence_before != null
                        ? `${(t.confidence_before * 100).toFixed(0)}%`
                        : '—'}
                      {t.created_at && ` · ${new Date(t.created_at).toLocaleDateString('fr-FR')}`}
                    </p>
                  </div>
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium flex-shrink-0 ${
                    STATUS_STYLES[t.status] || 'bg-gray-100 text-gray-600'
                  }`}>
                    {t.status}
                  </span>
                </div>
                {t.reviewer && (
                  <p className="text-xs text-gray-400 mt-1 pt-1 border-t border-gray-50">
                    Résolu par {t.reviewer}
                  </p>
                )}
              </div>
            ))}
          </div>

          {/* Pagination bas */}
          {tickets.length > 0 && (
            <div className="flex justify-center gap-2 mt-3">
              <button onClick={() => load(page - 1)} disabled={page === 0 || loading}
                className="flex items-center gap-1 px-3 py-1.5 text-sm border border-gray-200 rounded-lg disabled:opacity-40 hover:bg-white">
                <ChevronLeft size={14} /> Précédent
              </button>
              <button onClick={() => load(page + 1)}
                disabled={tickets.length < PAGE_SIZE || loading}
                className="flex items-center gap-1 px-3 py-1.5 text-sm border border-gray-200 rounded-lg disabled:opacity-40 hover:bg-white">
                Suivant <ChevronRight size={14} />
              </button>
            </div>
          )}
        </div>

        {/* Panel résolution */}
        <div>
          {selected ? (
            <div className="card h-fit sticky top-6">
              <h2 className="font-semibold text-gray-800 mb-4">
                {selected.status === 'PENDING' ? 'Résoudre le ticket' : 'Détail du ticket'}
              </h2>

              {/* Infos ticket */}
              <div className="bg-gray-50 rounded-lg p-3 mb-4 space-y-2">
                <div className="flex justify-between">
                  <span className="text-xs text-gray-500">Client</span>
                  <span className="text-sm font-mono font-medium text-blue-600">
                    {selected.client_id}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-xs text-gray-500">Raison</span>
                  <span className="text-xs text-gray-700 text-right max-w-[60%]">
                    {selected.reason}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-xs text-gray-500">Score de confiance</span>
                  <span className="text-sm font-medium">
                    {selected.confidence_before != null
                      ? `${(selected.confidence_before * 100).toFixed(0)}%`
                      : '—'}
                  </span>
                </div>
                {selected.priority && (
                  <div className="flex justify-between">
                    <span className="text-xs text-gray-500">Priorité</span>
                    <span className={`text-xs px-2 py-0.5 rounded font-medium ${
                      PRIORITY_STYLES[selected.priority] || ''
                    }`}>
                      {selected.priority}
                    </span>
                  </div>
                )}
                {/* Données de scoring */}
                {selected.features_pending && (() => {
                  try {
                    const fp = typeof selected.features_pending === 'string'
                      ? JSON.parse(selected.features_pending)
                      : selected.features_pending
                    return (
                      <>
                        <div className="flex justify-between">
                          <span className="text-xs text-gray-500">Segment</span>
                          <span className="text-xs font-medium text-gray-700">
                            {fp.segment || '—'}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-xs text-gray-500">PD</span>
                          <span className="text-sm font-medium text-orange-600">
                            {fp.pd_used != null ? (fp.pd_used * 100).toFixed(2) + '%' : '—'}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-xs text-gray-500">RAROC</span>
                          <span className={`text-sm font-medium ${
                            fp.raroc > 0 ? 'text-green-600' : 'text-red-600'
                          }`}>
                            {fp.raroc != null ? (fp.raroc * 100).toFixed(2) + '%' : '—'}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-xs text-gray-500">ECL</span>
                          <span className="text-sm font-medium text-gray-700">
                            {fp.ecl_xof != null ? (fp.ecl_xof / 1000).toFixed(1) + 'k XOF' : '—'}
                          </span>
                        </div>
                      </>
                    )
                  } catch { return null }
                })()}
              </div>

              {/* Panel résolution (PENDING uniquement) */}
              {selected.status === 'PENDING' ? (
                <div className="space-y-3">
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-2">
                      Décision *
                    </label>
                    <div className="grid grid-cols-3 gap-2">
                      {[
                        ['APPROVED',  'Approuver', 'green'],
                        ['CORRECTED', 'Corriger',  'blue'],
                        ['REJECTED',  'Rejeter',   'red'],
                      ].map(([val, label, color]) => (
                        <button key={val} onClick={() => setDecision(val)}
                          className={`py-2 rounded-lg text-sm font-medium border-2 transition-colors ${
                            decision === val
                              ? color === 'green' ? 'border-green-500 bg-green-50 text-green-700'
                              : color === 'red'   ? 'border-red-500 bg-red-50 text-red-700'
                              : 'border-blue-500 bg-blue-50 text-blue-700'
                              : 'border-gray-200 text-gray-600 hover:bg-gray-50'
                          }`}>
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      Justification
                    </label>
                    <textarea className="input resize-none" rows={3}
                      placeholder="Raison de la décision..."
                      value={reason}
                      onChange={e => setReason(e.target.value)} />
                  </div>

                  <button onClick={resolve}
                    disabled={!decision || saving}
                    className="btn-primary w-full disabled:opacity-50">
                    {saving ? 'Enregistrement...' : 'Confirmer la décision'}
                  </button>
                </div>
              ) : (
                /* Ticket déjà résolu */
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-xs text-gray-500">Statut final</span>
                    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                      STATUS_STYLES[selected.status]
                    }`}>{selected.status}</span>
                  </div>
                  {selected.reviewer && (
                    <div className="flex justify-between">
                      <span className="text-xs text-gray-500">Résolu par</span>
                      <span className="text-sm font-medium">{selected.reviewer}</span>
                    </div>
                  )}
                  {selected.rejection_reason && (
                    <div>
                      <span className="text-xs text-gray-500">Justification</span>
                      <p className="text-sm text-gray-700 mt-1">{selected.rejection_reason}</p>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="card text-center py-12 text-gray-400">
              <AlertTriangle size={32} className="mx-auto mb-2 opacity-30" />
              <p className="text-sm">Sélectionnez un ticket pour le traiter</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
