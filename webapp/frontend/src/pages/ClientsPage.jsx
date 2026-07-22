import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { clientAPI } from '../services/api'
import { Search, ChevronRight, ChevronLeft } from 'lucide-react'

// Formatter garantie pour affichage lisible
const GARANTIE_LABELS = {
  'hypotheque':   'Hypothèque',
  'nantissement': 'Nantissement',
  'caution':      'Caution',
  'sans':         'Sans garantie',
}

function DecisionBadge({ decision }) {
  if (!decision) return <span className="text-gray-300 text-xs">—</span>
  const cls = decision.includes('APPROVE') ? 'badge-approve'
    : decision.includes('REJECT') ? 'badge-reject'
    : 'badge-review'
  return <span className={cls}>{decision.replace(/_/g, ' ')}</span>
}

function StageBadge({ stage }) {
  if (!stage) return <span className="text-gray-300 text-xs">—</span>
  const cls = stage === 1 ? 'badge-stage1' : stage === 2 ? 'badge-stage2' : 'badge-stage3'
  return <span className={cls}>Stage {stage}</span>
}

const PAGE_SIZE = 50

export default function ClientsPage() {
  const [clients, setClients] = useState([])
  const [query,   setQuery]   = useState('')
  const [segment, setSegment] = useState('')  // Retail par défaut
  const [loading, setLoading] = useState(false)
  const [page,    setPage]    = useState(0)
  const [total,   setTotal]   = useState(0)
  const navigate = useNavigate()

  const search = async (p = 0) => {
    setLoading(true)
    try {
      const { data } = await clientAPI.search({
        q:       query,
        segment: segment || undefined,
        limit:   PAGE_SIZE,
        offset:  p * PAGE_SIZE,
      })
      setClients(data)
      setPage(p)
      // Estimer le total (si on reçoit PAGE_SIZE résultats, il y en a probablement plus)
      if (data.length === PAGE_SIZE) {
        setTotal((p + 2) * PAGE_SIZE)  // au moins une page de plus
      } else {
        setTotal(p * PAGE_SIZE + data.length)
      }
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { search(0) }, [])

  const handleKeyDown = (e) => { if (e.key === 'Enter') search(0) }

  const fmtPct = (n) => n != null ? `${(n*100).toFixed(1)}%` : '—'
  const fmtXof = (n) => n != null ? `${(n/1000).toFixed(0)}k` : '—'

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Clients</h1>
          <p className="text-gray-500 text-sm mt-1">
            {clients.length} résultats affichés
            {page > 0 && ` (page ${page + 1})`}
          </p>
        </div>
      </div>

      {/* Recherche */}
      <div className="card mb-4">
        <div className="flex gap-3">
          <div className="relative flex-1">
            <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" />
            <input
              className="input pl-9"
              placeholder="Rechercher par ID ou profession..."
              value={query}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
            />
          </div>
          <select className="input w-44" value={segment}
            onChange={e => { setSegment(e.target.value); }}>
            <option value="">Tous segments</option>
            <option value="RETAIL">Retail</option>
            <option value="CORPORATE">Corporate</option>
          </select>
          <button onClick={() => search(0)} className="btn-primary px-6" disabled={loading}>
            {loading ? '...' : 'Rechercher'}
          </button>
        </div>
      </div>

      {/* Table */}
      <div className="card p-0 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 border-b border-gray-100">
            <tr>
              <th className="text-left px-4 py-3 font-medium text-gray-600">ID Compte</th>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Segment</th>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Garantie</th>
              <th className="text-right px-4 py-3 font-medium text-gray-600">PD</th>
              <th className="text-right px-4 py-3 font-medium text-gray-600">ECL (k XOF)</th>
              <th className="text-right px-4 py-3 font-medium text-gray-600">RAROC</th>
              <th className="text-center px-4 py-3 font-medium text-gray-600">Stage</th>
              <th className="text-center px-4 py-3 font-medium text-gray-600">Décision</th>
              <th className="px-4 py-3"></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {clients.map(c => (
              <tr key={c.account_id}
                className="hover:bg-gray-50 cursor-pointer transition-colors"
                onClick={() => navigate(`/clients/${c.account_id}`)}>
                <td className="px-4 py-3 font-mono text-blue-600 font-medium text-xs">
                  {c.account_id}
                </td>
                <td className="px-4 py-3">
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                    c.segment === 'RETAIL'
                      ? 'bg-blue-50 text-blue-700'
                      : 'bg-purple-50 text-purple-700'
                  }`}>{c.segment}</span>
                </td>
                <td className="px-4 py-3 text-gray-600 text-xs">
                  {GARANTIE_LABELS[c.type_garantie] || c.type_garantie || '—'}
                </td>
                <td className="px-4 py-3 text-right font-medium text-xs">
                  {fmtPct(c.pd_used)}
                </td>
                <td className="px-4 py-3 text-right text-gray-600 text-xs">
                  {fmtXof(c.ecl_xof)}
                </td>
                <td className="px-4 py-3 text-right text-xs font-medium">
                  <span className={c.raroc > 0.13 ? 'text-green-600' : 'text-red-600'}>
                    {fmtPct(c.raroc)}
                  </span>
                </td>
                <td className="px-4 py-3 text-center">
                  <StageBadge stage={c.stage} />
                </td>
                <td className="px-4 py-3 text-center">
                  <DecisionBadge decision={c.decision} />
                </td>
                <td className="px-4 py-3 text-gray-400">
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
            {clients.length === 0 && !loading && (
              <tr>
                <td colSpan={9} className="px-4 py-8 text-center text-gray-400">
                  Aucun client trouvé
                </td>
              </tr>
            )}
          </tbody>
        </table>

        {/* Pagination */}
        <div className="flex items-center justify-between px-4 py-3 border-t border-gray-100 bg-gray-50">
          <p className="text-xs text-gray-500">
            {page * PAGE_SIZE + 1} – {page * PAGE_SIZE + clients.length} résultats
          </p>
          <div className="flex gap-2">
            <button
              onClick={() => search(page - 1)}
              disabled={page === 0 || loading}
              className="flex items-center gap-1 px-3 py-1.5 text-sm border border-gray-200 rounded-lg disabled:opacity-40 hover:bg-white transition-colors"
            >
              <ChevronLeft size={14} /> Précédent
            </button>
            <button
              onClick={() => search(page + 1)}
              disabled={clients.length < PAGE_SIZE || loading}
              className="flex items-center gap-1 px-3 py-1.5 text-sm border border-gray-200 rounded-lg disabled:opacity-40 hover:bg-white transition-colors"
            >
              Suivant <ChevronRight size={14} />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
