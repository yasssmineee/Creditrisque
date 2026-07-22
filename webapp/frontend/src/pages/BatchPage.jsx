import { useEffect, useState } from 'react'
import { batchAPI } from '../services/api'
import { CheckCircle, XCircle, Clock, ChevronRight } from 'lucide-react'

const StatusIcon = ({ status }) => {
  if (status === 'success') return <CheckCircle size={16} className="text-green-500" />
  if (status === 'failed')  return <XCircle     size={16} className="text-red-500" />
  return <Clock size={16} className="text-blue-500" />
}

export default function BatchPage() {
  const [runs,    setRuns]    = useState([])
  const [models,  setModels]  = useState([])
  const [summary, setSummary] = useState([])
  const [tab,     setTab]     = useState('runs')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([batchAPI.listRuns(), batchAPI.getModels(), batchAPI.getSummary()])
      .then(([r, m, s]) => { setRuns(r.data); setModels(m.data); setSummary(s.data) })
      .catch(console.error)
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="p-6 text-gray-500">Chargement...</div>

  return (
    <div className="p-6">
      <h1 className="text-2xl font-bold text-gray-900 mb-6">Batch & Monitoring</h1>

      {/* Summary pipeline */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mb-6">
        {summary.map(r => (
          <div key={r.phase} className="card py-3">
            <div className="flex items-center gap-2 mb-1">
              <StatusIcon status={r.status} />
              <span className="text-sm font-medium text-gray-700">{r.phase}</span>
            </div>
            <p className="text-xs text-gray-400">{r.row_count?.toLocaleString('fr-FR')} lignes</p>
            <p className="text-xs text-gray-400">{r.completed_at ? new Date(r.completed_at).toLocaleDateString('fr-FR') : '—'}</p>
          </div>
        ))}
      </div>

      {/* Tabs */}
      <div className="flex gap-1 bg-gray-100 p-1 rounded-lg w-fit mb-4">
        {['runs', 'models'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
              tab === t ? 'bg-white shadow-sm' : 'text-gray-500'
            }`}>
            {t === 'runs' ? 'Historique runs' : 'Modèles ML'}
          </button>
        ))}
      </div>

      {tab === 'runs' && (
        <div className="card p-0 overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-50 border-b border-gray-100">
              <tr>
                <th className="text-left px-4 py-3 font-medium text-gray-600">Run ID</th>
                <th className="text-left px-4 py-3 font-medium text-gray-600">Phase</th>
                <th className="text-center px-4 py-3 font-medium text-gray-600">Statut</th>
                <th className="text-right px-4 py-3 font-medium text-gray-600">Lignes</th>
                <th className="text-right px-4 py-3 font-medium text-gray-600">Durée</th>
                <th className="text-left px-4 py-3 font-medium text-gray-600">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-50">
              {runs.map(r => (
                <tr key={r.run_id} className="hover:bg-gray-50">
                  <td className="px-4 py-3 font-mono text-gray-600">#{r.run_id}</td>
                  <td className="px-4 py-3 font-medium">{r.phase}</td>
                  <td className="px-4 py-3 text-center">
                    <div className="flex items-center justify-center gap-1">
                      <StatusIcon status={r.status} />
                      <span className={`text-xs ${
                        r.status === 'success' ? 'text-green-600' :
                        r.status === 'failed'  ? 'text-red-600'   : 'text-blue-600'
                      }`}>{r.status}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 text-right text-gray-500">{r.row_count?.toLocaleString('fr-FR') || '—'}</td>
                  <td className="px-4 py-3 text-right text-gray-500">
                    {r.duration_sec ? `${Math.round(r.duration_sec)}s` : '—'}
                  </td>
                  <td className="px-4 py-3 text-gray-500 text-xs">
                    {r.started_at ? new Date(r.started_at).toLocaleString('fr-FR') : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'models' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {models.map((m, i) => (
            <div key={i} className="card">
              <div className="flex items-start justify-between mb-3">
                <div>
                  <h3 className="font-semibold text-gray-800">{m.model_name}</h3>
                  <p className="text-sm text-gray-500">{m.segment} · {m.algo}</p>
                </div>
                <span className={`text-xs px-2 py-1 rounded-full font-medium ${
                  m.role === 'champion' ? 'bg-gold-100 bg-yellow-100 text-yellow-700' : 'bg-gray-100 text-gray-600'
                }`}>{m.role}</span>
              </div>
              {m.metrics && (
                <div className="grid grid-cols-3 gap-2">
                  {Object.entries(typeof m.metrics === 'string' ? JSON.parse(m.metrics) : m.metrics)
                    .slice(0, 6)
                    .map(([k, v]) => (
                      <div key={k}>
                        <p className="text-xs text-gray-400">{k.toUpperCase()}</p>
                        <p className="text-sm font-medium">{typeof v === 'number' ? v.toFixed(4) : v}</p>
                      </div>
                    ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
