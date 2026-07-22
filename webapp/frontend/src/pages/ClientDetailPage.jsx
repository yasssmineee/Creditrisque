import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { clientAPI } from '../services/api'
import { ArrowLeft, BarChart2, Info } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, ReferenceLine } from 'recharts'

const fmtXof = (n) => n != null ? `${(n/1000).toFixed(1)}k XOF` : '—'
const fmtPct = (n) => n != null ? `${(n*100).toFixed(2)}%` : '—'
const fmtMds = (n) => n != null ? `${(n/1e9).toFixed(3)} Mds XOF` : '—'

export default function ClientDetailPage() {
  const { id }          = useParams()
  const navigate        = useNavigate()
  const [client, setCl] = useState(null)
  const [shap,  setShap]= useState([])
  const [shapGlobal, setShapGlobal] = useState(false)
  const [dpd,   setDpd] = useState([])
  const [stress,setSt]  = useState([])
  const [tab,   setTab] = useState('overview')
  const [loading,setLd] = useState(true)

  useEffect(() => {
    Promise.all([
      clientAPI.getById(id),
      clientAPI.getShap(id),
      clientAPI.getDpd(id),
      clientAPI.getStress(id),
    ]).then(([c, s, d, st]) => {
      setCl(c.data)
      const shapData = s.data || []
      // Détecter si c'est du SHAP global (feature_value = null)
      if (shapData.length > 0 && shapData[0].feature_value === null) {
        setShapGlobal(true)
      }
      setShap(shapData)
      setDpd(d.data || [])
      setSt(st.data || [])
    }).catch(console.error)
    .finally(() => setLd(false))
  }, [id])

  if (loading) return <div className="p-6 text-gray-500">Chargement...</div>
  if (!client) return <div className="p-6 text-red-500">Client non trouvé</div>

  const decColor = client.decision?.includes('APPROVE') ? 'text-green-600 bg-green-50 border-green-200'
    : client.decision?.includes('REJECT') ? 'text-red-600 bg-red-50 border-red-200'
    : 'text-yellow-600 bg-yellow-50 border-yellow-200'

  // Préparer données SHAP pour le graphique
  const shapChartData = shap.map(f => ({
    name: (f.feature_name || '').replace(/_/g, ' '),
    value: parseFloat(f.shap_value) || 0,
    abs: Math.abs(parseFloat(f.shap_value) || 0),
  })).sort((a, b) => b.abs - a.abs)

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <button onClick={() => navigate(-1)} className="p-2 hover:bg-gray-100 rounded-lg">
          <ArrowLeft size={20} />
        </button>
        <div>
          <h1 className="text-2xl font-bold text-gray-900 font-mono">{id}</h1>
          <p className="text-gray-500 text-sm">
            {client.segment} · {client.profession || 'N/A'} · {client.loan_type || 'N/A'}
          </p>
        </div>
        <div className="ml-auto">
          <span className={`px-4 py-2 rounded-xl font-semibold text-sm border ${decColor}`}>
            {client.decision_label || client.decision || 'Non scoré'}
          </span>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 bg-gray-100 p-1 rounded-lg w-fit">
        {['overview', 'shap', 'historique', 'stress'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
              tab === t ? 'bg-white text-gray-900 shadow-sm' : 'text-gray-500 hover:text-gray-700'
            }`}>
            {t.charAt(0).toUpperCase() + t.slice(1)}
          </button>
        ))}
      </div>

      {/* Overview */}
      {tab === 'overview' && (
        <div className="space-y-4">
          {/* Métriques risque */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              ['PD', fmtPct(client.pd_used), client.pd_used > 0.1 ? 'red' : client.pd_used > 0.03 ? 'orange' : 'green'],
              ['LGD', fmtPct(client.lgd), 'blue'],
              ['EAD', fmtXof(client.ead_xof), 'blue'],
              ['ECL', fmtXof(client.ecl_xof), 'orange'],
              ['RAROC', fmtPct(client.raroc), client.raroc > 0.13 ? 'green' : 'red'],
              ['Stage IFRS 9', client.stage ? `Stage ${client.stage}` : '—', 'blue'],
              ['EVA', fmtXof(client.eva_xof), client.eva_xof > 0 ? 'green' : 'red'],
              ['Taux suggéré', fmtPct(client.taux_suggere), 'blue'],
            ].map(([label, value, color]) => (
              <div key={label} className="card py-4">
                <p className="text-xs text-gray-400 mb-1">{label}</p>
                <p className={`font-bold text-lg ${
                  color === 'green' ? 'text-green-600' :
                  color === 'red'   ? 'text-red-600'   :
                  color === 'orange'? 'text-orange-600' : 'text-gray-800'
                }`}>{value}</p>
              </div>
            ))}
          </div>

          {/* Profil client */}
          <div className="card">
            <h3 className="font-semibold text-gray-800 mb-3">Profil client</h3>
            <div className="grid grid-cols-2 lg:grid-cols-3 gap-3 text-sm">
              {[
                ['Montant crédit', fmtXof(client.credit_amount_xof)],
                ['Durée', client.duration_months ? `${client.duration_months} mois` : '—'],
                ['Taux annuel', fmtPct(client.annual_rate)],
                ['Garantie', client.type_garantie || '—'],
                ['Ratio couverture', client.ratio_couverture?.toFixed(2) || '—'],
                ['DTI', fmtPct(client.dti)],
                ['Revenu mensuel', fmtXof(client.revenu_mensuel_xof)],
                ['Stabilité', client.stabilite_profil || '—'],
                ['Restructurations', client.n_restructurations ?? '—'],
              ].map(([label, value]) => (
                <div key={label}>
                  <p className="text-gray-400">{label}</p>
                  <p className="font-medium text-gray-700">{value}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Règle déclenchée */}
          {client.rule_triggered && (
            <div className="card bg-yellow-50 border-yellow-100">
              <p className="text-xs text-yellow-600 font-medium mb-1">Règle déclenchée</p>
              <p className="text-yellow-800 font-medium">{client.rule_triggered}</p>
              {client.conditions && Array.isArray(client.conditions) && client.conditions.length > 0 && (
                <div className="mt-2">
                  {client.conditions.map((c, i) => (
                    <p key={i} className="text-xs text-yellow-700">• {c}</p>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* SHAP */}
      {tab === 'shap' && (
        <div className="card">
          <div className="flex items-center gap-2 mb-4">
            <BarChart2 size={18} className="text-blue-600" />
            <h2 className="font-semibold text-gray-800">
              Facteurs de risque — SHAP {shapGlobal ? '(global segment)' : '(individuel)'}
            </h2>
            {shapGlobal && (
              <div className="flex items-center gap-1 text-xs text-gray-500 bg-gray-100 px-2 py-1 rounded-full">
                <Info size={12} />
                SHAP individuel non disponible pour ce compte — affichage du SHAP global du segment
              </div>
            )}
          </div>

          {shapChartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={320}>
              <BarChart
                data={shapChartData}
                layout="vertical"
                margin={{ left: 130, right: 30, top: 5, bottom: 5 }}
              >
                <XAxis type="number" tick={{ fontSize: 11 }}
                  tickFormatter={v => v.toFixed(3)} />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={125} />
                <Tooltip
                  formatter={(v, name) => [Number(v).toFixed(4), shapGlobal ? 'SHAP moyen abs' : 'SHAP']}
                />
                <ReferenceLine x={0} stroke="#e5e7eb" />
                <Bar dataKey="value" radius={[0, 4, 4, 0]}
                  fill="#3b82f6"
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-gray-400 text-sm">Données SHAP non disponibles</p>
          )}
        </div>
      )}

      {/* Historique DPD */}
      {tab === 'historique' && (
        <div className="card">
          <h2 className="font-semibold text-gray-800 mb-4">Historique DPD (jours de retard)</h2>
          {dpd.length > 0 ? (
            <>
              {/* Résumé */}
              <div className="grid grid-cols-3 gap-4 mb-4">
                <div>
                  <p className="text-xs text-gray-400">DPD max observé</p>
                  <p className="font-bold text-lg text-gray-800">
                    {Math.max(...dpd.map(d => d.dpd_state))} jours
                  </p>
                </div>
                <div>
                  <p className="text-xs text-gray-400">Mois en retard</p>
                  <p className="font-bold text-lg text-gray-800">
                    {dpd.filter(d => d.dpd_state > 0).length} / {dpd.length}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-gray-400">Défauts</p>
                  <p className="font-bold text-lg text-gray-800">
                    {dpd.filter(d => d.is_default).length}
                  </p>
                </div>
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={dpd}>
                  <XAxis dataKey="month" tick={{ fontSize: 10 }}
                    label={{ value: 'Mois', position: 'insideBottom', offset: -3 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip formatter={(v) => [`${v} jours`, 'DPD']} />
                  <ReferenceLine y={30} stroke="#f59e0b" strokeDasharray="3 3" label="30j" />
                  <ReferenceLine y={90} stroke="#ef4444" strokeDasharray="3 3" label="90j" />
                  <Line type="stepAfter" dataKey="dpd_state" stroke="#3b82f6"
                    strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </>
          ) : (
            <p className="text-gray-400 text-sm">Historique DPD non disponible</p>
          )}
        </div>
      )}

      {/* Stress */}
      {tab === 'stress' && (
        <div className="card">
          <h2 className="font-semibold text-gray-800 mb-4">Impact scénarios de stress</h2>
          {stress.length > 0 ? (
            <>
              <div className="grid grid-cols-3 gap-4 mb-6">
                {stress.map(s => (
                  <div key={s.scenario} className={`p-4 rounded-xl border-2 ${
                    s.scenario === 'Baseline' ? 'border-green-200 bg-green-50' :
                    s.scenario === 'Adverse'  ? 'border-yellow-200 bg-yellow-50' :
                    'border-red-200 bg-red-50'
                  }`}>
                    <p className="text-sm font-semibold text-gray-700 mb-2">{s.scenario}</p>
                    <p className="text-xs text-gray-500">PD stressée</p>
                    <p className="font-bold">{fmtPct(s.pd_stressed)}</p>
                    <p className="text-xs text-gray-500 mt-1">ECL stressé</p>
                    <p className="font-bold">{fmtXof(s.ecl_stressed_xof)}</p>
                  </div>
                ))}
              </div>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={stress}>
                  <XAxis dataKey="scenario" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => [`${(v/1000).toFixed(1)}k XOF`, 'ECL stressé']} />
                  <Bar dataKey="ecl_stressed_xof" radius={[4, 4, 0, 0]}
                    fill="#f59e0b" />
                </BarChart>
              </ResponsiveContainer>
            </>
          ) : (
            <p className="text-gray-400 text-sm">Données de stress non disponibles pour ce compte</p>
          )}
        </div>
      )}
    </div>
  )
}
