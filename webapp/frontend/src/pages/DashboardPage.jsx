import { useEffect, useState } from 'react'
import { useAuth } from '../context/AuthContext'
import { dashboardAPI } from '../services/api'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { Database } from 'lucide-react'

// Formatters
const fmtMds  = (n) => n != null ? `${(Number(n)/1000).toFixed(3)} Mds XOF` : '—'  // entrée en M XOF
const fmtXof  = (n) => n != null ? `${(Number(n)/1e9).toFixed(2)} Mds XOF` : '—'   // entrée en XOF
const fmtPct  = (n) => n != null ? `${(Number(n)*100).toFixed(2)}%` : '—'
const fmtPctRaw = (n) => n != null ? `${Number(n).toFixed(2)}%` : '—'               // déjà en %

function KpiCard({ label, value, sub, color = 'blue' }) {
  const colors = {
    blue:   'text-blue-600',
    green:  'text-green-600',
    orange: 'text-orange-500',
    red:    'text-red-600',
    purple: 'text-purple-600',
  }
  return (
    <div className="card">
      <p className="text-xs text-gray-400 mb-1 uppercase tracking-wide">{label}</p>
      <p className={`text-xl font-bold ${colors[color]}`}>{value}</p>
      {sub && <p className="text-xs text-gray-400 mt-1">{sub}</p>}
    </div>
  )
}

// Couleurs par décision
const DEC_COLORS = {
  'APPROVE':                '#10b981',
  'MANUAL_REVIEW':          '#f59e0b',
  'APPROVE_WITH_CONDITIONS':'#3b82f6',
  'REJECT':                 '#ef4444',
}

export default function DashboardPage() {
  const { user }    = useAuth()
  const [exec,  setExec]  = useState({})
  const [prof,  setProf]  = useState([])
  const [decs,  setDecs]  = useState([])
  const [ifrs,  setIfrs]  = useState([])
  const [loading, setLd]  = useState(true)

  useEffect(() => {
    Promise.all([
      dashboardAPI.executive(),
      dashboardAPI.profitability(),
      dashboardAPI.decisions(),
      dashboardAPI.ifrs9(),
    ]).then(([e, p, d, i]) => {
      setExec(e.data?.kpis || e.data || {})
      setProf(p.data || [])
      setDecs(d.data || [])
      setIfrs(i.data || [])
    }).catch(console.error)
    .finally(() => setLd(false))
  }, [])

  // RAROC pondéré depuis mv_profitability (pas AVG simple de la vue executive)
  const rarocRetail = prof.find(p => p.segment === 'RETAIL')?.raroc_moyen
  const rarocCorp   = prof.find(p => p.segment === 'CORPORATE')?.raroc_moyen
  const evaTotal    = prof.reduce((s, p) => s + (Number(p.eva_total_xof) || 0), 0)
  const pctHurdle   = prof.length > 0
    ? prof.reduce((s, p) => s + (Number(p.pct_above_hurdle) || 0), 0) / prof.length
    : null

  // Distribution des décisions — grouper par décision (tous segments)
  const decByDecision = decs.reduce((acc, d) => {
    const key = d.decision
    if (!acc[key]) acc[key] = { decision: key, n: 0 }
    acc[key].n += Number(d.n_decisions) || 0
    return acc
  }, {})
  const decChartData = Object.values(decByDecision)
    .sort((a, b) => b.n - a.n)
    .map(d => ({
      name:  d.decision?.replace(/_/g, ' '),
      value: d.n,
      key:   d.decision,
    }))
  const totalDec = decChartData.reduce((s, d) => s + d.value, 0)

  // IFRS 9 — par stage (tous segments)
  const stageData = [1, 2, 3].map(s => {
    const rows = ifrs.filter(r => r.stage === s)
    const n = rows.reduce((sum, r) => sum + (Number(r.n_accounts) || 0), 0)
    const ecl = rows.reduce((sum, r) => sum + (Number(r.ecl_total_xof) || 0), 0)
    return { stage: `Stage ${s}`, n, ecl, pct: totalDec > 0 ? null : null }
  })
  const totalAccounts = stageData.reduce((s, d) => s + d.n, 0)

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Executive Dashboard</h1>
        <p className="text-gray-500 text-sm mt-1">
          Bienvenue, {user?.full_name || user?.username} — {user?.role_name?.replace(/_/g, ' ')}
        </p>
      </div>

      {/* KPIs Risque */}
      <div>
        <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">
          Risque de crédit
        </h2>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <KpiCard
            label="ECL Total"
            value={fmtXof(exec.ecl_total_xof)}
            sub={`Coverage : ${exec.ead_total_xof ? ((exec.ecl_total_xof/exec.ead_total_xof)*100).toFixed(2)+'%' : '—'}`}
            color="orange"
          />
          <KpiCard
            label="EAD Total"
            value={fmtXof(exec.ead_total_xof)}
            sub="Exposition totale"
            color="blue"
          />
          <KpiCard
            label="VaR 95% Baseline"
            value={fmtMds(exec.var_95_baseline_mxof)}
            sub={`CVaR : ${fmtMds(exec.cvar_95_baseline_mxof)}`}
            color="purple"
          />
          <KpiCard
            label="% Comptes > Hurdle"
            value={exec.pct_approve != null ? `${(exec.pct_approve*100).toFixed(1)}%` : '—'}
            sub="Rentabilité suffisante"
            color={exec.pct_approve > 0.5 ? 'green' : 'orange'}
          />
        </div>
      </div>

      {/* KPIs Rentabilité */}
      <div>
        <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">
          Rentabilité
        </h2>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <KpiCard
            label="RAROC Retail"
            value={rarocRetail != null ? `${(rarocRetail*100).toFixed(2)}%` : '—'}
            sub="Hurdle : 13%"
            color={rarocRetail > 0.13 ? 'green' : 'red'}
          />
          <KpiCard
            label="RAROC Corporate"
            value={rarocCorp != null ? `${(rarocCorp*100).toFixed(2)}%` : '—'}
            sub="Hurdle : 15%"
            color={rarocCorp > 0.15 ? 'green' : 'red'}
          />
          <KpiCard
            label="EVA Totale"
            value={fmtXof(evaTotal)}
            sub="Valeur économique ajoutée"
            color={evaTotal > 0 ? 'green' : 'red'}
          />
          <KpiCard
            label="Comptes rentables"
            value={pctHurdle != null ? `${(pctHurdle*100).toFixed(1)}%` : '—'}
            sub="Au-dessus du hurdle rate"
            color={pctHurdle > 0.5 ? 'green' : 'orange'}
          />
        </div>
      </div>

      {/* Graphiques */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

        {/* Distribution décisions */}
        <div className="card">
          <h2 className="font-semibold text-gray-800 mb-1">Distribution des décisions</h2>
          <p className="text-xs text-gray-400 mb-4">
            Total : {totalDec.toLocaleString('fr-FR')} comptes
          </p>
          {decChartData.length > 0 ? (
            <>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={decChartData} margin={{ top: 5, right: 10, left: 10, bottom: 5 }}>
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip
                    formatter={(v) => [
                      `${v.toLocaleString('fr-FR')} (${((v/totalDec)*100).toFixed(1)}%)`,
                      'Comptes'
                    ]}
                  />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                    {decChartData.map((d, i) => (
                      <Cell key={i} fill={DEC_COLORS[d.key] || '#94a3b8'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              {/* Légende */}
              <div className="flex flex-wrap gap-3 mt-3">
                {decChartData.map(d => (
                  <div key={d.key} className="flex items-center gap-1.5 text-xs text-gray-600">
                    <div className="w-3 h-3 rounded-full"
                      style={{ backgroundColor: DEC_COLORS[d.key] || '#94a3b8' }} />
                    {d.name} : {((d.value/totalDec)*100).toFixed(1)}%
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="text-gray-400 text-sm">Chargement...</p>
          )}
        </div>

        {/* IFRS 9 — Distribution stages */}
        <div className="card">
          <h2 className="font-semibold text-gray-800 mb-1">Staging IFRS 9</h2>
          <p className="text-xs text-gray-400 mb-4">
            Total : {totalAccounts.toLocaleString('fr-FR')} comptes
          </p>
          <div className="space-y-3">
            {stageData.filter(s => s.n > 0).map(s => {
              const pct = totalAccounts > 0 ? (s.n / totalAccounts) * 100 : 0
              const color = s.stage === 'Stage 1' ? '#10b981'
                : s.stage === 'Stage 2' ? '#f59e0b' : '#ef4444'
              return (
                <div key={s.stage}>
                  <div className="flex justify-between text-sm mb-1">
                    <span className="font-medium text-gray-700">{s.stage}</span>
                    <span className="text-gray-500">
                      {s.n.toLocaleString('fr-FR')} comptes ({pct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                    <div className="h-full rounded-full transition-all"
                      style={{ width: `${pct}%`, backgroundColor: color }} />
                  </div>
                  <p className="text-xs text-gray-400 mt-0.5">
                    ECL : {fmtXof(s.ecl)}
                  </p>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Note Power BI */}
      <div className="bg-blue-50 border border-blue-100 rounded-xl p-4 flex items-start gap-3">
        <Database size={20} className="text-blue-500 mt-0.5 flex-shrink-0" />
        <div>
          <p className="text-sm font-medium text-blue-900">
            Dashboard analytique complet disponible dans Power BI
          </p>
          <p className="text-xs text-blue-600 mt-0.5">
            9 pages : Executive · Qualité Portefeuille · Early Warning ·
            Risque PD/LGD/EAD · IFRS 9 · Rentabilité · Stress Testing ·
            Explainability · Décision Crédit
          </p>
        </div>
      </div>
    </div>
  )
}
