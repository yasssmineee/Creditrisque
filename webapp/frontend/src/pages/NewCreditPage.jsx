import { useState } from 'react'
import { scoringAPI } from '../services/api'
import { Upload, Calculator, FileText } from 'lucide-react'

const LOAN_TYPES = ['loan_conso', 'loan_equipement', 'loan_immobilier']
const GARANTIES  = ['hypotheque', 'nantissement', 'caution', 'sans']

export default function NewCreditPage() {
  const [form, setForm] = useState({
    segment:            'RETAIL',
    credit_amount_xof:  '',
    duration_months:    '',
    annual_rate:        '',
    type_garantie:      'caution',
    ratio_couverture:   '0.8',
    loan_type:          'loan_conso',
    revenu_mensuel_xof: '',
    account_id:         '',
  })
  const [result,  setResult]  = useState(null)
  const [loading, setLoading] = useState(false)
  const [error,   setError]   = useState('')
  const [file,    setFile]    = useState(null)
  const [mode,    setMode]    = useState('form') // 'form' | 'document'

  const update = (k, v) => setForm(prev => ({ ...prev, [k]: v }))

  const handleScore = async () => {
    setLoading(true); setError(''); setResult(null)
    try {
      if (mode === 'document' && file) {
        const fd = new FormData()
        fd.append('document', file)
        fd.append('segment',            form.segment)
        fd.append('credit_amount_xof',  form.credit_amount_xof)
        fd.append('duration_months',    form.duration_months)
        fd.append('type_garantie',      form.type_garantie)
        fd.append('ratio_couverture',   form.ratio_couverture)
        if (form.account_id) fd.append('account_id', form.account_id)
        const { data } = await scoringAPI.scoreWithDocument(fd)
        setResult(data)
      } else {
        const payload = {
          ...form,
          credit_amount_xof:  Number(form.credit_amount_xof),
          duration_months:    Number(form.duration_months),
          annual_rate:        form.annual_rate ? Number(form.annual_rate) : null,
          ratio_couverture:   Number(form.ratio_couverture),
          revenu_mensuel_xof: form.revenu_mensuel_xof ? Number(form.revenu_mensuel_xof) : null,
          account_id:         form.account_id || null,
        }
        const { data } = await scoringAPI.score(payload)
        setResult(data)
      }
    } catch (e) {
      setError(e.response?.data?.detail || 'Erreur lors du scoring')
    } finally {
      setLoading(false)
    }
  }

  const decColor = result?.decision?.includes('APPROVE') ? 'border-green-300 bg-green-50'
    : result?.decision?.includes('REJECT') ? 'border-red-300 bg-red-50'
    : 'border-yellow-300 bg-yellow-50'

  return (
    <div className="p-6 max-w-4xl mx-auto">
      <h1 className="text-2xl font-bold text-gray-900 mb-6">Nouvelle Demande de Crédit</h1>

      {/* Mode toggle */}
      <div className="flex gap-2 mb-6">
        <button onClick={() => setMode('form')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
            mode === 'form' ? 'bg-blue-600 text-white' : 'bg-white border border-gray-200 text-gray-600 hover:bg-gray-50'
          }`}>
          <Calculator size={16} /> Saisie manuelle
        </button>
        <button onClick={() => setMode('document')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
            mode === 'document' ? 'bg-blue-600 text-white' : 'bg-white border border-gray-200 text-gray-600 hover:bg-gray-50'
          }`}>
          <FileText size={16} /> Upload document
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Formulaire */}
        <div className="card space-y-4">
          <h2 className="font-semibold text-gray-800">Paramètres du crédit</h2>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">ID Client (optionnel)</label>
            <input className="input" placeholder="R0000001 ou vide pour nouveau client"
              value={form.account_id} onChange={e => update('account_id', e.target.value)} />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Segment *</label>
            <select className="input" value={form.segment} onChange={e => update('segment', e.target.value)}>
              <option value="RETAIL">Retail</option>
              <option value="CORPORATE">Corporate</option>
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Montant (XOF) *</label>
            <input className="input" type="number" placeholder="5000000"
              value={form.credit_amount_xof} onChange={e => update('credit_amount_xof', e.target.value)} />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Durée (mois) *</label>
            <input className="input" type="number" placeholder="36"
              value={form.duration_months} onChange={e => update('duration_months', e.target.value)} />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Taux annuel</label>
            <input className="input" type="number" step="0.001" placeholder="0.145"
              value={form.annual_rate} onChange={e => update('annual_rate', e.target.value)} />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Type de garantie *</label>
            <select className="input" value={form.type_garantie} onChange={e => update('type_garantie', e.target.value)}>
              {GARANTIES.map(g => <option key={g} value={g}>{g}</option>)}
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Ratio couverture *</label>
            <input className="input" type="number" step="0.01" placeholder="0.80"
              value={form.ratio_couverture} onChange={e => update('ratio_couverture', e.target.value)} />
          </div>

          {form.segment === 'RETAIL' && mode === 'form' && (
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Revenu mensuel (XOF)</label>
              <input className="input" type="number" placeholder="350000"
                value={form.revenu_mensuel_xof} onChange={e => update('revenu_mensuel_xof', e.target.value)} />
            </div>
          )}

          {mode === 'document' && (
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Document client *</label>
              <label className="flex items-center gap-3 border-2 border-dashed border-gray-300 rounded-lg p-4 cursor-pointer hover:border-blue-400 transition-colors">
                <Upload size={20} className="text-gray-400" />
                <span className="text-sm text-gray-500">
                  {file ? file.name : 'Bulletin de salaire, relevé bancaire ou bilan (PDF)'}
                </span>
                <input type="file" accept=".pdf" className="hidden"
                  onChange={e => setFile(e.target.files[0])} />
              </label>
            </div>
          )}

          {error && <div className="text-red-600 text-sm bg-red-50 px-3 py-2 rounded-lg">{error}</div>}

          <button onClick={handleScore} disabled={loading || !form.credit_amount_xof || !form.duration_months}
            className="btn-primary w-full disabled:opacity-50">
            {loading ? 'Scoring en cours...' : 'Calculer le risque'}
          </button>
        </div>

        {/* Résultat */}
        {result && (
          <div className="space-y-4">
            {result.status === 'MANUAL_REVIEW_REQUIRED' ? (
              <div className="card border-2 border-yellow-300 bg-yellow-50">
                <h2 className="font-semibold text-yellow-800 mb-3">⚠️ Revue manuelle requise</h2>
                <p className="text-sm text-yellow-700 mb-2">Confiance : {(result.confidence * 100).toFixed(0)}%</p>
                {result.issues?.map((issue, i) => (
                  <p key={i} className="text-sm text-yellow-700">• {issue}</p>
                ))}
              </div>
            ) : (
              <>
                <div className={`card border-2 ${decColor}`}>
                  <h2 className="font-semibold text-gray-800 mb-4">Décision</h2>
                  <p className="text-3xl font-bold text-gray-900 mb-2">
                    {result.decision_label || result.decision || result.status}
                  </p>
                  {result.conditions?.length > 0 && (
                    <div className="mt-2">
                      <p className="text-sm font-medium text-gray-600">Conditions :</p>
                      {result.conditions.map((c, i) => (
                        <p key={i} className="text-sm text-gray-700">• {c}</p>
                      ))}
                    </div>
                  )}
                  {result.disclaimer && (
                    <p className="text-xs text-gray-400 mt-3 italic">{result.disclaimer}</p>
                  )}
                </div>

                <div className="card">
                  <h2 className="font-semibold text-gray-800 mb-4">Scores de risque</h2>
                  <div className="grid grid-cols-2 gap-3">
                    {[
                      ['PD', result.pd != null ? `${(result.pd*100).toFixed(2)}%` : '—'],
                      ['LGD', result.lgd != null ? `${(result.lgd*100).toFixed(1)}%` : '—'],
                      ['EAD', result.ead_xof != null ? `${(result.ead_xof/1000).toFixed(0)}k XOF` : '—'],
                      ['ECL', result.ecl_xof != null ? `${(result.ecl_xof/1000).toFixed(1)}k XOF` : '—'],
                      ['RAROC', result.raroc != null ? `${(result.raroc*100).toFixed(2)}%` : '—'],
                      ['Taux min', result.taux_suggere != null ? `${(result.taux_suggere*100).toFixed(2)}%` : '—'],
                      ['Stage IFRS 9', result.stage ? `Stage ${result.stage}` : '—'],
                    ].map(([label, value]) => (
                      <div key={label}>
                        <p className="text-xs text-gray-400">{label}</p>
                        <p className="font-semibold text-gray-800">{value}</p>
                      </div>
                    ))}
                  </div>
                </div>

                {result.shap_factors?.length > 0 && (
                  <div className="card">
                    <h2 className="font-semibold text-gray-800 mb-3">Top facteurs SHAP</h2>
                    {result.shap_factors.slice(0, 5).map((f, i) => (
                      <div key={i} className="flex items-center justify-between py-1.5 border-b border-gray-50">
                        <span className="text-sm text-gray-600">{f.feature || f}</span>
                        {f.shap_value != null && (
                          <span className={`text-sm font-medium ${f.shap_value > 0 ? 'text-red-600' : 'text-green-600'}`}>
                            {f.shap_value > 0 ? '+' : ''}{f.shap_value.toFixed(4)}
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {result.extracted_fields?.length > 0 && (
                  <div className="card bg-blue-50 border-blue-100">
                    <p className="text-sm font-medium text-blue-800">Document traité : {result.document_type}</p>
                    <p className="text-xs text-blue-600 mt-1">
                      Confiance OCR : {(result.ocr_confidence * 100).toFixed(0)}% ·
                      Champs extraits : {result.extracted_fields.join(', ')}
                    </p>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
