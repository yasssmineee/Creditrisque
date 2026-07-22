import { useEffect, useState } from 'react'
import { adminAPI } from '../services/api'
import { UserPlus, Edit } from 'lucide-react'

const ROLE_COLORS = {
  EXECUTIVE:        'bg-purple-100 text-purple-700',
  CREDIT_ANALYST:   'bg-blue-100 text-blue-700',
  RELATIONSHIP_MGR: 'bg-green-100 text-green-700',
  RISK_MANAGER:     'bg-orange-100 text-orange-700',
  COMPLIANCE_AUDIT: 'bg-gray-100 text-gray-700',
  ADMIN:            'bg-red-100 text-red-700',
}

export default function AdminPage() {
  const [users,  setUsers]  = useState([])
  const [roles,  setRoles]  = useState([])
  const [loading,setLoading]= useState(true)
  const [modal,  setModal]  = useState(null) // null | 'create' | user object
  const [form,   setForm]   = useState({ username:'', email:'', password:'', full_name:'', role_name:'CREDIT_ANALYST' })
  const [saving, setSaving] = useState(false)
  const [error,  setError]  = useState('')

  const load = () => {
    Promise.all([adminAPI.listUsers(), adminAPI.listRoles()])
      .then(([u, r]) => { setUsers(u.data); setRoles(r.data) })
      .catch(console.error)
      .finally(() => setLoading(false))
  }

  useEffect(() => { load() }, [])

  const openCreate = () => {
    setForm({ username:'', email:'', password:'Password123!', full_name:'', role_name:'CREDIT_ANALYST' })
    setError(''); setModal('create')
  }

  const openEdit = (user) => {
    setForm({ full_name: user.full_name || '', email: user.email, role_name: user.role_name,
              is_active: user.is_active, username: user.username })
    setError(''); setModal(user)
  }

  const save = async () => {
    setSaving(true); setError('')
    try {
      if (modal === 'create') {
        await adminAPI.createUser(form)
      } else {
        await adminAPI.updateUser(modal.user_id, {
          full_name: form.full_name, email: form.email,
          role_name: form.role_name, is_active: form.is_active,
        })
      }
      setModal(null); load()
    } catch (e) {
      setError(e.response?.data?.detail || 'Erreur')
    } finally {
      setSaving(false)
    }
  }

  if (loading) return <div className="p-6 text-gray-500">Chargement...</div>

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Administration</h1>
          <p className="text-gray-500 text-sm mt-1">{users.length} utilisateurs</p>
        </div>
        <button onClick={openCreate} className="btn-primary flex items-center gap-2">
          <UserPlus size={16} /> Nouvel utilisateur
        </button>
      </div>

      <div className="card p-0 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 border-b border-gray-100">
            <tr>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Utilisateur</th>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Email</th>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Rôle</th>
              <th className="text-center px-4 py-3 font-medium text-gray-600">Statut</th>
              <th className="text-left px-4 py-3 font-medium text-gray-600">Dernière connexion</th>
              <th className="px-4 py-3"></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50">
            {users.map(u => (
              <tr key={u.user_id} className="hover:bg-gray-50">
                <td className="px-4 py-3">
                  <div className="flex items-center gap-2">
                    <div className="w-7 h-7 rounded-full bg-blue-100 text-blue-700 flex items-center justify-center text-xs font-bold">
                      {u.full_name?.[0] || u.username[0].toUpperCase()}
                    </div>
                    <div>
                      <p className="font-medium text-gray-800">{u.username}</p>
                      {u.full_name && <p className="text-xs text-gray-400">{u.full_name}</p>}
                    </div>
                  </div>
                </td>
                <td className="px-4 py-3 text-gray-500">{u.email}</td>
                <td className="px-4 py-3">
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${ROLE_COLORS[u.role_name] || 'bg-gray-100'}`}>
                    {u.role_name?.replace('_', ' ')}
                  </span>
                </td>
                <td className="px-4 py-3 text-center">
                  <span className={`text-xs px-2 py-0.5 rounded-full ${u.is_active ? 'bg-green-100 text-green-700' : 'bg-gray-100 text-gray-500'}`}>
                    {u.is_active ? 'Actif' : 'Inactif'}
                  </span>
                </td>
                <td className="px-4 py-3 text-xs text-gray-400">
                  {u.last_login ? new Date(u.last_login).toLocaleString('fr-FR') : 'Jamais'}
                </td>
                <td className="px-4 py-3">
                  <button onClick={() => openEdit(u)} className="p-1.5 hover:bg-gray-100 rounded-lg transition-colors text-gray-400 hover:text-gray-600">
                    <Edit size={15} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Modal */}
      {modal && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-md p-6">
            <h2 className="font-semibold text-gray-900 mb-4">
              {modal === 'create' ? 'Créer un utilisateur' : `Modifier ${modal.username}`}
            </h2>

            <div className="space-y-3">
              {modal === 'create' && (
                <>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Identifiant *</label>
                    <input className="input" value={form.username}
                      onChange={e => setForm(p => ({ ...p, username: e.target.value }))} />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Mot de passe *</label>
                    <input className="input" type="password" value={form.password}
                      onChange={e => setForm(p => ({ ...p, password: e.target.value }))} />
                  </div>
                </>
              )}

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Nom complet</label>
                <input className="input" value={form.full_name}
                  onChange={e => setForm(p => ({ ...p, full_name: e.target.value }))} />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Email *</label>
                <input className="input" type="email" value={form.email}
                  onChange={e => setForm(p => ({ ...p, email: e.target.value }))} />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Rôle *</label>
                <select className="input" value={form.role_name}
                  onChange={e => setForm(p => ({ ...p, role_name: e.target.value }))}>
                  {roles.map(r => <option key={r.role_name} value={r.role_name}>{r.role_name}</option>)}
                </select>
              </div>

              {modal !== 'create' && (
                <div className="flex items-center gap-2">
                  <input type="checkbox" id="is_active" checked={form.is_active}
                    onChange={e => setForm(p => ({ ...p, is_active: e.target.checked }))} />
                  <label htmlFor="is_active" className="text-sm text-gray-700">Compte actif</label>
                </div>
              )}

              {error && <p className="text-red-600 text-sm bg-red-50 px-3 py-2 rounded-lg">{error}</p>}
            </div>

            <div className="flex gap-3 mt-6">
              <button onClick={() => setModal(null)} className="btn-secondary flex-1">Annuler</button>
              <button onClick={save} disabled={saving} className="btn-primary flex-1 disabled:opacity-50">
                {saving ? 'Enregistrement...' : 'Sauvegarder'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
