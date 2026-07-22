import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
})

// Injecter le token JWT dans chaque requête
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('access_token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// Refresh automatique si 401
api.interceptors.response.use(
  (res) => res,
  async (err) => {
    const original = err.config
    if (err.response?.status === 401 && !original._retry) {
      original._retry = true
      const refreshToken = localStorage.getItem('refresh_token')
      if (refreshToken) {
        try {
          const { data } = await axios.post('/api/auth/refresh', { refresh_token: refreshToken })
          localStorage.setItem('access_token', data.access_token)
          localStorage.setItem('refresh_token', data.refresh_token)
          original.headers.Authorization = `Bearer ${data.access_token}`
          return api(original)
        } catch {
          localStorage.clear()
          window.location.href = '/login'
        }
      }
    }
    return Promise.reject(err)
  }
)

// ── Auth ──────────────────────────────────────────────────────
export const authAPI = {
  login:   (username, password) => api.post('/auth/login', { username, password }),
  logout:  (refreshToken)       => api.post('/auth/logout', { refresh_token: refreshToken }),
  me:      ()                   => api.get('/auth/me'),
}

// ── Dashboard ─────────────────────────────────────────────────
export const dashboardAPI = {
  executive:     () => api.get('/dashboard/executive'),
  portfolio:     () => api.get('/dashboard/portfolio'),
  ifrs9:         () => api.get('/dashboard/ifrs9'),
  profitability: () => api.get('/dashboard/profitability'),
  decisions:     () => api.get('/dashboard/decisions'),
  shap:          (segment = 'RETAIL', topN = 10) =>
                   api.get(`/dashboard/shap?segment=${segment}&top_n=${topN}`),
}

// ── Clients ───────────────────────────────────────────────────
export const clientAPI = {
  search:     (params) => api.get('/clients', { params }),
  getById:    (id)     => api.get(`/clients/${id}`),
  getShap:    (id)     => api.get(`/clients/${id}/shap`),
  getDpd:     (id)     => api.get(`/clients/${id}/dpd-history`),
  getStress:  (id)     => api.get(`/clients/${id}/stress`),
}

// ── Scoring ───────────────────────────────────────────────────
export const scoringAPI = {
  score:              (data)         => api.post('/scoring/score', data),
  scoreWithDocument:  (formData)     =>
    api.post('/scoring/score-with-document', formData, {
      headers: { 'Content-Type': 'multipart/form-data' }
    }),
}

// ── Assistant ─────────────────────────────────────────────────
export const assistantAPI = {
  ask:          (question, sessionId) =>
    api.post('/assistant/ask', { question, session_id: sessionId }),
  resetSession: () => api.delete('/assistant/session'),
}

// ── Batch ─────────────────────────────────────────────────────
export const batchAPI = {
  listRuns:    (limit = 50) => api.get(`/batch/runs?limit=${limit}`),
  getRun:      (id)         => api.get(`/batch/runs/${id}`),
  getDqChecks: (id)         => api.get(`/batch/runs/${id}/dq-checks`),
  getModels:   ()           => api.get('/batch/models'),
  getSummary:  ()           => api.get('/batch/summary'),
}

// ── HITL ──────────────────────────────────────────────────────
export const hitlAPI = {
  listTickets: (status, limit = 20, offset = 0, segment = '', search = '') => {
    const params = new URLSearchParams({ limit, offset })
    if (status)  params.append('status', status)
    if (segment) params.append('segment', segment)
    if (search)  params.append('search', search)
    return api.get(`/hitl/tickets?${params.toString()}`)
  },
  getTicket:     (id)       => api.get(`/hitl/tickets/${id}`),
  resolveTicket: (id, body) => api.post(`/hitl/tickets/${id}/resolve`, body),
}

// ── Admin ─────────────────────────────────────────────────────
export const adminAPI = {
  listUsers:   ()           => api.get('/admin/users'),
  createUser:  (data)       => api.post('/admin/users', data),
  updateUser:  (id, data)   => api.put(`/admin/users/${id}`, data),
  listRoles:   ()           => api.get('/admin/roles'),
}

export default api
