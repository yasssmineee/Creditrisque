import { createContext, useContext, useState, useEffect } from 'react'
import { authAPI } from '../services/api'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser]       = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const token = localStorage.getItem('access_token')
    if (token) {
      authAPI.me()
        .then(({ data }) => setUser(data))
        .catch(() => localStorage.clear())
        .finally(() => setLoading(false))
    } else {
      setLoading(false)
    }
  }, [])

  const login = async (username, password) => {
    const { data } = await authAPI.login(username, password)
    localStorage.setItem('access_token',  data.access_token)
    localStorage.setItem('refresh_token', data.refresh_token)
    setUser(data.user)
    return data.user
  }

  const logout = async () => {
    const refreshToken = localStorage.getItem('refresh_token')
    if (refreshToken) {
      try { await authAPI.logout(refreshToken) } catch {}
    }
    // Vider l'historique assistant de cet utilisateur
    const username = JSON.parse(localStorage.getItem('user') || '{}')?.username
    if (username) {
      sessionStorage.removeItem(`assistant_messages_${username}`)
    } else {
      // Vider tous les historiques assistant
      Object.keys(sessionStorage)
        .filter(k => k.startsWith('assistant_messages_'))
        .forEach(k => sessionStorage.removeItem(k))
    }
    localStorage.clear()
    setUser(null)
  }

  const hasRole = (...roles) => roles.includes(user?.role_name)

  return (
    <AuthContext.Provider value={{ user, loading, login, logout, hasRole }}>
      {children}
    </AuthContext.Provider>
  )
}

export const useAuth = () => {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used within AuthProvider')
  return ctx
}
