import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { AuthProvider, useAuth } from './context/AuthContext'

import LoginPage       from './pages/LoginPage'
import Layout          from './components/Layout'
import DashboardPage   from './pages/DashboardPage'
import ClientsPage     from './pages/ClientsPage'
import ClientDetailPage from './pages/ClientDetailPage'
import NewCreditPage   from './pages/NewCreditPage'
import AssistantPage   from './pages/AssistantPage'
import BatchPage       from './pages/BatchPage'
import HitlPage        from './pages/HitlPage'
import AdminPage       from './pages/AdminPage'

function ProtectedRoute({ children, roles }) {
  const { user, loading } = useAuth()
  if (loading) return <div className="flex items-center justify-center h-screen">Chargement...</div>
  if (!user)   return <Navigate to="/login" replace />
  if (roles && !roles.includes(user.role_name)) return <Navigate to="/" replace />
  return children
}

function AppRoutes() {
  const { user } = useAuth()
  return (
    <Routes>
      <Route path="/login" element={user ? <Navigate to="/" /> : <LoginPage />} />

      <Route path="/" element={
        <ProtectedRoute>
          <Layout />
        </ProtectedRoute>
      }>
        <Route index                  element={<DashboardPage />} />
        <Route path="clients"         element={<ClientsPage />} />
        <Route path="clients/:id"     element={<ClientDetailPage />} />
        <Route path="credit/new"      element={
          <ProtectedRoute roles={['CREDIT_ANALYST','RELATIONSHIP_MGR','RISK_MANAGER','ADMIN']}>
            <NewCreditPage />
          </ProtectedRoute>
        } />
        <Route path="assistant"       element={<AssistantPage />} />
        <Route path="batch"           element={
          <ProtectedRoute roles={['RISK_MANAGER','ADMIN']}>
            <BatchPage />
          </ProtectedRoute>
        } />
        <Route path="hitl"            element={
          <ProtectedRoute roles={['RISK_MANAGER','CREDIT_ANALYST','ADMIN']}>
            <HitlPage />
          </ProtectedRoute>
        } />
        <Route path="admin"           element={
          <ProtectedRoute roles={['ADMIN']}>
            <AdminPage />
          </ProtectedRoute>
        } />
      </Route>

      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </AuthProvider>
  )
}
