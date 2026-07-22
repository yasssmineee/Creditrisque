import { Outlet, NavLink, useNavigate } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import {
  LayoutDashboard, Users, CreditCard, MessageSquare,
  Settings, LogOut, AlertTriangle, Activity, Shield
} from 'lucide-react'

const NAV_ITEMS = [
  { to: '/',          icon: LayoutDashboard, label: 'Dashboard',  roles: null },
  { to: '/clients',   icon: Users,           label: 'Clients',    roles: null },
  { to: '/credit/new',icon: CreditCard,      label: 'Nouveau crédit', roles: ['CREDIT_ANALYST','RELATIONSHIP_MGR','RISK_MANAGER','ADMIN'] },
  { to: '/assistant', icon: MessageSquare,   label: 'Assistant IA', roles: null },
  { to: '/hitl',      icon: AlertTriangle,   label: 'HITL',       roles: ['RISK_MANAGER','CREDIT_ANALYST','ADMIN'] },
  { to: '/batch',     icon: Activity,        label: 'Batch',      roles: ['RISK_MANAGER','ADMIN'] },
  { to: '/admin',     icon: Shield,          label: 'Admin',      roles: ['ADMIN'] },
]

const ROLE_COLORS = {
  EXECUTIVE:        'bg-purple-100 text-purple-800',
  CREDIT_ANALYST:   'bg-blue-100 text-blue-800',
  RELATIONSHIP_MGR: 'bg-green-100 text-green-800',
  RISK_MANAGER:     'bg-orange-100 text-orange-800',
  COMPLIANCE_AUDIT: 'bg-gray-100 text-gray-800',
  ADMIN:            'bg-red-100 text-red-800',
}

export default function Layout() {
  const { user, logout, hasRole } = useAuth()
  const navigate = useNavigate()

  const handleLogout = async () => {
    await logout()
    navigate('/login')
  }

  const visibleItems = NAV_ITEMS.filter(
    item => !item.roles || item.roles.some(r => r === user?.role_name)
  )

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-gray-200 flex flex-col">
        {/* Logo */}
        <div className="p-6 border-b border-gray-100">
          <h1 className="text-lg font-bold text-gray-900">Credit Risk</h1>
          <p className="text-xs text-gray-500 mt-0.5">Plateforme UEMOA</p>
        </div>

        {/* Navigation */}
        <nav className="flex-1 p-4 space-y-1">
          {visibleItems.map(({ to, icon: Icon, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900'
                }`
              }
            >
              <Icon size={18} />
              {label}
            </NavLink>
          ))}
        </nav>

        {/* User */}
        <div className="p-4 border-t border-gray-100">
          <div className="flex items-center gap-3 mb-3">
            <div className="w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-white text-sm font-bold">
              {user?.full_name?.[0] || user?.username?.[0]?.toUpperCase()}
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium text-gray-900 truncate">
                {user?.full_name || user?.username}
              </p>
              <span className={`text-xs px-1.5 py-0.5 rounded font-medium ${ROLE_COLORS[user?.role_name] || 'bg-gray-100 text-gray-600'}`}>
                {user?.role_name?.replace('_', ' ')}
              </span>
            </div>
          </div>
          <button
            onClick={handleLogout}
            className="flex items-center gap-2 w-full text-sm text-gray-500 hover:text-red-600 transition-colors px-2 py-1.5 rounded"
          >
            <LogOut size={16} />
            Déconnexion
          </button>
        </div>
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-auto">
        <Outlet />
      </main>
    </div>
  )
}
