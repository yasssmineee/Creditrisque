-- ============================================================
-- schema_auth.sql — Schéma authentification Phase 11
-- ============================================================

CREATE SCHEMA IF NOT EXISTS auth;

-- Rôles bancaires
CREATE TABLE IF NOT EXISTS auth.roles (
    role_id     SERIAL PRIMARY KEY,
    role_name   VARCHAR(50) UNIQUE NOT NULL,
    description TEXT,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO auth.roles (role_name, description) VALUES
    ('EXECUTIVE',         'Direction — KPIs globaux, lecture seule'),
    ('CREDIT_ANALYST',    'Analyste crédit — dossiers complets, décisions'),
    ('RELATIONSHIP_MGR',  'Chargé clientèle — création clients, demandes'),
    ('RISK_MANAGER',      'Risk manager — portefeuille, monitoring, HITL'),
    ('COMPLIANCE_AUDIT',  'Conformité — lecture seule, audit trail'),
    ('ADMIN',             'Administrateur système')
ON CONFLICT (role_name) DO NOTHING;

-- Utilisateurs
CREATE TABLE IF NOT EXISTS auth.users (
    user_id       SERIAL PRIMARY KEY,
    username      VARCHAR(100) UNIQUE NOT NULL,
    email         VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name     VARCHAR(255),
    role_id       INTEGER NOT NULL REFERENCES auth.roles(role_id),
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    updated_at    TIMESTAMPTZ DEFAULT NOW(),
    last_login    TIMESTAMPTZ
);

-- Refresh tokens
CREATE TABLE IF NOT EXISTS auth.refresh_tokens (
    token_id    SERIAL PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES auth.users(user_id) ON DELETE CASCADE,
    token_hash  VARCHAR(255) UNIQUE NOT NULL,
    expires_at  TIMESTAMPTZ NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    revoked     BOOLEAN DEFAULT FALSE
);

-- Index
CREATE INDEX IF NOT EXISTS idx_users_username ON auth.users(username);
CREATE INDEX IF NOT EXISTS idx_users_email    ON auth.users(email);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user ON auth.refresh_tokens(user_id);

-- Utilisateurs de démonstration (mots de passe hashés avec bcrypt)
-- Mot de passe par défaut : "Password123!" pour tous
-- À changer en production
INSERT INTO auth.users (username, email, password_hash, full_name, role_id)
SELECT
    u.username, u.email, u.password_hash, u.full_name, r.role_id
FROM (VALUES
    ('admin',        'admin@bank-uemoa.com',      '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Administrateur Système',      'ADMIN'),
    ('executive',    'executive@bank-uemoa.com',  '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Directeur Général',           'EXECUTIVE'),
    ('analyst1',     'analyst1@bank-uemoa.com',   '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Koné Amadou — Analyste',      'CREDIT_ANALYST'),
    ('rm1',          'rm1@bank-uemoa.com',        '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Diallo Fatou — Chargée',      'RELATIONSHIP_MGR'),
    ('riskmanager1', 'risk@bank-uemoa.com',       '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Traoré Moussa — Risk Manager','RISK_MANAGER'),
    ('compliance1',  'compliance@bank-uemoa.com', '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TiGniYE6Nd.NumkCifRe7OcQdaFS', 'Ouédraogo Aïcha — Audit',     'COMPLIANCE_AUDIT')
) AS u(username, email, password_hash, full_name, role_name)
JOIN auth.roles r ON r.role_name = u.role_name
ON CONFLICT (username) DO NOTHING;
