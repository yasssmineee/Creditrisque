# Phase 11 — Credit Risk Platform (FastAPI + React)

## Structure

```
webapp/
  backend/          ← FastAPI (Python)
  frontend/         ← React + Vite + TailwindCSS
```

## Démarrage

### Backend (FastAPI)

```bash
# Depuis la racine credit_risk_v2/
pip install -r webapp/backend/requirements_backend.txt

# Ajouter dans .env :
# JWT_SECRET_KEY=une-clé-secrète-minimum-32-caractères

uvicorn webapp.backend.main:app --reload --port 8000
```

Le schéma `auth` PostgreSQL est créé automatiquement au démarrage.

Swagger disponible sur : http://localhost:8000/docs

### Frontend (React)

```bash
cd webapp/frontend
npm install
npm run dev
```

Application disponible sur : http://localhost:5173

## Comptes de démonstration

Mot de passe universel : `Password123!`

| Username      | Rôle             |
|---------------|------------------|
| admin         | ADMIN            |
| executive     | EXECUTIVE        |
| analyst1      | CREDIT_ANALYST   |
| rm1           | RELATIONSHIP_MGR |
| riskmanager1  | RISK_MANAGER     |
| compliance1   | COMPLIANCE_AUDIT |

## Connexion Power BI → PostgreSQL

1. Power BI Desktop → Obtenir les données → PostgreSQL
2. Serveur : `localhost:5432`
3. Base de données : `credit_risk_db`
4. Utilisateur : `credit_risk_user`
5. Les 5 vues `reporting.mv_*` sont disponibles immédiatement

## Pages de l'application

| Page              | URL              | Rôles autorisés            |
|-------------------|------------------|----------------------------|
| Dashboard         | /                | Tous                       |
| Clients           | /clients         | Tous                       |
| Fiche client      | /clients/:id     | Tous                       |
| Nouveau crédit    | /credit/new      | ANALYST, RM, RISK, ADMIN   |
| Assistant IA      | /assistant       | Tous                       |
| HITL              | /hitl            | ANALYST, RISK, ADMIN       |
| Batch             | /batch           | RISK, ADMIN                |
| Admin             | /admin           | ADMIN                      |

## Endpoints API principaux

- `POST /api/auth/login` — connexion
- `GET  /api/dashboard/executive` — KPIs dashboard
- `GET  /api/clients?q=R0000001` — recherche clients
- `GET  /api/clients/{id}` — fiche complète
- `POST /api/scoring/score` — scoring temps réel
- `POST /api/assistant/ask` — question AI
- `GET  /api/hitl/tickets?status=PENDING` — tickets HITL
- `GET  /api/batch/runs` — historique des runs
