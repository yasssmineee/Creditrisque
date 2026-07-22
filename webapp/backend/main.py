"""
main.py — FastAPI Credit Risk Platform UEMOA
=============================================

Lancement :
  uvicorn webapp.backend.main:app --reload --port 8000

Swagger UI :
  http://localhost:8000/docs
"""
from __future__ import annotations
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import run_sql_file
from .routers.auth_router import router as auth_router
from .routers.dashboard_router import router as dashboard_router
from .routers.client_router import router as client_router
from .routers.scoring_router import router as scoring_router
from .routers.assistant_router import router as assistant_router
from .routers.batch_router import batch_router, hitl_router
from .routers.admin_router import router as admin_router

app = FastAPI(
    title       = settings.APP_NAME,
    version     = settings.APP_VERSION,
    description = "Plateforme bancaire de gestion du risque de crédit — UEMOA",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ── CORS pour React (Vite dev server) ─────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = [settings.FRONTEND_URL, "http://localhost:5173", "http://localhost:3000"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Routers ───────────────────────────────────────────────────
app.include_router(auth_router)
app.include_router(dashboard_router)
app.include_router(client_router)
app.include_router(scoring_router)
app.include_router(assistant_router)
app.include_router(batch_router)
app.include_router(hitl_router)
app.include_router(admin_router)


# ── Bootstrap au démarrage ────────────────────────────────────
@app.on_event("startup")
def startup():
    """Crée le schéma auth si non existant."""
    sql_path = Path(__file__).parent / "schema_auth.sql"
    if sql_path.exists():
        try:
            run_sql_file(str(sql_path))
            print("✅ Schéma auth initialisé")
        except Exception as e:
            print(f"⚠️  Schéma auth déjà existant ou erreur : {e}")


@app.get("/")
def root():
    return {
        "app":     settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs":    "/docs",
        "status":  "running",
    }


@app.get("/health")
def health():
    return {"status": "ok"}
