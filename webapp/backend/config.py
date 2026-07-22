"""
config.py — Configuration centralisée Phase 11
"""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(ROOT / ".env", encoding="utf-8")


class Settings:
    # PostgreSQL — variables alignées sur le .env du projet
    POSTGRES_HOST:     str = os.getenv("DB_HOST", "localhost")
    POSTGRES_PORT:     int = int(os.getenv("DB_PORT", "5432"))
    POSTGRES_DB:       str = os.getenv("DB_NAME", "credit_risk_db")
    POSTGRES_USER:     str = os.getenv("DB_USER", "postgres")
    POSTGRES_PASSWORD: str = os.getenv("DB_PASSWORD", "")

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # JWT
    JWT_SECRET_KEY:          str = os.getenv("JWT_SECRET_KEY", "change-me-in-production-min-32-chars")
    JWT_ALGORITHM:           str = "HS256"
    JWT_ACCESS_EXPIRE_MIN:   int = int(os.getenv("JWT_ACCESS_EXPIRE_MIN", "60"))
    JWT_REFRESH_EXPIRE_DAYS: int = int(os.getenv("JWT_REFRESH_EXPIRE_DAYS", "7"))

    # App
    APP_NAME:     str  = "Credit Risk Platform UEMOA"
    APP_VERSION:  str  = "1.0.0"
    DEBUG:        bool = os.getenv("DEBUG", "false").lower() == "true"
    FRONTEND_URL: str  = os.getenv("FRONTEND_URL", "http://localhost:5173")

    # Pipeline
    PIPELINE_ROOT: Path = ROOT


settings = Settings()