"""
database.py — Connexion PostgreSQL pour FastAPI (SQLAlchemy async)
"""
from __future__ import annotations
from contextlib import contextmanager
from typing import Generator

import psycopg2
import psycopg2.extras
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from .config import settings

# Engine SQLAlchemy (sync) pour FastAPI
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Dependency FastAPI — session SQLAlchemy."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_pg_conn():
    """Connexion psycopg2 pour les readers existants du pipeline."""
    conn = psycopg2.connect(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        dbname=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        cursor_factory=psycopg2.extras.RealDictCursor,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def run_sql_file(filepath: str) -> None:
    """Exécute un fichier SQL (bootstrap schéma)."""
    with open(filepath, "r", encoding="utf-8") as f:
        sql = f.read()
    with engine.connect() as conn:
        conn.execute(text(sql))
        conn.commit()
