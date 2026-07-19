"""
Connecteur PostgreSQL — Data Engineering
==========================================

Lecture des credentials depuis .env et gestion du cycle de vie
des connexions. Point d'entrée unique pour toute connexion à la base.
"""

from __future__ import annotations
import os
from pathlib import Path
from contextlib import contextmanager
import psycopg2
import psycopg2.extras


def _load_env(env_path: Path | None = None) -> dict:
    """Charge les variables depuis le fichier .env.

    Tente UTF-8 d'abord, puis latin-1/cp1252 en fallback pour les fichiers
    sauvegardes en ANSI sur Windows (caracteres accentues dans les commentaires).
    """
    if env_path is None:
        env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f".env introuvable : {env_path}")

    raw = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            raw = env_path.read_text(encoding=encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if raw is None:
        raise RuntimeError(
            f"Impossible de lire .env - encodage non reconnu : {env_path}\n"
            "Solution : sauvegarder le fichier .env en UTF-8 sans BOM."
        )

    config = {}
    for line in raw.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            config[k.strip()] = v.strip()
    return config


def get_connection_params(env_path: Path | None = None) -> dict:
    """Retourne les paramètres de connexion depuis .env."""
    cfg = _load_env(env_path)
    return {
        "host":     cfg.get("DB_HOST",     "localhost"),
        "port":     int(cfg.get("DB_PORT", "5432")),
        "dbname":   cfg.get("DB_NAME",     "credit_risk_db"),
        "user":     cfg.get("DB_USER",     "credit_risk"),
        "password": cfg.get("DB_PASSWORD", ""),
    }


def get_connection(env_path: Path | None = None):
    """Ouvre et retourne une connexion psycopg2."""
    params = get_connection_params(env_path)
    return psycopg2.connect(**params)


@contextmanager
def managed_connection(env_path: Path | None = None):
    """Context manager : connexion auto-commit et fermeture garantie."""
    conn = get_connection(env_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def test_connection(env_path: Path | None = None) -> bool:
    """Teste la connexion et retourne True si OK."""
    try:
        with managed_connection(env_path) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version()")
                version = cur.fetchone()[0]
                print(f"  PostgreSQL : {version[:50]}")
        return True
    except Exception as e:
        print(f"  Connexion échouée : {e}")
        return False
