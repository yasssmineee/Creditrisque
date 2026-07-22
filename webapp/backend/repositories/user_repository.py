"""repositories/user_repository.py — Repository utilisateurs"""
from __future__ import annotations
import hashlib
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..schemas.user import UserOut, UserCreate, UserUpdate
from ..auth.jwt_handler import hash_password


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id: int) -> Optional[UserOut]:
        row = self.db.execute(text("""
            SELECT u.user_id, u.username, u.email, u.full_name,
                   r.role_name, u.is_active, u.last_login
            FROM auth.users u
            JOIN auth.roles r ON r.role_id = u.role_id
            WHERE u.user_id = :uid
        """), {"uid": user_id}).fetchone()
        return UserOut(**dict(row._mapping)) if row else None

    def get_by_username(self, username: str) -> Optional[dict]:
        """Retourne le dict complet incluant password_hash."""
        row = self.db.execute(text("""
            SELECT u.user_id, u.username, u.email, u.full_name,
                   u.password_hash, r.role_name, u.is_active, u.last_login
            FROM auth.users u
            JOIN auth.roles r ON r.role_id = u.role_id
            WHERE u.username = :uname
        """), {"uname": username}).fetchone()
        return dict(row._mapping) if row else None

    def update_last_login(self, user_id: int) -> None:
        self.db.execute(text("""
            UPDATE auth.users SET last_login = :now WHERE user_id = :uid
        """), {"now": datetime.now(timezone.utc), "uid": user_id})
        self.db.commit()

    def save_refresh_token(self, user_id: int, token_hash: str, expires_at) -> None:
        self.db.execute(text("""
            INSERT INTO auth.refresh_tokens (user_id, token_hash, expires_at)
            VALUES (:uid, :hash, :exp)
        """), {"uid": user_id, "hash": token_hash, "exp": expires_at})
        self.db.commit()

    def get_refresh_token(self, raw_token: str) -> Optional[dict]:
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        row = self.db.execute(text("""
            SELECT rt.token_id, rt.user_id, rt.expires_at, rt.revoked,
                   u.username, r.role_name, u.is_active
            FROM auth.refresh_tokens rt
            JOIN auth.users u ON u.user_id = rt.user_id
            JOIN auth.roles r ON r.role_id = u.role_id
            WHERE rt.token_hash = :hash
        """), {"hash": token_hash}).fetchone()
        return dict(row._mapping) if row else None

    def revoke_refresh_token(self, raw_token: str) -> None:
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        self.db.execute(text("""
            UPDATE auth.refresh_tokens SET revoked = TRUE
            WHERE token_hash = :hash
        """), {"hash": token_hash})
        self.db.commit()

    def list_users(self) -> list[UserOut]:
        rows = self.db.execute(text("""
            SELECT u.user_id, u.username, u.email, u.full_name,
                   r.role_name, u.is_active, u.last_login
            FROM auth.users u
            JOIN auth.roles r ON r.role_id = u.role_id
            ORDER BY u.created_at DESC
        """)).fetchall()
        return [UserOut(**dict(r._mapping)) for r in rows]

    def create(self, data: UserCreate) -> UserOut:
        role_row = self.db.execute(text("""
            SELECT role_id FROM auth.roles WHERE role_name = :rn
        """), {"rn": data.role_name}).fetchone()
        if not role_row:
            raise ValueError(f"Rôle inconnu : {data.role_name}")

        row = self.db.execute(text("""
            INSERT INTO auth.users (username, email, password_hash, full_name, role_id)
            VALUES (:u, :e, :ph, :fn, :rid)
            RETURNING user_id, username, email, full_name, is_active, last_login
        """), {
            "u":   data.username,
            "e":   data.email,
            "ph":  hash_password(data.password),
            "fn":  data.full_name,
            "rid": role_row.role_id,
        }).fetchone()
        self.db.commit()
        return UserOut(**dict(row._mapping), role_name=data.role_name)

    def update(self, user_id: int, data: UserUpdate) -> Optional[UserOut]:
        updates = {}
        if data.full_name  is not None: updates["full_name"]  = data.full_name
        if data.email      is not None: updates["email"]      = data.email
        if data.is_active  is not None: updates["is_active"]  = data.is_active
        if data.role_name  is not None:
            role_row = self.db.execute(text(
                "SELECT role_id FROM auth.roles WHERE role_name = :rn"
            ), {"rn": data.role_name}).fetchone()
            if role_row:
                updates["role_id"] = role_row.role_id

        if updates:
            set_clause = ", ".join(f"{k} = :{k}" for k in updates)
            updates["uid"] = user_id
            self.db.execute(text(
                f"UPDATE auth.users SET {set_clause}, updated_at = NOW() WHERE user_id = :uid"
            ), updates)
            self.db.commit()
        return self.get_by_id(user_id)
