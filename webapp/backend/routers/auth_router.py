"""routers/auth_router.py — Endpoints Auth (login, refresh, logout, me)"""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..repositories.user_repository import UserRepository
from ..auth.jwt_handler import (
    verify_password, create_access_token,
    create_refresh_token,
)
from ..auth.dependencies import get_current_user, CurrentUser
from ..schemas.user import UserLogin, TokenResponse, RefreshRequest, UserOut
from ..config import settings

router = APIRouter(prefix="/api/auth", tags=["Auth"])


@router.post("/login", response_model=TokenResponse)
def login(
    credentials: UserLogin,
    db: Annotated[Session, Depends(get_db)],
):
    repo = UserRepository(db)
    user = repo.get_by_username(credentials.username)

    if not user or not verify_password(credentials.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiants incorrects",
        )
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Compte désactivé",
        )

    access_token  = create_access_token({"sub": str(user["user_id"]), "role": user["role_name"]})
    raw_refresh, refresh_hash = create_refresh_token()

    expires_at = datetime.now(timezone.utc) + timedelta(days=settings.JWT_REFRESH_EXPIRE_DAYS)
    repo.save_refresh_token(user["user_id"], refresh_hash, expires_at)
    repo.update_last_login(user["user_id"])

    user_out = UserOut(
        user_id   = user["user_id"],
        username  = user["username"],
        email     = user["email"],
        full_name = user.get("full_name"),
        role_name = user["role_name"],
        is_active = user["is_active"],
        last_login= user.get("last_login"),
    )
    return TokenResponse(
        access_token  = access_token,
        refresh_token = raw_refresh,
        user          = user_out,
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(
    body: RefreshRequest,
    db:   Annotated[Session, Depends(get_db)],
):
    repo       = UserRepository(db)
    token_data = repo.get_refresh_token(body.refresh_token)

    if not token_data:
        raise HTTPException(status_code=401, detail="Refresh token invalide")
    if token_data["revoked"]:
        raise HTTPException(status_code=401, detail="Refresh token révoqué")
    if datetime.now(timezone.utc) > token_data["expires_at"].replace(tzinfo=timezone.utc):
        raise HTTPException(status_code=401, detail="Refresh token expiré")
    if not token_data["is_active"]:
        raise HTTPException(status_code=403, detail="Compte désactivé")

    # Rotation : révoquer l'ancien, créer un nouveau
    repo.revoke_refresh_token(body.refresh_token)
    access_token = create_access_token({
        "sub": str(token_data["user_id"]),
        "role": token_data["role_name"],
    })
    raw_refresh, refresh_hash = create_refresh_token()
    expires_at = datetime.now(timezone.utc) + timedelta(days=settings.JWT_REFRESH_EXPIRE_DAYS)
    repo.save_refresh_token(token_data["user_id"], refresh_hash, expires_at)

    user = repo.get_by_id(token_data["user_id"])
    return TokenResponse(
        access_token  = access_token,
        refresh_token = raw_refresh,
        user          = user,
    )


@router.post("/logout")
def logout(
    body: RefreshRequest,
    db:   Annotated[Session, Depends(get_db)],
):
    UserRepository(db).revoke_refresh_token(body.refresh_token)
    return {"message": "Déconnexion réussie"}


@router.get("/me", response_model=UserOut)
def me(current_user: CurrentUser):
    return current_user
