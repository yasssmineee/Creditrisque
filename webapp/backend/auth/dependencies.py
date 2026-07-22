"""
auth/dependencies.py — Dependencies FastAPI (get_current_user, require_role)
"""
from __future__ import annotations
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError
from sqlalchemy.orm import Session

from ..database import get_db
from ..repositories.user_repository import UserRepository
from ..schemas.user import UserOut
from .jwt_handler import decode_access_token

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db:    Annotated[Session, Depends(get_db)],
) -> UserOut:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Token invalide ou expiré",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload  = decode_access_token(token)
        user_id: int = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    repo = UserRepository(db)
    user = repo.get_by_id(int(user_id))
    if user is None or not user.is_active:
        raise credentials_exception
    return user


CurrentUser = Annotated[UserOut, Depends(get_current_user)]


def require_role(*roles: str):
    """Factory de dependency — vérifie que l'utilisateur a un des rôles requis."""
    def _check(current_user: CurrentUser) -> UserOut:
        if current_user.role_name not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Rôle requis : {', '.join(roles)}",
            )
        return current_user
    return _check


# Shortcuts pratiques
def require_admin(user: CurrentUser) -> UserOut:
    return require_role("ADMIN")(user)

def require_risk_or_admin(user: CurrentUser) -> UserOut:
    return require_role("RISK_MANAGER", "ADMIN")(user)

def require_analyst_or_above(user: CurrentUser) -> UserOut:
    return require_role("CREDIT_ANALYST", "RISK_MANAGER", "ADMIN")(user)
