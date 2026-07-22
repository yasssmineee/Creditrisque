"""routers/admin_router.py — Administration utilisateurs et rôles"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session
from ..database import get_db
from ..auth.dependencies import get_current_user
from ..schemas.user import UserOut, UserCreate, UserUpdate
from ..repositories.user_repository import UserRepository

router = APIRouter(prefix="/api/admin", tags=["Admin"])


def require_admin(current_user: UserOut = Depends(get_current_user)) -> UserOut:
    if current_user.role_name != "ADMIN":
        raise HTTPException(status_code=403, detail="Rôle ADMIN requis")
    return current_user


@router.get("/users", response_model=list[UserOut])
def list_users(
    current_user: UserOut = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return UserRepository(db).list_users()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(
    body: UserCreate,
    current_user: UserOut = Depends(require_admin),
    db: Session = Depends(get_db),
):
    try:
        return UserRepository(db).create(body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=409, detail="Username ou email déjà utilisé")


@router.put("/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: int,
    body: UserUpdate,
    current_user: UserOut = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = UserRepository(db).update(user_id, body)
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur non trouvé")
    return user


@router.get("/roles")
def list_roles(
    current_user: UserOut = Depends(require_admin),
    db: Session = Depends(get_db),
):
    rows = db.execute(text(
        "SELECT role_id, role_name, description FROM auth.roles ORDER BY role_id"
    )).fetchall()
    return [dict(r._mapping) for r in rows]