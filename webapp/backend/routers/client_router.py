"""routers/client_router.py — Clients endpoints"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from ..database import get_db
from ..auth.dependencies import get_current_user
from ..schemas.user import UserOut
from ..repositories.client_repository import ClientRepository

router = APIRouter(prefix="/api/clients", tags=["Clients"])


@router.get("")
def search_clients(
    q: Optional[str] = Query(None),
    segment: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ClientRepository(db).search(q or "", segment, limit, offset)


@router.get("/{account_id}")
def get_client(
    account_id: str,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    client = ClientRepository(db).get_by_id(account_id)
    if not client:
        raise HTTPException(status_code=404, detail="Client non trouvé")
    return client


@router.get("/{account_id}/shap")
def get_client_shap(
    account_id: str,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ClientRepository(db).get_shap(account_id)


@router.get("/{account_id}/dpd-history")
def get_dpd_history(
    account_id: str,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ClientRepository(db).get_dpd_history(account_id)


@router.get("/{account_id}/stress")
def get_stress_impact(
    account_id: str,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ClientRepository(db).get_stress_impact(account_id)