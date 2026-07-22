"""routers/batch_router.py — Batch + HITL endpoints"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel
from ..database import get_db
from ..auth.dependencies import get_current_user
from ..schemas.user import UserOut
from ..repositories.batch_repository import BatchRepository, HITLRepository

batch_router = APIRouter(prefix="/api/batch", tags=["Batch"])
hitl_router  = APIRouter(prefix="/api/hitl",  tags=["HITL"])


@batch_router.get("/runs")
def list_runs(
    limit: int = Query(50, ge=1, le=200),
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return BatchRepository(db).list_runs(limit)


@batch_router.get("/runs/{run_id}")
def get_run(
    run_id: int,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = BatchRepository(db).get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run non trouvé")
    return run


@batch_router.get("/runs/{run_id}/dq-checks")
def get_dq_checks(
    run_id: int,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return BatchRepository(db).get_dq_checks(run_id)


@batch_router.get("/models")
def list_models(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return BatchRepository(db).get_model_runs()


@batch_router.get("/summary")
def pipeline_summary(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return BatchRepository(db).get_pipeline_summary()


class ResolveTicket(BaseModel):
    decision:    str
    reason:      str = ""
    corrections: dict = {}


@hitl_router.get("/tickets")
def list_tickets(
    status: Optional[str] = Query(None),
    segment: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return HITLRepository(db).list_tickets(status, limit, offset, segment, search)


@hitl_router.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ticket = HITLRepository(db).get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket non trouvé")
    return ticket


@hitl_router.post("/tickets/{ticket_id}/resolve")
def resolve_ticket(
    ticket_id: str,
    body: ResolveTicket,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ok = HITLRepository(db).resolve_ticket(
        ticket_id   = ticket_id,
        decision    = body.decision,
        reviewer    = current_user.username,
        corrections = body.corrections,
        reason      = body.reason,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Ticket non trouvé ou déjà résolu")
    return {"message": f"Ticket {ticket_id} résolu : {body.decision}"}