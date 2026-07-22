"""routers/dashboard_router.py — Dashboard endpoints"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from ..database import get_db
from ..auth.dependencies import get_current_user
from ..schemas.user import UserOut
from ..repositories.dashboard_repository import DashboardRepository

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/executive")
def executive_dashboard(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    repo = DashboardRepository(db)
    return {
        "kpis":      repo.get_executive_dashboard(),
        "portfolio": repo.get_portfolio_risk(),
        "decisions": repo.get_decision_monitoring(),
        "pipeline":  repo.get_pipeline_status(),
    }


@router.get("/portfolio")
def portfolio_dashboard(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    repo = DashboardRepository(db)
    return {
        "risk":   repo.get_portfolio_risk(),
        "ifrs9":  repo.get_ifrs9_summary(),
        "stress": repo.get_stress_scenarios(),
    }


@router.get("/ifrs9")
def ifrs9_dashboard(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return DashboardRepository(db).get_ifrs9_summary()


@router.get("/profitability")
def profitability_dashboard(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return DashboardRepository(db).get_profitability()


@router.get("/decisions")
def decisions_dashboard(
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return DashboardRepository(db).get_decision_monitoring()


@router.get("/shap")
def shap_dashboard(
    segment: str = "RETAIL",
    top_n: int = 10,
    current_user: UserOut = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return DashboardRepository(db).get_shap_global(segment, top_n)