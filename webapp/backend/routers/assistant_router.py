"""routers/assistant_router.py — AI Assistant endpoint"""
from __future__ import annotations
import sys
import traceback
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel

from ..database import get_db
from ..auth.dependencies import get_current_user
from ..schemas.user import UserOut

router = APIRouter(prefix="/api/assistant", tags=["Assistant"])

# Path vers src/ — calculé depuis ce fichier (webapp/backend/routers/assistant_router.py)
# parent = routers/
# parent = backend/
# parent = webapp/
# parent = credit_risk_v2/
# + src/
_SRC_PATH = Path(__file__).resolve().parent.parent.parent.parent / "src"
if str(_SRC_PATH) not in sys.path:
    sys.path.insert(0, str(_SRC_PATH))

_assistant_instance = None


def _get_assistant():
    global _assistant_instance
    if _assistant_instance is None:
        from assistant.assistant import AIRiskAssistant
        _assistant_instance = AIRiskAssistant.build()
    return _assistant_instance


class QuestionRequest(BaseModel):
    question:   str
    session_id: str | None = None


@router.post("/ask")
def ask_assistant(
    body:         QuestionRequest,
    current_user: UserOut = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    try:
        assistant = _get_assistant()
        response  = assistant.ask(body.question)
        return {
            "answer":           response.answer,
            "route":            response.route,
            "route_confidence": response.route_confidence,
            "sources":          response.sources,
            "coverage_score":   response.coverage_score,
            "overall_score":    response.overall_score,
            "engine_used":      response.engine_used,
            "session_id":       response.session_id,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur assistant : {str(e)}")


@router.delete("/session")
def reset_session(
    current_user: UserOut = Depends(get_current_user),
):
    try:
        assistant = _get_assistant()
        assistant.memory.clear()
        return {"message": "Session réinitialisée"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))