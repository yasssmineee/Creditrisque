"""routers/scoring_router.py — Scoring temps réel via Phase 9 pipeline"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Annotated, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from pydantic import BaseModel

from ..database import get_db
from ..auth.dependencies import CurrentUser, require_analyst_or_above
from ..config import settings

router = APIRouter(prefix="/api/scoring", tags=["Scoring"])

# Ajouter le src au path pour accéder aux engines
sys.path.insert(0, str(settings.PIPELINE_ROOT / "src"))


class ScoringRequest(BaseModel):
    account_id:         Optional[str]  = None   # None = nouveau client
    segment:            str            = "RETAIL"
    credit_amount_xof:  float
    duration_months:    int
    annual_rate:        Optional[float] = None
    type_garantie:      str            = "caution"
    ratio_couverture:   float          = 0.8
    loan_type:          str            = "loan_conso"
    # Retail
    revenu_mensuel_xof: Optional[float] = None
    dti:                Optional[float] = None
    stabilite_profil:   Optional[str]   = None
    profession:         Optional[str]   = None
    # Corporate
    chiffre_affaires_xof:  Optional[float] = None
    ebit_xof:              Optional[float] = None
    total_actif_xof:       Optional[float] = None
    capitaux_propres_xof:  Optional[float] = None


class ScoringResponse(BaseModel):
    account_id:     str
    segment:        str
    pd:             float
    lgd:            float
    ead_xof:        float
    ecl_xof:        float
    raroc:          float
    taux_suggere:   float
    stage:          int
    decision:       str
    decision_label: str
    conditions:     list[str]
    explanation:    str
    shap_factors:   list[dict]
    disclaimer:     str


@router.post("/score", response_model=ScoringResponse)
def score_client(
    request:      ScoringRequest,
    current_user: Annotated[object, Depends(require_analyst_or_above)],
    db:           Annotated[Session, Depends(get_db)],
):
    """Score un client individuel en temps réel via les engines Phase 3-8."""
    try:
        from data_layer.pipeline_connector import PipelineConnector
        from data_layer.feature_builder import FeatureBuilder
        import pandas as pd
        import numpy as np

        connector    = PipelineConnector.load_engines()
        feat_builder = FeatureBuilder()

        # Construire les features depuis la request
        base_features = {}
        doc_features  = {}
        loan_request  = {
            "montant_xof": request.credit_amount_xof,
            "duree_mois":  request.duration_months,
            "taux":        request.annual_rate or 0.145,
        }

        if request.revenu_mensuel_xof:
            doc_features["revenu_mensuel_xof"] = request.revenu_mensuel_xof
        if request.chiffre_affaires_xof:
            doc_features["chiffre_affaires_xof"] = request.chiffre_affaires_xof
        if request.ebit_xof and request.total_actif_xof:
            doc_features["ebit_ta"] = request.ebit_xof / request.total_actif_xof
        if request.total_actif_xof and request.capitaux_propres_xof:
            doc_features["bve_tl"] = request.capitaux_propres_xof / request.total_actif_xof

        # Récupérer l'historique si client existant
        if request.account_id:
            from data_layer.client_manager import ClientLifecycleManager
            mgr     = ClientLifecycleManager()
            profile = mgr.find(request.account_id)
            if profile:
                base_features = profile.base_features

        features_df, _ = feat_builder.build(
            segment           = request.segment,
            base_features     = base_features,
            verified_features = doc_features,
            loan_request      = loan_request,
        )

        result = connector.score_online(
            client_id   = request.account_id or "NEW_CLIENT",
            segment     = request.segment,
            features_df = features_df,
            annual_rate = request.annual_rate or 0.145,
        )

        s = result["scores"]
        d = result["decision"]

        # Stage IFRS 9 simplifié
        stage = 1 if s["pd"] < 0.03 else (2 if s["pd"] < 0.15 else 3)

        return ScoringResponse(
            account_id     = request.account_id or "NEW_CLIENT",
            segment        = request.segment,
            pd             = s["pd"],
            lgd            = s["lgd"],
            ead_xof        = s["ead_xof"],
            ecl_xof        = s["ecl_xof"],
            raroc          = s["raroc"],
            taux_suggere   = s["taux_suggere"],
            stage          = stage,
            decision       = d["decision"],
            decision_label = d["label"],
            conditions     = d.get("conditions", []),
            explanation    = d.get("explanation", ""),
            shap_factors   = result.get("shap_top_factors", []),
            disclaimer     = "Décision générée par le moteur de risque. Validation humaine requise selon la politique de délégation.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur scoring : {str(e)}")


@router.post("/score-with-document")
async def score_with_document(
    current_user:      Annotated[object, Depends(require_analyst_or_above)],
    db:                Annotated[Session, Depends(get_db)],
    account_id:        Optional[str]   = Form(None),
    segment:           str             = Form("RETAIL"),
    credit_amount_xof: float           = Form(...),
    duration_months:   int             = Form(...),
    type_garantie:     str             = Form("caution"),
    ratio_couverture:  float           = Form(0.8),
    document:          UploadFile      = File(...),
):
    """Score avec traitement OCR d'un document client."""
    import tempfile, os
    try:
        # Sauvegarder le document temporairement
        suffix = Path(document.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await document.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            from data_layer.document_ai import DocumentAIEngine
            from data_layer.verification_agent import VerificationAgent, VerificationRouting
            from data_layer.feature_builder import FeatureBuilder
            from data_layer.pipeline_connector import PipelineConnector

            doc_ai  = DocumentAIEngine()
            verif   = VerificationAgent()
            builder = FeatureBuilder()
            conn    = PipelineConnector.load_engines()

            # OCR + Extraction
            ocr_result = doc_ai.process(tmp_path, client_id=account_id)
            if not ocr_result.is_valid:
                return {
                    "status": "DOCUMENT_INVALID",
                    "errors": ocr_result.validation_errors,
                    "document_type": ocr_result.document_type,
                }

            # Verification
            verif_report = verif.run(account_id or "NEW", [ocr_result])
            if verif_report.routing == VerificationRouting.MANUAL_REVIEW:
                return {
                    "status": "MANUAL_REVIEW_REQUIRED",
                    "issues": [i.description for i in verif_report.issues],
                    "confidence": verif_report.overall_confidence,
                }

            # Build features + score
            features_df, prov = builder.build(
                segment           = segment,
                verified_features = verif_report.verified_features,
                loan_request      = {
                    "montant_xof": credit_amount_xof,
                    "duree_mois":  duration_months,
                },
            )
            result = conn.score_online(
                account_id or "NEW", segment, features_df
            )
            s = result["scores"]
            d = result["decision"]

            return {
                "status":           "SCORED",
                "document_type":    ocr_result.document_type,
                "ocr_confidence":   ocr_result.ocr_confidence,
                "extracted_fields": list(ocr_result.fields.keys()),
                "verified_features": list(verif_report.verified_features.keys()),
                "scores":  s,
                "decision": d,
                "provenance": [
                    {"feature": p.name, "source": p.source, "confidence": p.confidence}
                    for p in prov[:5]
                ],
            }

        finally:
            os.unlink(tmp_path)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur traitement document : {str(e)}")
