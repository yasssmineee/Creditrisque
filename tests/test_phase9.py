"""Tests Phase 9 — Client Intelligence & Data Integration Layer"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from data_layer.client_manager import ClientLifecycleManager, ClientLifecycleState
from data_layer.document_ai import DocumentAIEngine, DocumentClassifier, DOC_BULLETIN_SALAIRE, DOC_RELEVE_BANCAIRE, DOC_BILAN_CORPORATE, DOC_UNKNOWN
from data_layer.verification_agent import (
    VerificationAgent, VerificationRouting, DataReliability,
    AgentObservation, AgentReasoning, AgentAction
)
from data_layer.anomaly_detection import AnomalyDetectionEngine, BusinessRulesDetector
from data_layer.feature_builder import FeatureBuilder
from data_layer.snapshot_manager import SnapshotManager
from data_layer.external_providers import ExternalDataLayer, SimulatedCreditBureauProvider

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
DOCS   = ROOT / "data" / "documents" / "samples"

@pytest.fixture(scope="module")
def retail_fs(): return pd.read_parquet(PROC / "feature_retail_snapshots.parquet")
@pytest.fixture(scope="module")
def corp_fs():   return pd.read_parquet(PROC / "feature_corporate_snapshots.parquet")

# ── Feature Store Global ────────────────────────────────────────
def test_retail_fs_has_new_features(retail_fs):
    for feat in ["revenu_mensuel_xof", "stabilite_profil", "garantie_type_score"]:
        assert feat in retail_fs.columns, f"Feature manquante : {feat}"

def test_revenu_mensuel_positive(retail_fs):
    assert (retail_fs["revenu_mensuel_xof"] > 0).all()

def test_stabilite_profil_encoded(retail_fs):
    assert retail_fs["stabilite_profil"].dtype in [float, int, np.float64]
    assert retail_fs["stabilite_profil"].between(0, 3).all()

def test_corp_fs_has_doc_features(corp_fs):
    for feat in ["z_score", "ebit_ta", "s_ta", "bve_tl", "wc_ta", "re_ta"]:
        assert feat in corp_fs.columns

# ── ClientLifecycleManager ─────────────────────────────────────
def test_client_existing(retail_fs):
    mgr = ClientLifecycleManager()
    cid = retail_fs["account_id"].iloc[0]
    p   = mgr.find(cid)
    assert p is not None
    assert p.state == ClientLifecycleState.EXISTING_CLIENT

def test_client_not_found():
    mgr = ClientLifecycleManager()
    assert mgr.find("NONEXISTENT_XYZ") is None

def test_client_create():
    mgr = ClientLifecycleManager()
    p   = mgr.create("TEST_LC_001", "RETAIL")
    assert p.state == ClientLifecycleState.NEW_CLIENT

def test_client_transition():
    mgr = ClientLifecycleManager()
    mgr.create("TEST_TRANS", "RETAIL")
    p   = mgr.transition("TEST_TRANS", ClientLifecycleState.NEW_LOAN_APPLICATION)
    assert p.state == ClientLifecycleState.NEW_LOAN_APPLICATION

# ── DocumentAI — Classification ────────────────────────────────
def test_classify_bulletin():
    clf  = DocumentClassifier()
    text = "Bulletin de paie — Salaire net à payer : 382 500 XOF — CNPS — IGR — Période Juin 2026"
    t, c = clf.classify(text)
    assert t == DOC_BULLETIN_SALAIRE

def test_classify_releve():
    clf  = DocumentClassifier()
    text = "Relevé de compte — Solde final : 1 250 000 XOF — IBAN CI93 — Débit Crédit Virement"
    t, _ = clf.classify(text)
    assert t == DOC_RELEVE_BANCAIRE

def test_classify_bilan():
    clf  = DocumentClassifier()
    text = "Bilan financier — Chiffre d affaires — EBIT — Total actif — Capitaux propres exercice 2025"
    t, _ = clf.classify(text)
    assert t == DOC_BILAN_CORPORATE

def test_classify_unknown():
    clf  = DocumentClassifier()
    t, _ = clf.classify("Hello world random text")
    assert t == DOC_UNKNOWN

# ── DocumentAI — OCR sur PDFs ─────────────────────────────────
def test_ocr_bulletin(tmp_path):
    engine = DocumentAIEngine()
    path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    r = engine.process(path, client_id="CLI001234")
    assert r.document_type == DOC_BULLETIN_SALAIRE
    assert r.ocr_confidence > 0.5

def test_ocr_bilan(tmp_path):
    engine = DocumentAIEngine()
    path   = DOCS / "bilan_CORP000234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    r = engine.process(path)
    assert r.document_type == DOC_BILAN_CORPORATE

def test_ocr_missing_file():
    engine = DocumentAIEngine()
    r = engine.process("/nonexistent/file.pdf")
    assert not r.is_valid
    assert len(r.validation_errors) > 0

# ── Verification Agent — vrai cycle agentique ─────────────────

def test_agent_cycle_observe():
    """L'agent observe correctement le dossier."""
    agent  = VerificationAgent()
    doc_ai = DocumentAIEngine()
    path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    result = doc_ai.process(path, client_id="TEST_OBS")
    obs    = agent._observe([result], {})
    assert obs.n_documents == 1
    assert "BULLETIN_SALAIRE" in obs.document_types
    assert len(obs.ocr_confidences) == 1

def test_agent_cycle_reason():
    """L'agent raisonne sur les problèmes du dossier."""
    agent  = VerificationAgent()
    doc_ai = DocumentAIEngine()
    path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    result  = doc_ai.process(path)
    obs     = agent._observe([result], {"revenu_mensuel_xof": 300_000})
    reasoning = agent._reason(obs, [result])
    assert isinstance(reasoning.completeness_ok, bool)
    assert isinstance(reasoning.history_ok, bool)

def test_agent_cycle_decide_auto():
    """L'agent décide AUTO si tout est correct."""
    agent = VerificationAgent()
    obs   = AgentObservation(
        n_documents=1, document_types=["BULLETIN_SALAIRE"],
        ocr_confidences=[0.98], extracted_fields={},
        client_history={}, has_history=False,
    )
    reasoning = AgentReasoning(
        completeness_ok=True, completeness_issues=[],
        identity_ok=True, identity_issues=[],
        cross_doc_ok=True, cross_doc_issues=[],
        history_ok=True, history_issues=[],
        ocr_ok=True, ocr_issues=[],
    )
    actions, routing, conf = agent._decide(obs, reasoning)
    assert routing == VerificationRouting.AUTO
    assert any(a.action_type == "ACCEPT" for a in actions)
    assert conf > 0.75

def test_agent_cycle_decide_hitl():
    """L'agent décide MANUAL_REVIEW si OCR faible."""
    agent = VerificationAgent()
    obs   = AgentObservation(
        n_documents=1, document_types=["BULLETIN_SALAIRE"],
        ocr_confidences=[0.40], extracted_fields={},
        client_history={}, has_history=False,
    )
    reasoning = AgentReasoning(
        completeness_ok=True, completeness_issues=[],
        identity_ok=True, identity_issues=[],
        cross_doc_ok=True, cross_doc_issues=[],
        history_ok=True, history_issues=[],
        ocr_ok=False, ocr_issues=["Confiance OCR faible : 40.0%"],
    )
    actions, routing, conf = agent._decide(obs, reasoning)
    assert routing == VerificationRouting.MANUAL_REVIEW
    assert any(a.action_type == "SEND_HITL" for a in actions)

def test_agent_full_run():
    """Cycle complet Observe → Raisonne → Décide → Agit."""
    agent  = VerificationAgent()
    doc_ai = DocumentAIEngine()
    path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    result = doc_ai.process(path, client_id="TEST_FULL")
    report = agent.run("TEST_FULL", [result])
    assert hasattr(report, "observation")
    assert hasattr(report, "reasoning")
    assert hasattr(report, "actions")
    assert report.routing in (VerificationRouting.AUTO, VerificationRouting.MANUAL_REVIEW)
    assert len(report.actions) > 0

def test_agent_hitl_auto_triggered():
    """HITL déclenché automatiquement si confiance < seuil."""
    agent  = VerificationAgent()
    doc_ai = DocumentAIEngine()
    path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not path.exists():
        pytest.skip("PDF absent")
    result = doc_ai.process(path)
    # Simuler incohérence historique forte
    result.risk_features["revenu_mensuel_xof"] = 10_000_000
    report = agent.run("TEST_HITL", [result],
                        client_history={"revenu_mensuel_xof": 300_000})
    assert report.routing == VerificationRouting.MANUAL_REVIEW
    assert report.hitl_triggered == True

def test_human_review_logged():
    agent = VerificationAgent()
    rec   = agent.log_human_review(
        client_id="CLI_TEST",
        reason="OCR faible",
        reviewer="analyste_001",
        action="APPROVED",
        corrections={"revenu_mensuel_xof": 350_000},
        confidence_before=0.62,
    )
    assert rec.action == "APPROVED"
    assert rec.review_id is not None
    reviews = agent.get_reviews("CLI_TEST")
    assert any(r.get("review_id") == rec.review_id for r in reviews)

def test_hitl_audit_trail_logged():
    """HITL doit laisser une trace dans l'AuditTrail."""
    agent  = VerificationAgent()
    agent._log_hitl_trigger("CLI_AUDIT_TEST", "test", 0.55)
    log_path = ROOT / "logs" / "human_reviews.jsonl"
    assert log_path.exists()
    lines = log_path.read_text().splitlines()
    assert len(lines) > 0

# ── Anomaly Detection ──────────────────────────────────────────
def test_business_rules_income():
    det = BusinessRulesDetector()
    s   = det.check({"revenu_mensuel_xof": 10_000_000}, {"revenu_mensuel_xof": 300_000})
    assert any(sig.signal_type == "INCOME_INCONSISTENCY" for sig in s)

def test_business_rules_ocr_conf():
    det = BusinessRulesDetector()
    s   = det.check({}, ocr_confidence=0.40)
    assert any(sig.signal_type == "OCR_LOW_CONFIDENCE" for sig in s)

def test_business_rules_clean():
    det = BusinessRulesDetector()
    s   = det.check({"revenu_mensuel_xof": 420_000}, {"revenu_mensuel_xof": 400_000}, ocr_confidence=0.95)
    assert len(s) == 0

def test_anomaly_ml_fitted(retail_fs):
    snap = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()]
    e    = AnomalyDetectionEngine("RETAIL")
    e.fit(snap)
    assert e.is_fitted_
    assert e.ml.is_fitted_

def test_anomaly_engines_saved():
    assert (MODELS / "anomaly_engine_retail.joblib").exists()
    assert (MODELS / "anomaly_engine_corporate.joblib").exists()

# ── Feature Builder ────────────────────────────────────────────
def test_feature_builder_retail():
    builder = FeatureBuilder()
    df, prov = builder.build(
        segment="RETAIL",
        loan_request={"montant_xof": 5_000_000, "duree_mois": 36, "taux": 0.145},
    )
    assert len(df) == 1
    assert not df.isnull().any().any()
    assert len(prov) > 0

def test_feature_builder_provenance():
    builder = FeatureBuilder()
    _, prov  = builder.build(
        segment="RETAIL",
        verified_features={"revenu_mensuel_xof": 450_000},
        loan_request={"montant_xof": 5_000_000, "duree_mois": 36, "taux": 0.145},
    )
    sources = {p.source for p in prov}
    assert "document" in sources or "loan_request" in sources

def test_feature_builder_dti_derived():
    builder = FeatureBuilder()
    df, prov = builder.build(
        segment="RETAIL",
        verified_features={"revenu_mensuel_xof": 500_000},
        loan_request={"montant_xof": 3_000_000, "duree_mois": 24, "taux": 0.145},
    )
    assert "dti" in df.columns
    assert df["dti"].iloc[0] > 0

def test_feature_builder_corporate():
    builder = FeatureBuilder()
    df, _ = builder.build(
        segment="CORPORATE",
        verified_features={"ebit_xof": 342_000_000, "total_actif_xof": 4_200_000_000},
        loan_request={"montant_xof": 100_000_000, "duree_mois": 60, "taux": 0.11},
    )
    assert "ebit_ta" in df.columns
    assert df["ebit_ta"].iloc[0] > 0

# ── Snapshot Manager ───────────────────────────────────────────
def test_snapshot_create():
    mgr  = SnapshotManager()
    snap = mgr.create("SNAP_TEST", "RETAIL", {"dti": 0.35}, {"pd": 0.02})
    assert snap.features["dti"] == 0.35
    assert snap.feature_version == "v2.0_global"

def test_snapshot_never_overwrite():
    mgr = SnapshotManager()
    mgr.create("SNAP_HIST", "RETAIL", {"dti": 0.35})
    mgr.create("SNAP_HIST", "RETAIL", {"dti": 0.28})
    history = mgr.get_history("SNAP_HIST")
    assert len(history) >= 2

def test_snapshot_latest():
    mgr = SnapshotManager()
    mgr.create("SNAP_LATEST", "RETAIL", {"dti": 0.40})
    mgr.create("SNAP_LATEST", "RETAIL", {"dti": 0.32})
    latest = mgr.get_latest("SNAP_LATEST")
    assert latest is not None

# ── External Providers ─────────────────────────────────────────
def test_credit_bureau():
    cb  = SimulatedCreditBureauProvider()
    res = cb.get_score("CLI001234")
    assert 300 <= res.score <= 850

def test_external_layer():
    layer = ExternalDataLayer()
    data  = layer.get_all("CLI001234")
    for key in ["credit_bureau_score", "macro_inflation", "watchlist_flagged"]:
        assert key in data

# ── Outputs Phase 9 ────────────────────────────────────────────
def test_batch_results():
    df = pd.read_parquet(PROC / "phase9_batch_results.parquet")
    assert len(df) > 0
    for col in ["account_id", "segment", "pd_cal", "lgd", "ead_xof", "ecl_xof"]:
        assert col in df.columns

def test_phase9_summary():
    s = json.loads((ROOT / "logs" / "phase9_summary.json").read_text())
    assert "phase" in s
    assert "flux" in s or "feature_store_global" in s
    assert "n_batch" in s


# ── PipelineGateway + HITLQueue ────────────────────────────────

from data_layer.hitl_queue import HITLQueue, PipelineGateway, PipelineStatus, HITLStatus

def test_gateway_auto_approved():
    """AUTO → FeatureBuilder autorisé directement."""
    from data_layer.verification_agent import VerificationRouting
    from unittest.mock import MagicMock

    verif_report = MagicMock()
    verif_report.routing = VerificationRouting.AUTO
    verif_report.verified_features = {"revenu_mensuel_xof": 350_000}
    verif_report.overall_confidence = 0.92

    queue    = HITLQueue()
    gateway  = PipelineGateway(queue)
    decision = gateway.process(verif_report, "TEST_AUTO")

    assert decision.can_proceed
    assert decision.status == PipelineStatus.APPROVED
    assert decision.approved_features["revenu_mensuel_xof"] == 350_000

def test_gateway_manual_review_held():
    """MANUAL_REVIEW → pipeline HELD, FeatureBuilder bloqué."""
    from data_layer.verification_agent import VerificationRouting, AgentAction
    from unittest.mock import MagicMock

    verif_report = MagicMock()
    verif_report.routing = VerificationRouting.MANUAL_REVIEW
    verif_report.verified_features = {"revenu_mensuel_xof": 8_000_000}
    verif_report.overall_confidence = 0.40
    verif_report.actions = [
        AgentAction("SEND_HITL", "analyste", "Incohérence revenu")
    ]

    queue    = HITLQueue()
    gateway  = PipelineGateway(queue)
    decision = gateway.process(verif_report, "TEST_HELD")

    assert not decision.can_proceed
    assert decision.status == PipelineStatus.HELD
    assert decision.approved_features == {}

def test_gateway_reject():
    """REJECT → pipeline stoppé immédiatement."""
    from data_layer.verification_agent import VerificationRouting
    from unittest.mock import MagicMock

    verif_report = MagicMock()
    verif_report.routing = VerificationRouting.REJECT
    verif_report.verified_features = {}
    verif_report.overall_confidence = 0.0

    queue    = HITLQueue()
    gateway  = PipelineGateway(queue)
    decision = gateway.process(verif_report, "TEST_REJECT")

    assert not decision.can_proceed
    assert decision.status == PipelineStatus.REJECTED

def test_hitl_queue_submit_pending():
    """Un ticket soumis est PENDING — données bloquées."""
    queue  = HITLQueue()
    ticket = queue.submit("CLI_Q", "OCR faible", 0.55, {"revenu": 500_000})
    assert ticket.status == HITLStatus.PENDING

    decision = queue.get_decision(ticket.ticket_id)
    assert decision.status == PipelineStatus.HELD
    assert decision.approved_features == {}

def test_hitl_queue_resolve_approved():
    """Après APPROVED, les données sont débloquées."""
    queue  = HITLQueue()
    ticket = queue.submit("CLI_R", "test", 0.60, {"revenu": 500_000})
    queue.resolve(ticket.ticket_id, "APPROVED", "analyste_001")

    decision = queue.get_decision(ticket.ticket_id)
    assert decision.can_proceed
    assert decision.approved_features["revenu"] == 500_000

def test_hitl_queue_resolve_corrected():
    """Après CORRECTED, les corrections remplacent les valeurs originales."""
    queue  = HITLQueue()
    ticket = queue.submit("CLI_C", "test", 0.55, {"revenu": 8_000_000})
    queue.resolve(ticket.ticket_id, "CORRECTED", "analyste_001",
                  corrections={"revenu": 280_000})

    decision = queue.get_decision(ticket.ticket_id)
    assert decision.can_proceed
    assert decision.approved_features["revenu"] == 280_000  # correction appliquée

def test_hitl_queue_resolve_rejected():
    """Après REJECTED, les données restent bloquées."""
    queue  = HITLQueue()
    ticket = queue.submit("CLI_REJ", "fraude potentielle", 0.30, {"revenu": 50_000_000})
    queue.resolve(ticket.ticket_id, "REJECTED", "analyste_001",
                  reason="Document falsifié")

    decision = queue.get_decision(ticket.ticket_id)
    assert not decision.can_proceed
    assert decision.status == PipelineStatus.REJECTED
    assert decision.approved_features == {}

def test_hitl_queue_cannot_resolve_twice():
    """Un ticket déjà résolu ne peut pas être résolu à nouveau."""
    queue  = HITLQueue()
    ticket = queue.submit("CLI_DUP", "test", 0.60, {})
    queue.resolve(ticket.ticket_id, "APPROVED", "analyste_001")
    with pytest.raises(ValueError):
        queue.resolve(ticket.ticket_id, "REJECTED", "analyste_002")

def test_hitl_queue_log_exists():
    """Le log HITL doit exister après des opérations."""
    queue = HITLQueue()
    queue.submit("CLI_LOG", "test", 0.50, {"dti": 0.35})
    assert queue._log_path.exists()

def test_feature_builder_only_gets_approved(retail_fs):
    """Simuler flux complet : données rejetées ne vont pas au FeatureBuilder."""
    from data_layer.verification_agent import VerificationRouting, AgentAction
    from unittest.mock import MagicMock
    builder = FeatureBuilder()
    queue   = HITLQueue()
    gateway = PipelineGateway(queue)

    # Simuler rapport MANUAL_REVIEW avec revenu suspect
    verif_report = MagicMock()
    verif_report.routing = VerificationRouting.MANUAL_REVIEW
    verif_report.verified_features = {"revenu_mensuel_xof": 15_000_000}
    verif_report.overall_confidence = 0.35
    verif_report.actions = [AgentAction("SEND_HITL", "analyste", "Revenu suspect")]

    decision = gateway.process(verif_report, "TEST_GUARDIAN")
    assert not decision.can_proceed  # FeatureBuilder ne doit pas être appelé

    # Seulement après résolution, les données peuvent être utilisées
    queue.resolve(decision.ticket_id, "CORRECTED", "analyste_001",
                  corrections={"revenu_mensuel_xof": 350_000})
    decision_ok = queue.get_decision(decision.ticket_id)
    assert decision_ok.can_proceed
    assert decision_ok.approved_features["revenu_mensuel_xof"] == 350_000
