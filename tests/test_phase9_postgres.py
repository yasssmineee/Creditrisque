"""
Tests Phase 9 — Intégration PostgreSQL réelle
================================================

Vérifie que la chaîne Document AI / Verification / Feature Builder / HITL /
Client Lifecycle persiste correctement dans PostgreSQL (schémas features/
risk/governance), via de vraies connexions `managed_connection()` — pas de
mocks sur la couche DB. Les appels métier (FeatureBuilder, SnapshotManager,
DocumentAIEngine, VerificationAgent) sont directs et déterministes plutôt
que dépendants du scénario de démonstration `run_phase9.py` (qui traverse
3 portes — OCR, VerificationAgent, AnomalyDetection — dont l'issue dépend
des données synthétiques régénérées à chaque Phase 2a).

Exécuter avec : pytest tests/test_phase9_postgres.py -v
Prérequis : `python run_phase2b.py` (schéma) + au moins un run Phase 2a/2c
réussi (Feature Store PostgreSQL peuplé).
"""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from data_engineering import (
    managed_connection, start_run, complete_run, latest_run_id, NoSuccessfulRunError,
    enforce_dq_gate,
    load_doc_extraction, load_verification_report, load_feature_document_snapshot,
    load_client_snapshot, upsert_hitl_ticket,
)
from data_layer.document_ai import DocumentAIEngine
from data_layer.verification_agent import VerificationAgent
from data_layer.feature_builder import FeatureBuilder
from data_layer.snapshot_manager import SnapshotManager
from data_layer.hitl_queue import HITLQueue, HITLStatus
from data_layer.client_manager import ClientLifecycleManager, ClientLifecycleState

DOCS = PROJECT_ROOT / "data" / "documents" / "samples"


@pytest.fixture(scope="module")
def run_id():
    """Un run Postgres dédié aux tests, marqué success en fin de session.

    Tag `phase9_test` (pas `phase9`) : ce run ne représente pas une
    exécution complète de run_phase9.py (pas de batch scoring), il ne doit
    donc jamais être retourné par `latest_run_id(conn, "phase9")` — sinon
    il "empoisonnerait" ce pointeur pour tout code (tests inclus) qui
    s'attend à trouver le dernier run *complet* de la phase."""
    with managed_connection() as conn:
        rid = start_run(conn, "p9_test")
    yield rid
    with managed_connection() as conn:
        complete_run(conn, rid, "success", row_count=1)


@pytest.fixture(scope="module")
def conn():
    with managed_connection() as c:
        yield c


# ── Prérequis : Feature Store PostgreSQL disponible (Phase 2c) ──────────
def test_feature_store_postgres_available(conn):
    try:
        latest_run_id(conn, "phase2c")
    except NoSuccessfulRunError:
        pytest.skip("Aucun run Phase 2c réussi — exécuter run_phase1/2a/2c.py d'abord")


# ── Document AI → features.doc_extractions ───────────────────────────────
def test_doc_extraction_roundtrip(conn, run_id):
    pdf = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not pdf.exists():
        pytest.skip("PDF de démonstration absent — exécuter generate_demo_documents.py")

    result = DocumentAIEngine().process(pdf, client_id="TEST_DOC_001")
    n = load_doc_extraction(conn, run_id, result)
    assert n == 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT client_id, document_type, is_valid, run_id "
            "FROM features.doc_extractions WHERE client_id = %s ORDER BY doc_extraction_id DESC LIMIT 1",
            ("TEST_DOC_001",),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "TEST_DOC_001"
    assert row[3] == run_id


# ── VerificationAgent → features.verification_reports ────────────────────
def test_verification_report_roundtrip(conn, run_id):
    pdf = DOCS / "bulletin_salaire_CLI001234.pdf"
    if not pdf.exists():
        pytest.skip("PDF de démonstration absent")

    ocr = DocumentAIEngine().process(pdf, client_id="TEST_VERIF_001")
    report = VerificationAgent().run(client_id="TEST_VERIF_001", ocr_results=[ocr])
    n = load_verification_report(conn, run_id, report)
    assert n == 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT routing, run_id FROM features.verification_reports "
            "WHERE client_id = %s ORDER BY verification_id DESC LIMIT 1",
            ("TEST_VERIF_001",),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == report.routing.value
    assert row[1] == run_id


# ── FeatureBuilder → DQ Gate → features.feature_document_snapshots ──────
def test_feature_builder_dq_gate_and_postgres_load(conn, run_id):
    df, prov = FeatureBuilder().build(
        segment="RETAIL",
        verified_features={"revenu_mensuel_xof": 450_000},
        loan_request={"montant_xof": 5_000_000, "duree_mois": 36, "taux": 0.145},
    )
    assert len(df) == 1

    report = enforce_dq_gate(
        conn, run_id, "phase9", df, "features.feature_document_snapshots",
        key_cols=["credit_amount_xof", "annual_rate"],
        required_cols=["credit_amount_xof", "annual_rate"],
    )
    assert not report.has_critical_failure

    n = load_feature_document_snapshot(
        conn, run_id, "TEST_FB_001", "RETAIL",
        df.iloc[0].to_dict(), prov, overall_confidence=0.9,
    )
    assert n == 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT segment, run_id, features FROM features.feature_document_snapshots "
            "WHERE client_id = %s ORDER BY feature_doc_id DESC LIMIT 1",
            ("TEST_FB_001",),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "RETAIL"
    assert row[1] == run_id
    assert "credit_amount_xof" in row[2]


def test_dq_gate_blocks_empty_dataset(conn, run_id):
    import pandas as pd
    from governance import DQGateError
    empty = pd.DataFrame(columns=["credit_amount_xof", "annual_rate"])
    with pytest.raises(DQGateError):
        enforce_dq_gate(
            conn, run_id, "phase9", empty, "features.feature_document_snapshots",
            key_cols=["credit_amount_xof"], required_cols=["credit_amount_xof"],
        )


# ── SnapshotManager → risk.fact_client_snapshots ─────────────────────────
def test_client_snapshot_roundtrip(conn, run_id):
    snap = SnapshotManager().create(
        "TEST_SNAP_001", "RETAIL", {"dti": 0.35, "credit_amount_xof": 5_000_000.0},
        scores={"pd": 0.02, "ecl_xof": 12345.0}, decision="APPROVE",
    )
    n = load_client_snapshot(conn, run_id, snap)
    assert n == 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT client_id, decision, run_id FROM risk.fact_client_snapshots "
            "WHERE snapshot_id = %s", (snap.snapshot_id,),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "TEST_SNAP_001"
    assert row[1] == "APPROVE"
    assert row[2] == run_id


# ── HITLQueue → governance.hitl_tickets (submit puis resolve) ───────────
def test_hitl_ticket_submit_and_resolve_postgres(run_id):
    queue = HITLQueue(run_id=run_id)
    ticket = queue.submit(
        client_id="TEST_HITL_001", reason="test intégration Postgres",
        confidence_before=0.5, features_pending={"revenu_mensuel_xof": 300_000},
    )

    with managed_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, run_id FROM governance.hitl_tickets WHERE ticket_id = %s",
                (ticket.ticket_id,),
            )
            row = cur.fetchone()
    assert row is not None
    assert row[0] == "PENDING"
    assert row[1] == run_id

    queue.resolve(
        ticket.ticket_id, "CORRECTED", reviewer="test_reviewer",
        corrections={"revenu_mensuel_xof": 310_000}, reason="correction test",
    )

    with managed_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, reviewer FROM governance.hitl_tickets WHERE ticket_id = %s",
                (ticket.ticket_id,),
            )
            row = cur.fetchone()
    assert row[0] == "CORRECTED"
    assert row[1] == "test_reviewer"


def test_hitl_queue_without_run_id_skips_postgres():
    """Comportement par défaut (run_id=None) inchangé — aucun appel Postgres."""
    queue = HITLQueue()
    ticket = queue.submit(
        client_id="TEST_NOPG", reason="sans persistance", confidence_before=0.5,
        features_pending={},
    )
    assert ticket.status == HITLStatus.PENDING  # fonctionne toujours en mémoire seule


# ── ClientLifecycleManager → features.client_profiles / client_profile_events ──
def test_client_lifecycle_manager_postgres(conn, run_id):
    mgr = ClientLifecycleManager(run_id=run_id)
    profile = mgr.create("TEST_CLIENT_001", "RETAIL", state=ClientLifecycleState.NEW_CLIENT)
    assert profile.client_id == "TEST_CLIENT_001"

    with conn.cursor() as cur:
        cur.execute(
            "SELECT state, last_run_id FROM features.client_profiles WHERE client_id = %s",
            ("TEST_CLIENT_001",),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "NEW_CLIENT"
    assert row[1] == run_id

    mgr.transition("TEST_CLIENT_001", ClientLifecycleState.NEW_LOAN_APPLICATION)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT state FROM features.client_profiles WHERE client_id = %s",
            ("TEST_CLIENT_001",),
        )
        assert cur.fetchone()[0] == "NEW_LOAN_APPLICATION"

        cur.execute(
            "SELECT old_state, new_state FROM features.client_profile_events "
            "WHERE client_id = %s ORDER BY event_id", ("TEST_CLIENT_001",),
        )
        events = cur.fetchall()
    assert events[0] == (None, "NEW_CLIENT")  # create() : pas d'état antérieur
    assert events[-1] == ("NEW_CLIENT", "NEW_LOAN_APPLICATION")


def test_client_lifecycle_manager_reads_postgres_feature_store(conn, run_id):
    """find() doit retrouver un compte réel via features.feature_retail_snapshots
    (PostgreSQL), pas via un parquet — preuve que le Feature Store est unique."""
    from data_engineering import read_feature_retail_snapshots
    sample = read_feature_retail_snapshots(conn)
    if len(sample) == 0:
        pytest.skip("features.feature_retail_snapshots vide")
    account_id = sample["account_id"].iloc[0]

    mgr = ClientLifecycleManager(run_id=run_id)
    profile = mgr.find(account_id)
    assert profile is not None
    assert profile.state == ClientLifecycleState.EXISTING_CLIENT
    assert profile.segment == "RETAIL"


# ── Batch scoring → risk.fact_phase9_batch_scores (déjà chargé par run_phase9.py) ──
def test_batch_scores_available_for_latest_run(conn):
    try:
        rid = latest_run_id(conn, "phase9")
    except NoSuccessfulRunError:
        pytest.skip("Aucun run Phase 9 réussi — exécuter run_phase9.py d'abord")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM risk.fact_phase9_batch_scores WHERE run_id = %s", (rid,)
        )
        n = cur.fetchone()[0]
    assert n > 0


def test_pipeline_run_tracked(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM governance.pipeline_runs WHERE phase = 'phase9' AND status = 'success'"
        )
        n = cur.fetchone()[0]
    assert n >= 1
