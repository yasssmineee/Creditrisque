"""
Phase 9 loaders — Document AI / Verification / Feature Builder / HITL / Client
=================================================================================

Persistance PostgreSQL pour la chaîne Phase 9 (Documents → Feature Store
documentaire). À la différence des loaders Phases 1-8 (chargement en masse
de DataFrames), ces fonctions écrivent des enregistrements unitaires —
un document, une vérification, un ticket HITL, un événement client à la
fois — au fil de l'exécution online de `run_phase9.py`.
"""

from __future__ import annotations
import json as _json
from dataclasses import asdict, is_dataclass
import pandas as pd


def _j(v) -> str | None:
    if v is None:
        return None
    if is_dataclass(v):
        v = asdict(v)
    elif isinstance(v, list) and v and is_dataclass(v[0]):
        v = [asdict(x) for x in v]
    return _json.dumps(v, ensure_ascii=False, default=str)


def load_doc_extraction(conn, run_id: int, result) -> int:
    """Persiste un DocumentAIResult (src/data_layer/document_ai.py)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO features.doc_extractions
               (run_id, client_id, document_path, document_type, ocr_confidence,
                classification_confidence, fields, risk_features,
                validation_errors, validation_warnings, is_valid, processing_ms)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                run_id, result.client_id, result.document_path, result.document_type,
                result.ocr_confidence, result.classification_confidence,
                _j(result.fields), _j(result.risk_features),
                _j(result.validation_errors), _j(result.validation_warnings),
                result.is_valid, result.processing_ms,
            ),
        )
    return 1


def load_verification_report(conn, run_id: int, report) -> int:
    """Persiste un VerificationReport (src/data_layer/verification_agent.py)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO features.verification_reports
               (run_id, client_id, routing, overall_confidence, verified_features,
                audit_only_features, field_reliability, hitl_triggered, hitl_review_id)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                run_id, report.client_id, report.routing.value, report.overall_confidence,
                _j(report.verified_features), _j(report.audit_only_features),
                _j(report.field_reliability), report.hitl_triggered, report.hitl_review_id,
            ),
        )
    return 1


def load_feature_document_snapshot(
    conn, run_id: int, client_id: str, segment: str,
    features_row: dict, provenance: list, overall_confidence: float,
    snapshot_id: str | None = None,
) -> int:
    """Persiste la sortie de FeatureBuilder.build() — même Feature Store que
    Phase 2c (features.*), table dédiée car la clé (client réel, horodatée)
    diffère de la clé synthétique (run_id, account_id, snapshot_age)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO features.feature_document_snapshots
               (run_id, client_id, segment, snapshot_id, features, provenance, overall_confidence)
               VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (run_id, client_id, segment, snapshot_id, _j(features_row), _j(provenance), overall_confidence),
        )
    return 1


def upsert_client_profile(conn, run_id: int, profile) -> int:
    """Insère/actualise features.client_profiles (état courant, mutable) depuis
    un ClientProfile (src/data_layer/client_manager.py)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO features.client_profiles
               (client_id, state, segment, created_at, updated_at, metadata, base_features, last_run_id)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (client_id) DO UPDATE SET
                   state = EXCLUDED.state,
                   updated_at = EXCLUDED.updated_at,
                   metadata = EXCLUDED.metadata,
                   base_features = EXCLUDED.base_features,
                   last_run_id = EXCLUDED.last_run_id""",
            (
                profile.client_id, profile.state.value, profile.segment,
                profile.created_at, profile.updated_at,
                _j(profile.metadata), _j(profile.base_features), run_id,
            ),
        )
    return 1


def load_client_profile_event(conn, run_id: int, client_id: str, old_state: str | None,
                               new_state: str, metadata: dict | None = None) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO features.client_profile_events
               (run_id, client_id, old_state, new_state, metadata)
               VALUES (%s,%s,%s,%s,%s)""",
            (run_id, client_id, old_state, new_state, _j(metadata)),
        )
    return 1


def load_client_snapshot(conn, run_id: int, snap) -> int:
    """Persiste un ClientSnapshot (src/data_layer/snapshot_manager.py)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO risk.fact_client_snapshots
               (run_id, snapshot_id, client_id, segment, feature_version, model_version,
                features, scores, decision, source_documents, provenance, overall_confidence)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (run_id, snapshot_id) DO NOTHING""",
            (
                run_id, snap.snapshot_id, snap.client_id, snap.segment,
                snap.feature_version, snap.model_version,
                _j(snap.features), _j(snap.scores), snap.decision,
                _j(snap.source_documents), _j(snap.provenance), snap.overall_confidence,
            ),
        )
    return 1


def load_phase9_batch_scores(conn, run_id: int, batch: pd.DataFrame) -> int:
    import psycopg2.extras
    cols = ["account_id", "segment", "pd_cal", "lgd", "ead_xof", "ecl_xof"]
    rows = [
        (run_id, *(r[c] for c in cols))
        for _, r in batch.iterrows()
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_phase9_batch_scores
               (run_id, account_id, segment, pd_cal, lgd, ead_xof, ecl_xof)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=5000,
        )
    return len(rows)


def upsert_hitl_ticket(conn, run_id: int, ticket) -> int:
    """Insère/actualise governance.hitl_tickets depuis un HITLTicket
    (src/data_layer/hitl_queue.py) — appelé sur submit() (insert) et
    resolve() (update via ON CONFLICT)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO governance.hitl_tickets
               (ticket_id, run_id, client_id, reason, confidence_before, features_pending,
                status, created_at, resolved_at, reviewer, corrections, rejection_reason,
                source, signal_types)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (ticket_id) DO UPDATE SET
                   status = EXCLUDED.status,
                   resolved_at = EXCLUDED.resolved_at,
                   reviewer = EXCLUDED.reviewer,
                   corrections = EXCLUDED.corrections,
                   rejection_reason = EXCLUDED.rejection_reason""",
            (
                ticket.ticket_id, run_id, ticket.client_id, ticket.reason,
                ticket.confidence_before, _j(ticket.features_pending),
                ticket.status.value, ticket.created_at, ticket.resolved_at,
                ticket.reviewer, _j(ticket.corrections), ticket.rejection_reason,
                ticket.source, _j(ticket.signal_types),
            ),
        )
    return 1
