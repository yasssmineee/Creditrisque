"""repositories/batch_repository.py — Batch runs + monitoring"""
from __future__ import annotations
from sqlalchemy import text
from sqlalchemy.orm import Session


class BatchRepository:
    def __init__(self, db: Session):
        self.db = db

    def _q(self, sql: str, params: dict = {}) -> list[dict]:
        try:
            rows = self.db.execute(text(sql), params).fetchall()
            return [dict(r._mapping) for r in rows]
        except Exception as e:
            print(f"[BatchRepo] SQL error : {e}")
            return []

    def _q1(self, sql: str, params: dict = {}) -> dict | None:
        try:
            row = self.db.execute(text(sql), params).fetchone()
            return dict(row._mapping) if row else None
        except Exception as e:
            print(f"[BatchRepo] SQL error : {e}")
            return None

    def list_runs(self, limit: int = 50) -> list[dict]:
        return self._q("""
            SELECT run_id, phase, status, started_at, completed_at,
                   row_count, notes,
                   EXTRACT(EPOCH FROM (completed_at - started_at)) AS duration_sec
            FROM governance.pipeline_runs
            ORDER BY run_id DESC
            LIMIT :limit
        """, {"limit": limit})

    def get_run(self, run_id: int) -> dict | None:
        return self._q1("""
            SELECT run_id, phase, status, started_at, completed_at,
                   row_count, notes,
                   EXTRACT(EPOCH FROM (completed_at - started_at)) AS duration_sec
            FROM governance.pipeline_runs
            WHERE run_id = :rid
        """, {"rid": run_id})

    def get_dq_checks(self, run_id: int) -> list[dict]:
        return self._q("""
            SELECT check_name, status, severity, details, checked_at
            FROM governance.dq_check_results
            WHERE run_id = :rid
            ORDER BY checked_at
        """, {"rid": run_id})

    def get_model_runs(self) -> list[dict]:
        # Colonnes réelles : model_training_run_id, run_id, model_name, segment,
        #                    algorithm, role, hyperparameters, metrics, artifact_path, trained_at
        return self._q("""
            SELECT run_id, model_name, segment, algorithm AS algo,
                   role, metrics, artifact_path, trained_at
            FROM governance.model_training_runs
            ORDER BY trained_at DESC
        """)

    def get_pipeline_summary(self) -> list[dict]:
        return self._q("""
            SELECT DISTINCT ON (phase)
                   phase, run_id, status, completed_at, row_count
            FROM governance.pipeline_runs
            ORDER BY phase, run_id DESC
        """)


class HITLRepository:
    def __init__(self, db: Session):
        self.db = db

    def _q(self, sql: str, params: dict = {}) -> list[dict]:
        try:
            rows = self.db.execute(text(sql), params).fetchall()
            return [dict(r._mapping) for r in rows]
        except Exception as e:
            print(f"[HITLRepo] SQL error : {e}")
            return []

    def list_tickets(self, status: str | None = None, limit: int = 20, offset: int = 0,
                     segment: str | None = None, search: str | None = None) -> list[dict]:
        filters = ["1=1"]
        params  = {"limit": limit, "offset": offset}
        if status:
            filters.append("status = :status")
            params["status"] = status
        if segment:
            filters.append("features_pending->>'segment' = :segment")
            params["segment"] = segment
        if search:
            filters.append("client_id ILIKE :search")
            params["search"] = f"%{search}%"
        where = " AND ".join(filters)
        return self._q(f"""
            SELECT ticket_id, client_id, status, reason,
                   confidence_before,
                   features_pending::text AS features_pending,
                   reviewer, created_at,
                   resolved_at, corrections, rejection_reason, priority
            FROM governance.hitl_tickets
            WHERE {where}
            ORDER BY created_at DESC
            LIMIT :limit OFFSET :offset
        """, params)

    def get_ticket(self, ticket_id: str) -> dict | None:
        try:
            row = self.db.execute(text("""
                SELECT * FROM governance.hitl_tickets WHERE ticket_id = :tid
            """), {"tid": ticket_id}).fetchone()
            return dict(row._mapping) if row else None
        except Exception as e:
            print(f"[HITLRepo] get_ticket error : {e}")
            return None

    def resolve_ticket(self, ticket_id: str, decision: str,
                       reviewer: str, corrections: dict | None = None,
                       reason: str = "") -> bool:
        import json
        from datetime import datetime, timezone
        try:
            result = self.db.execute(text("""
                UPDATE governance.hitl_tickets
                SET status           = :status,
                    reviewer          = :reviewer,
                    resolved_at       = :now,
                    corrections       = :corrections,
                    rejection_reason  = :reason
                WHERE ticket_id = :tid AND status = 'PENDING'
                RETURNING ticket_id
            """), {
                "status":      decision,
                "reviewer":    reviewer,
                "now":         datetime.now(timezone.utc),
                "corrections": json.dumps(corrections or {}),
                "reason":      reason,
                "tid":         ticket_id,
            }).fetchone()
            self.db.commit()
            return result is not None
        except Exception as e:
            print(f"[HITLRepo] resolve_ticket error : {e}")
            return False