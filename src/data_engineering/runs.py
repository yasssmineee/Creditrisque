"""
Runs — Versionnement des exécutions de pipeline (governance.pipeline_runs)
=============================================================================

Chaque phase encadre son travail par start_run()/complete_run() sur la même
connexion/transaction que ses écritures : pas de TRUNCATE, chaque run est
conservé, les phases suivantes lisent le dernier run réussi via
latest_run_id() (ou un run_id explicite, pour rejouer un historique).
"""

from __future__ import annotations


class NoSuccessfulRunError(RuntimeError):
    pass


def start_run(conn, phase: str) -> int:
    """Crée une ligne governance.pipeline_runs(status='running') et retourne son run_id."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO governance.pipeline_runs (phase, status) VALUES (%s, 'running') "
            "RETURNING run_id",
            (phase,),
        )
        return cur.fetchone()[0]


def complete_run(conn, run_id: int, status: str, row_count: int | None = None, notes: dict | None = None) -> None:
    """Marque un run comme 'success' ou 'failed'. `conn` doit être committée par l'appelant."""
    if status not in ("success", "failed"):
        raise ValueError(f"status invalide : {status!r} (attendu 'success' ou 'failed')")
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE governance.pipeline_runs "
            "SET status = %s, completed_at = NOW(), row_count = %s, notes = %s "
            "WHERE run_id = %s",
            (status, row_count, _to_jsonb(notes), run_id),
        )


def latest_run_id(conn, phase: str, status: str = "success") -> int:
    """Retourne le run_id le plus récent pour `phase` avec le statut donné.

    Lève NoSuccessfulRunError si aucun run ne correspond — pas de fallback
    silencieux, une phase en aval ne doit jamais deviner une donnée absente.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT run_id FROM governance.pipeline_runs "
            "WHERE phase = %s AND status = %s "
            "ORDER BY completed_at DESC NULLS LAST LIMIT 1",
            (phase, status),
        )
        row = cur.fetchone()
    if row is None:
        raise NoSuccessfulRunError(
            f"Aucun run '{status}' trouvé pour la phase {phase!r} — "
            f"exécuter la phase en amont avant de continuer."
        )
    return row[0]


def _to_jsonb(notes: dict | None):
    import json
    return json.dumps(notes) if notes is not None else None
