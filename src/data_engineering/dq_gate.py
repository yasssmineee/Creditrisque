"""
DQ Gate orchestration — exécute les contrôles (src/governance/dq_checks.py),
les persiste dans governance.dq_check_results, puis bloque si critique.
"""

from __future__ import annotations
import pandas as pd
from governance import run_dq_checks, DQReport
from .loaders import load_dq_check_results


def enforce_dq_gate(
    conn, run_id: int, phase: str, df: pd.DataFrame, table_name: str,
    key_cols: list[str], required_cols: list[str] | None = None,
    label_col: str | None = None,
) -> DQReport:
    """Exécute le DQ Gate, persiste le résultat, lève DQGateError si bloquant.

    Le résultat est committé immédiatement sur `conn` (avant tout autre
    travail sur cette connexion) pour qu'il survive même si `raise_if_critical()`
    provoque ensuite un ROLLBACK du chargement de données lui-même — sinon
    le rapport DQ d'un run bloqué disparaîtrait avec la transaction annulée.
    """
    report = run_dq_checks(df, table_name, key_cols, required_cols, label_col)
    load_dq_check_results(conn, run_id, phase, report)
    conn.commit()
    report.raise_if_critical()
    return report
