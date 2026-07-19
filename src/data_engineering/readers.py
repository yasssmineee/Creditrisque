"""
Readers — Lecture PostgreSQL → DataFrames en mémoire
=======================================================

Remplace les `pd.read_parquet` inter-phases : chaque phase lit les sorties
de la phase précédente depuis PostgreSQL, épinglées sur un `run_id` donné
(par défaut le dernier run réussi de la phase productrice, via
`runs.latest_run_id`).
"""

from __future__ import annotations
import pandas as pd
from data_engineering.runs import latest_run_id


def _resolve_run_id(conn, run_id: int | None, phase: str) -> int:
    return run_id if run_id is not None else latest_run_id(conn, phase)


def read_client_segments(conn, run_id: int | None = None) -> pd.DataFrame:
    """Lit staging.stg_client_segments (sortie Phase 1), reconstitue le schéma
    de client_segments.parquet : CODECLIENT, AGENCE, encours_total_xof,
    nb_comptes, has_dat_institutionnel, segment."""
    run_id = _resolve_run_id(conn, run_id, "phase1")
    query = """
        SELECT CODECLIENT AS "CODECLIENT", segment, agence AS "AGENCE",
               encours_total_xof, nb_comptes, has_dat_institutionnel
        FROM staging.stg_client_segments
        WHERE run_id = %s
    """
    return pd.read_sql(query, conn, params=(run_id,))


def read_fact_credit_accounts(conn, run_id: int | None = None, segment: str | None = None) -> pd.DataFrame:
    """Lit staging.fact_credit_accounts (sortie Phase 2a), optionnellement filtré
    par segment. Ré-aliase CODECLIENT et les ratios Altman Z''-Score
    (WC_TA_initial, RE_TA_initial, EBIT_TA_initial, BVE_TL_initial, S_TA_initial)
    dans la casse mixte attendue par corporate_features.py — Postgres replie les
    identifiants non quotés en minuscules, le reste des colonnes matche déjà
    (tout en minuscules) ce qu'attendent retail_features.py/corporate_features.py."""
    run_id = _resolve_run_id(conn, run_id, "phase2a")
    query = """
        SELECT account_id, CODECLIENT AS "CODECLIENT", segment, loan_type,
               origination_month, origination_quarter,
               credit_amount_xof, duration_months, annual_rate,
               monthly_payment_xof, type_garantie, ratio_couverture,
               profession, stabilite_profil, revenu_mensuel_xof, dti,
               n_restructurations, max_dpd_previous,
               secteur, taille, rating_initial, z_score_initial,
               wc_ta_initial AS "WC_TA_initial", re_ta_initial AS "RE_TA_initial",
               ebit_ta_initial AS "EBIT_TA_initial", bve_tl_initial AS "BVE_TL_initial",
               s_ta_initial AS "S_TA_initial", is_real_client
        FROM staging.fact_credit_accounts
        WHERE run_id = %s
    """
    params = [run_id]
    if segment is not None:
        query += " AND segment = %s"
        params.append(segment)
    return pd.read_sql(query, conn, params=tuple(params))


def read_fact_monthly_dpd_panel(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2a")
    return pd.read_sql(
        "SELECT * FROM staging.fact_monthly_dpd_panel WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_fact_quarterly_rating_panel(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2a")
    return pd.read_sql(
        "SELECT * FROM staging.fact_quarterly_rating_panel WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_fact_defaults_recovery(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2a")
    return pd.read_sql(
        "SELECT * FROM staging.fact_defaults_recovery WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_dim_macro(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2a")
    return pd.read_sql(
        "SELECT * FROM staging.dim_macro WHERE run_id = %s ORDER BY month",
        conn, params=(run_id,),
    )


def read_feature_retail_snapshots(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2c")
    return pd.read_sql(
        "SELECT * FROM features.feature_retail_snapshots WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_feature_corporate_snapshots(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase2c")
    return pd.read_sql(
        "SELECT * FROM features.feature_corporate_snapshots WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_fact_ifrs9_ecl(conn, run_id: int | None = None, account_id: str | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase5")
    query = (
        "SELECT account_id, segment, stage, pd_12m, pd_lifetime, pd_used, "
        "pd_type, lgd, ead_xof, ecl_xof FROM risk.fact_ifrs9_ecl WHERE run_id = %s"
    )
    params = [run_id]
    if account_id is not None:
        query += " AND account_id = %s"
        params.append(account_id)
    return pd.read_sql(query, conn, params=tuple(params))


# ── Readers Phase 10 (AI Risk Assistant) — chaque lecture métier s'épingle
#    sur latest_run_id() de la phase productrice, jamais MAX(run_id) ──────

def read_fact_decisions(conn, run_id: int | None = None, account_id: str | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase8")
    query = "SELECT * FROM risk.fact_decisions WHERE run_id = %s"
    params = [run_id]
    if account_id is not None:
        query += " AND account_id = %s"
        params.append(account_id)
    return pd.read_sql(query, conn, params=tuple(params))


def read_fact_profitability(conn, run_id: int | None = None, account_id: str | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase7")
    query = "SELECT * FROM risk.fact_profitability WHERE run_id = %s"
    params = [run_id]
    if account_id is not None:
        query += " AND account_id = %s"
        params.append(account_id)
    return pd.read_sql(query, conn, params=tuple(params))


def read_fact_phase9_batch_scores(conn, run_id: int | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase9")
    return pd.read_sql(
        "SELECT * FROM risk.fact_phase9_batch_scores WHERE run_id = %s",
        conn, params=(run_id,),
    )


def read_fact_shap_global(conn, run_id: int | None = None, segment: str | None = None) -> pd.DataFrame:
    run_id = _resolve_run_id(conn, run_id, "phase4")
    query = "SELECT * FROM risk.fact_shap_global WHERE run_id = %s"
    params = [run_id]
    if segment is not None:
        query += " AND segment = %s"
        params.append(segment)
    return pd.read_sql(query, conn, params=tuple(params))


def read_fact_shap_decisions(conn, account_id: str, run_id: int | None = None) -> pd.DataFrame:
    """SHAP par compte (format long, Phase 4) — remplace les anciens
    shap_individual_{retail,corporate}_sample.parquet (format large,
    consolidés dans risk.fact_shap_decisions lors de la migration Phase 4)."""
    run_id = _resolve_run_id(conn, run_id, "phase4")
    return pd.read_sql(
        "SELECT feature_name, shap_value, feature_value FROM risk.fact_shap_decisions "
        "WHERE run_id = %s AND account_id = %s ORDER BY ABS(shap_value) DESC",
        conn, params=(run_id, account_id),
    )


def read_client_snapshots(conn, client_id: str, run_id: int | None = None) -> pd.DataFrame:
    """Tous les snapshots de scoring Phase 9 d'un client (risk.fact_client_snapshots),
    triés du plus ancien au plus récent — `.iloc[-1]` pour le dernier, `len(df)`
    pour le nombre de versions (remplace la lecture de logs/snapshots/<id>/snapshots.jsonl)."""
    run_id = _resolve_run_id(conn, run_id, "phase9")
    return pd.read_sql(
        "SELECT * FROM risk.fact_client_snapshots WHERE run_id = %s AND client_id = %s "
        "ORDER BY created_at ASC",
        conn, params=(run_id, client_id),
    )
