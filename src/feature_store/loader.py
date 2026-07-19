"""
Feature Store Loader — Phase 2c
==================================

Charge les snapshots Retail et Corporate dans PostgreSQL (schéma
`features`) via COPY. Clé naturelle : (run_id, account_id, snapshot_age) —
account_id est déjà la clé utilisée partout ailleurs dans le projet, pas
d'indirection par clé surrogate.
"""

from __future__ import annotations

import io
import pandas as pd


RETAIL_COLUMNS = [
    "account_id", "snapshot_month", "snapshot_age",
    "credit_amount_xof", "duration_months", "annual_rate", "monthly_payment_xof",
    "dti", "n_restructurations", "max_dpd_previous", "ratio_couverture",
    "prof_fonctionnaire", "prof_medecin", "prof_commercant", "prof_autres",
    "stabilite_score", "garantie_score",
    "loan_conso", "loan_equipement", "loan_immobilier",
    "dpd_worst_state", "n_months_late", "pct_months_late",
    "n_dpd30_events", "n_dpd60_events", "n_dpd90_events",
    "max_consecutive_90", "dpd_trend", "is_currently_default",
    "macro_taux_directeur", "macro_croissance", "macro_chomage",
    "macro_inflation", "macro_dev_chomage", "macro_dev_croissance",
    "label_default_12m",
]

CORPORATE_COLUMNS = [
    "account_id", "snapshot_quarter", "snapshot_age",
    "credit_amount_xof", "duration_months", "annual_rate", "ratio_couverture",
    "wc_ta", "re_ta", "ebit_ta", "bve_tl", "s_ta", "z_score", "rating_initial_score",
    "sect_agriculture", "sect_btp", "sect_telecom",
    "sect_commerce", "sect_industrie", "sect_services",
    "taille_score", "is_bfr", "garantie_score",
    "rating_current_score", "rating_current", "n_degradations", "n_upgrades",
    "rating_trend", "n_quarters_ccc_d", "util_mean", "util_last", "is_currently_default",
    "macro_taux_directeur", "macro_croissance", "macro_chomage",
    "macro_inflation", "macro_dev_chomage", "macro_dev_croissance",
    "label_default_4q",
]


def load_retail_feature_store(conn, run_id: int, snapshots: pd.DataFrame) -> int:
    _bulk_copy(conn, run_id, snapshots, "features.feature_retail_snapshots", RETAIL_COLUMNS)
    return len(snapshots)


def load_corporate_feature_store(conn, run_id: int, snapshots: pd.DataFrame) -> int:
    _bulk_copy(conn, run_id, snapshots, "features.feature_corporate_snapshots", CORPORATE_COLUMNS)
    return len(snapshots)


def _bulk_copy(conn, run_id: int, df: pd.DataFrame, table: str, columns: list[str]) -> None:
    df_sel = df[columns].copy()
    df_sel.insert(0, "run_id", run_id)
    all_cols = ["run_id"] + columns
    buffer = io.StringIO()
    df_sel.to_csv(buffer, index=False, header=False, na_rep="\\N")
    buffer.seek(0)
    with conn.cursor() as cur:
        cur.copy_expert(
            f"COPY {table} ({','.join(all_cols)}) FROM STDIN WITH CSV NULL '\\N'",
            buffer,
        )
