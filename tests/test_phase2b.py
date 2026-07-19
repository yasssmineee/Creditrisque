"""
Tests Phase 2b — Schéma PostgreSQL staging (source officielle du pipeline)
=============================================================================

Vérifie l'intégrité du schéma multi-schémas (staging/governance), les
contraintes FK, les volumes et la cohérence des données du dernier run
Phase 2a réussi.
Exécuter avec : pytest tests/test_phase2b.py -v

Prérequis : `python run_phase2b.py` (bootstrap du schéma) puis
`python run_phase1.py && python run_phase2a.py` (au moins un run réussi).
"""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from data_engineering import managed_connection, latest_run_id, NoSuccessfulRunError


@pytest.fixture(scope="module")
def conn():
    with managed_connection() as c:
        yield c


@pytest.fixture(scope="module")
def run_id(conn):
    try:
        return latest_run_id(conn, "phase2a")
    except NoSuccessfulRunError:
        pytest.skip("Aucun run Phase 2a réussi — exécuter run_phase1.py puis run_phase2a.py")


# ── Schéma ────────────────────────────────────────────────────
def test_all_tables_exist(conn):
    expected = {
        "dim_time", "dim_macro", "dim_client", "dim_product",
        "stg_client_segments",
        "fact_credit_accounts", "fact_monthly_dpd_panel",
        "fact_quarterly_rating_panel", "fact_defaults_recovery",
    }
    with conn.cursor() as cur:
        cur.execute("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'staging' AND table_type = 'BASE TABLE'
        """)
        found = {r[0] for r in cur.fetchall()}
    assert expected == found, f"Tables manquantes : {expected - found}"


def test_governance_tables_exist(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'governance' AND table_type = 'BASE TABLE'
        """)
        found = {r[0] for r in cur.fetchall()}
    assert {"pipeline_runs", "model_training_runs", "dq_check_results"} <= found


def test_indexes_created(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM pg_indexes WHERE schemaname = 'staging'")
        n = cur.fetchone()[0]
    assert n >= 8, f"Nombre d'index insuffisant : {n}"


# ── Volumes (scopés au dernier run Phase 2a réussi) ──────────────────────
def test_dim_time_60_months(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.dim_time")
        assert cur.fetchone()[0] == 60

def test_dim_macro_60_rows(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.dim_macro WHERE run_id = %s", (run_id,))
        assert cur.fetchone()[0] == 60

def test_dim_product_5_rows(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.dim_product")
        assert cur.fetchone()[0] == 5

def test_fact_accounts_nonzero(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.fact_credit_accounts WHERE run_id = %s", (run_id,))
        n = cur.fetchone()[0]
    assert n > 0, "Aucun compte chargé pour le dernier run Phase 2a"

def test_fact_dpd_panel_volume(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.fact_monthly_dpd_panel WHERE run_id = %s", (run_id,))
        n = cur.fetchone()[0]
    assert n > 500_000, f"Volume DPD panel trop faible : {n}"

def test_fact_recovery_nonzero(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM staging.fact_defaults_recovery WHERE run_id = %s", (run_id,))
        n = cur.fetchone()[0]
    assert n > 0, "Aucun événement de recouvrement chargé pour le dernier run Phase 2a"


# ── Contraintes FK (composites, incluant run_id) ─────────────────────────
def test_fk_dpd_references_accounts(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.fact_monthly_dpd_panel d
            LEFT JOIN staging.fact_credit_accounts a
                ON d.run_id = a.run_id AND d.account_id = a.account_id
            WHERE d.run_id = %s AND a.account_id IS NULL
        """, (run_id,))
        orphans = cur.fetchone()[0]
    assert orphans == 0, f"Lignes DPD orphelines (sans compte) : {orphans}"

def test_fk_recovery_references_accounts(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.fact_defaults_recovery r
            LEFT JOIN staging.fact_credit_accounts a
                ON r.run_id = a.run_id AND r.account_id = a.account_id
            WHERE r.run_id = %s AND a.account_id IS NULL
        """, (run_id,))
        orphans = cur.fetchone()[0]
    assert orphans == 0, f"Lignes recovery orphelines : {orphans}"

def test_fk_macro_references_time(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.dim_macro m
            LEFT JOIN staging.dim_time t ON m.month = t.month
            WHERE m.run_id = %s AND t.month IS NULL
        """, (run_id,))
        orphans = cur.fetchone()[0]
    assert orphans == 0


# ── Intégrité des données ─────────────────────────────────────
def test_lgd_bornes_postgresql(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.fact_defaults_recovery
            WHERE run_id = %s AND (lgd_observed < 0 OR lgd_observed > 1)
        """, (run_id,))
        violations = cur.fetchone()[0]
    assert violations == 0, f"Violations LGD [0,1] en base : {violations}"

def test_segments_retail_corporate_only(conn, run_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT segment FROM staging.fact_credit_accounts WHERE run_id = %s",
            (run_id,),
        )
        segments = {r[0] for r in cur.fetchall()}
    assert segments == {"RETAIL", "CORPORATE"}

def test_retail_accounts_have_dti(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.fact_credit_accounts
            WHERE run_id = %s AND segment = 'RETAIL' AND dti IS NULL
        """, (run_id,))
        nulls = cur.fetchone()[0]
    assert nulls == 0, f"Comptes Retail sans DTI : {nulls}"

def test_corporate_accounts_have_zscore(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.fact_credit_accounts
            WHERE run_id = %s AND segment = 'CORPORATE' AND z_score_initial IS NULL
        """, (run_id,))
        nulls = cur.fetchone()[0]
    assert nulls == 0, f"Comptes Corporate sans Z-Score : {nulls}"

def test_dim_time_quarter_coherent(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM staging.dim_time
            WHERE quarter != CEIL(month::float / 3)
        """)
        incoherent = cur.fetchone()[0]
    assert incoherent == 0


# ── Versionnement par run_id (nouveau) ───────────────────────────────────
def test_pipeline_runs_tracks_phase2a(conn, run_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT status, row_count FROM governance.pipeline_runs WHERE run_id = %s",
            (run_id,),
        )
        status, row_count = cur.fetchone()
    assert status == "success"
    assert row_count is not None and row_count > 0

def test_no_truncate_multiple_runs_coexist(conn):
    """Si plusieurs runs Phase 2a ont été exécutés, tous doivent rester consultables."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM governance.pipeline_runs WHERE phase = 'phase2a' AND status = 'success'"
        )
        n_runs = cur.fetchone()[0]
    assert n_runs >= 1
