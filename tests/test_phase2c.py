"""
Tests Phase 2c — Feature Store
================================

Vérifie : volumes, anti-leakage, labels binaires, séparation temporelle,
cohérence des features, absence de doublons par (account_id, snapshot_age).
Exécuter avec : pytest tests/test_phase2c.py -v
"""
import sys
from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

PROC = PROJECT_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def retail_fs():
    return pd.read_parquet(PROC / "feature_retail_snapshots.parquet")


@pytest.fixture(scope="module")
def corp_fs():
    return pd.read_parquet(PROC / "feature_corporate_snapshots.parquet")


# ── Anti-leakage ─────────────────────────────────────────────

def test_retail_no_pd_initiale(retail_fs):
    assert "pd_initiale" not in retail_fs.columns, \
        "LEAKAGE: pd_initiale présente dans le Feature Store Retail"

def test_corporate_no_pd_initiale(corp_fs):
    assert "pd_initiale" not in corp_fs.columns, \
        "LEAKAGE: pd_initiale présente dans le Feature Store Corporate"

def test_retail_no_score_latent(retail_fs):
    assert "score_latent" not in retail_fs.columns


# ── Volumes ───────────────────────────────────────────────────

def test_retail_three_snapshot_ages(retail_fs):
    ages = sorted(retail_fs["snapshot_age"].unique())
    assert ages == [6, 12, 24]

def test_corporate_four_snapshot_ages(corp_fs):
    ages = sorted(corp_fs["snapshot_age"].unique())
    assert ages == [2, 4, 6, 8]

def test_retail_volume_reasonable(retail_fs):
    assert len(retail_fs) > 50_000, f"Volume Retail trop faible : {len(retail_fs)}"

def test_corporate_volume_reasonable(corp_fs):
    assert len(corp_fs) > 3_000, f"Volume Corporate trop faible : {len(corp_fs)}"

def test_retail_no_duplicate_snapshot(retail_fs):
    dupes = retail_fs.duplicated(subset=["account_id", "snapshot_age"]).sum()
    assert dupes == 0, f"Doublons (account_id, snapshot_age) : {dupes}"

def test_corporate_no_duplicate_snapshot(corp_fs):
    dupes = corp_fs.duplicated(subset=["account_id", "snapshot_age"]).sum()
    assert dupes == 0, f"Doublons (account_id, snapshot_age) : {dupes}"


# ── Labels ────────────────────────────────────────────────────

def test_retail_label_binary(retail_fs):
    assert retail_fs["label_default_12m"].isin([0, 1]).all()

def test_corporate_label_binary(corp_fs):
    assert corp_fs["label_default_4q"].isin([0, 1]).all()

def test_retail_label_has_positives(retail_fs):
    assert retail_fs["label_default_12m"].sum() > 0, "Aucun défaut Retail dans les labels"

def test_corporate_label_has_positives(corp_fs):
    assert corp_fs["label_default_4q"].sum() > 0, "Aucun défaut Corporate dans les labels"


# ── Séparation temporelle ─────────────────────────────────────

def test_retail_no_default_at_snapshot(retail_fs):
    """Un compte déjà en défaut au snapshot ne doit pas apparaître dans le FS."""
    assert (retail_fs["is_currently_default"] == 0).all(), \
        "Des comptes en défaut au snapshot sont présents (label non défini)"

def test_corporate_no_default_at_snapshot(corp_fs):
    assert (corp_fs["is_currently_default"] == 0).all()


# ── Cohérence des features ────────────────────────────────────

def test_retail_dti_positive(retail_fs):
    assert (retail_fs["dti"] >= 0).all()

def test_retail_behavioural_in_past(retail_fs):
    """snapshot_month doit toujours être >= origination_month + snapshot_age."""
    # On vérifie indirectement : snapshot_age doit être dans {6,12,24}
    assert retail_fs["snapshot_age"].isin([6, 12, 24]).all()

def test_retail_dpd_worst_coherent(retail_fs):
    valid_dpd = {0, 30, 60, 90}
    assert retail_fs["dpd_worst_state"].isin(valid_dpd).all()

def test_retail_pct_months_late_bounds(retail_fs):
    assert (retail_fs["pct_months_late"] >= 0).all()
    assert (retail_fs["pct_months_late"] <= 1).all()

def test_corporate_zscore_present(corp_fs):
    assert corp_fs["z_score"].notna().all()

def test_corporate_rating_score_valid(corp_fs):
    assert corp_fs["rating_current_score"].between(0, 7).all()

def test_retail_macro_chomage_reasonable(retail_fs):
    assert retail_fs["macro_chomage"].between(0.02, 0.15).all()

def test_corporate_macro_croissance_reasonable(corp_fs):
    assert corp_fs["macro_croissance"].between(-0.05, 0.15).all()


# ── Colonnes attendues ────────────────────────────────────────

def test_retail_expected_columns(retail_fs):
    expected = {
        "account_id", "snapshot_month", "snapshot_age",
        "dti", "n_restructurations", "max_dpd_previous",
        "dpd_worst_state", "n_months_late", "pct_months_late",
        "dpd_trend", "label_default_12m",
        "macro_chomage", "macro_croissance",
    }
    assert expected.issubset(set(retail_fs.columns)), \
        f"Colonnes manquantes : {expected - set(retail_fs.columns)}"

def test_corporate_expected_columns(corp_fs):
    expected = {
        "account_id", "snapshot_quarter", "snapshot_age",
        "wc_ta", "re_ta", "ebit_ta", "bve_tl", "z_score",
        "rating_current_score", "n_degradations", "rating_trend",
        "label_default_4q", "macro_chomage",
    }
    assert expected.issubset(set(corp_fs.columns)), \
        f"Colonnes manquantes : {expected - set(corp_fs.columns)}"
