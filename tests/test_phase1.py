"""
Tests Phase 1 — Analyse du fichier réel + Data Profiling
===========================================================

18 tests couvrant : ingestion, nettoyage, segmentation, gouvernance.
Exécuter avec : pytest tests/test_phase1.py -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from data_layer import ingest_and_clean, segment_clients, SEUIL_CORPORATE_XOF
from governance import AuditTrail, EventType, AuditTrailError, ModelInventory, ModelInventoryError, ModelSegment

SOURCE_PATH   = PROJECT_ROOT / "data" / "raw" / "Base_depot.xlsx"
PROC_PATH     = PROJECT_ROOT / "data" / "processed"
DEPOT_PARQUET = PROC_PATH / "depot_clean.parquet"
SEG_PARQUET   = PROC_PATH / "client_segments.parquet"


# ----------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------

@pytest.fixture(scope="module")
def depot_clean():
    df, _ = ingest_and_clean(SOURCE_PATH)
    return df

@pytest.fixture(scope="module")
def segments(depot_clean):
    return segment_clients(depot_clean)

@pytest.fixture(scope="module")
def depot_parquet():
    return pd.read_parquet(DEPOT_PARQUET)

@pytest.fixture(scope="module")
def seg_parquet():
    return pd.read_parquet(SEG_PARQUET)


# ----------------------------------------------------------------
# Tests ingestion
# ----------------------------------------------------------------

def test_raw_file_exists():
    assert SOURCE_PATH.exists(), "Base_depot.xlsx introuvable"

def test_clean_shape(depot_clean):
    assert len(depot_clean) == 211824
    assert set(["CODECLIENT", "NUMEROCOMPTE", "DEVISE", "AGENCE",
                "TYPE_DE_DEPOT", "ENCOURS", "flag_encours_negatif"]).issubset(depot_clean.columns)

def test_clean_no_ghost_rows(depot_clean):
    assert (depot_clean["DEVISE"] == "XOF").all()
    assert depot_clean["TYPE_DE_DEPOT"].isin({"CSE","PER","PEP","PEL","DAT"}).all()

def test_clean_keeps_negative_encours_with_flag(depot_clean):
    neg = depot_clean[depot_clean["ENCOURS"] < 0]
    assert len(neg) == 850
    assert neg["flag_encours_negatif"].all()

def test_clean_no_missing_encours(depot_clean):
    assert depot_clean["ENCOURS"].isna().sum() == 0

def test_clean_no_duplicate_accounts(depot_clean):
    assert depot_clean["NUMEROCOMPTE"].nunique() == len(depot_clean)

def test_clean_clients_count(depot_clean):
    assert depot_clean["CODECLIENT"].nunique() == 154619

def test_clean_agences_count(depot_clean):
    assert depot_clean["AGENCE"].nunique() == 50

def test_clean_encours_total(depot_clean):
    total = depot_clean["ENCOURS"].sum()
    assert abs(total - 284_406_350_520) < 1_000  # tolérance arrondi float


# ----------------------------------------------------------------
# Tests segmentation
# ----------------------------------------------------------------

def test_segmentation_covers_all_clients(segments):
    assert len(segments) == 154619

def test_segmentation_two_segments_only(segments):
    assert set(segments["segment"].unique()) == {"RETAIL", "CORPORATE"}

def test_segmentation_corporate_count(segments):
    assert (segments["segment"] == "CORPORATE").sum() == 556

def test_segmentation_corporate_above_threshold(segments):
    corp = segments[segments["segment"] == "CORPORATE"]
    assert (corp["encours_total_xof"] >= SEUIL_CORPORATE_XOF).all()

def test_segmentation_retail_below_threshold(segments):
    retail = segments[segments["segment"] == "RETAIL"]
    assert (retail["encours_total_xof"] < SEUIL_CORPORATE_XOF).all()

def test_parquet_outputs_exist():
    assert DEPOT_PARQUET.exists()
    assert SEG_PARQUET.exists()


# ----------------------------------------------------------------
# Tests gouvernance
# ----------------------------------------------------------------

def test_audit_trail_integrity(tmp_path):
    trail = AuditTrail(tmp_path / "test_trail.jsonl")
    trail.log("test", EventType.SYSTEM, "test_module", {"x": 1})
    trail.log("test", EventType.DATA_INGESTION, "test_module", {"x": 2})
    assert trail.verify_integrity() is True

def test_audit_trail_detects_tampering(tmp_path):
    trail = AuditTrail(tmp_path / "tampered.jsonl")
    trail.log("test", EventType.SYSTEM, "test_module", {"x": 1})
    # Altérer le fichier
    content = (tmp_path / "tampered.jsonl").read_text()
    (tmp_path / "tampered.jsonl").write_text(content.replace('"x": 1', '"x": 99'))
    with pytest.raises(AuditTrailError):
        trail.verify_integrity()

def test_model_inventory_enforces_role_separation(tmp_path):
    inv = ModelInventory(tmp_path / "inventory.json")
    record = inv.register_model(
        model_name="PD_Test", model_version="1.0",
        model_family="PD", algorithm="LR",
        segment=ModelSegment.RETAIL, owner="analyst_A",
        training_data_hash="abc123",
    )
    with pytest.raises(ModelInventoryError):
        inv.update_status(
            record.model_id,
            new_status=__import__("governance").ModelStatus.VALIDATED,
            updated_by="analyst_A",
            independent_validator="analyst_A",  # même personne = interdit
        )
