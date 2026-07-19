"""
run_phase1.py — Phase 1 : Analyse du fichier réel + Data Profiling
====================================================================

Ce script exécute la Phase 1 complète du pipeline Credit Risk UEMOA :

1. Ingestion et nettoyage du fichier source réel (Base_depot.xlsx)
2. Segmentation des clients en deux populations (Retail / Corporate)
3. Profiling statistique complet (baseline pour le monitoring Phase 10)
4. Initialisation de la couche de gouvernance transversale

Inputs  : data/raw/Base_depot.xlsx
Outputs :
  - data/processed/depot_clean.parquet
  - data/processed/client_segments.parquet
  - docs/phase1_profiling_report.json
  - logs/audit_trail.jsonl      (initialisé)
  - logs/data_lineage.jsonl     (initialisé)
  - logs/model_inventory.json   (initialisé, vide — les modèles arrivent en Phase 3)
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from governance import AuditTrail, EventType, DataLineage, hash_file, hash_dataframe
from governance import ModelInventory
from data_layer import (
    ingest_and_clean,
    segment_clients,
    compute_profiling_report,
    save_profiling_report,
)
from data_engineering import (
    managed_connection, start_run, complete_run, load_stg_client_segments,
    enforce_dq_gate,
)

DATA_RAW  = PROJECT_ROOT / "data" / "raw"
DATA_PROC = PROJECT_ROOT / "data" / "processed"
DOCS_DIR  = PROJECT_ROOT / "docs"
LOGS_DIR  = PROJECT_ROOT / "logs"


def main():
    print("=" * 70)
    print("PHASE 1 — Analyse du fichier réel + Data Profiling")
    print("=" * 70)

    # governance.pipeline_runs — commit indépendant pour que la ligne
    # 'running' survive même si le reste de la phase échoue et rollback.
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase1")

    try:
        n_segments = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_segments)


def _run(run_id: int) -> int:
    """Corps de la Phase 1. Retourne le nombre de lignes staging.stg_client_segments écrites."""
    # Initialisation de la gouvernance
    audit_trail     = AuditTrail(LOGS_DIR / "audit_trail.jsonl")
    lineage         = DataLineage(LOGS_DIR / "data_lineage.jsonl")
    model_inventory = ModelInventory(LOGS_DIR / "model_inventory.json")

    audit_trail.log(
        actor="system:phase1",
        event_type=EventType.SYSTEM,
        module="run_phase1",
        payload={"message": "Phase 1 démarrée", "project_root": str(PROJECT_ROOT)},
    )

    # ----------------------------------------------------------------
    # 1. Ingestion et nettoyage
    # ----------------------------------------------------------------
    print("\n[1/4] Ingestion et nettoyage de Base_depot.xlsx ...")
    source_path = DATA_RAW / "Base_depot.xlsx"
    depot_clean, stats = ingest_and_clean(source_path)

    print(f"  Lignes brutes        : {stats['n_raw']:,}")
    print(f"  Lignes nettoyées     : {stats['n_clean']:,}")
    print(f"  Lignes fantômes      : {stats['n_ghost_rows']}")
    print(f"  ENCOURS négatifs     : {stats['n_encours_negatifs']}")
    print(f"  ENCOURS nuls         : {stats['n_encours_nuls']}")
    print(f"  Clients uniques      : {stats['n_clients_uniques']:,}")
    print(f"  Comptes uniques      : {stats['n_comptes_uniques']:,}")
    print(f"  Agences uniques      : {stats['n_agences_uniques']}")
    print(f"  Encours total (XOF)  : {stats['encours_total_xof']:,.0f}")

    DATA_PROC.mkdir(parents=True, exist_ok=True)
    depot_path = DATA_PROC / "depot_clean.parquet"
    depot_clean.to_parquet(depot_path, index=False)
    depot_hash = hash_file(depot_path)

    audit_trail.log(
        actor="system:data_layer",
        event_type=EventType.DATA_INGESTION,
        module="data_layer.ingest_depot",
        payload={**stats, "output_hash": depot_hash},
    )
    lineage.register(
        dataset_name="depot_clean",
        dataset_version_hash=depot_hash,
        source_type="real_data",
        transformation=(
            "Lecture Sheet2, renommage CODECLIENT, sélection 6 colonnes utiles, "
            "suppression lignes fantômes (DEVISE != XOF), suppression ENCOURS manquants, "
            "flagging ENCOURS négatifs (conservation sans modification)"
        ),
        module="data_layer.ingest_depot",
        parents=[{"dataset_name": "Base_depot.xlsx", "dataset_version_hash": hash_file(source_path)}],
        row_count=stats["n_clean"],
        column_count=7,
    )

    # ----------------------------------------------------------------
    # 2. Segmentation
    # ----------------------------------------------------------------
    print("\n[2/4] Segmentation client RETAIL / CORPORATE ...")
    segments = segment_clients(depot_clean)

    corp   = segments[segments["segment"] == "CORPORATE"]
    retail = segments[segments["segment"] == "RETAIL"]
    encours_total = segments["encours_total_xof"].sum()

    print(f"  Clients total        : {len(segments):,}")
    print(f"  Clients CORPORATE    : {len(corp)} ({len(corp)/len(segments):.3%})")
    print(f"  Clients RETAIL       : {len(retail):,} ({len(retail)/len(segments):.3%})")
    print(f"  Part encours CORP    : {corp['encours_total_xof'].sum()/encours_total:.2%}")
    print(f"  Part encours RETAIL  : {retail['encours_total_xof'].sum()/encours_total:.2%}")

    seg_path = DATA_PROC / "client_segments.parquet"
    segments.to_parquet(seg_path, index=False)
    seg_hash = hash_file(seg_path)

    with managed_connection() as conn:
        enforce_dq_gate(
            conn, run_id, "phase1", segments, "staging.stg_client_segments",
            key_cols=["CODECLIENT"],
            required_cols=["CODECLIENT", "segment", "encours_total_xof"],
        )
        n_loaded = load_stg_client_segments(conn, run_id, segments)
    print(f"  PostgreSQL staging.stg_client_segments : {n_loaded:,} lignes (run_id={run_id})")

    audit_trail.log(
        actor="system:data_layer",
        event_type=EventType.DATA_TRANSFORMATION,
        module="data_layer.segmentation",
        payload={
            "seuil_corporate_xof": 50_000_000,
            "n_corporate": len(corp),
            "n_retail": len(retail),
            "part_encours_corporate": float(corp["encours_total_xof"].sum() / encours_total),
            "output_hash": seg_hash,
        },
    )
    lineage.register(
        dataset_name="client_segments",
        dataset_version_hash=seg_hash,
        source_type="derived",
        transformation=(
            "Agrégation encours par CODECLIENT, segmentation RETAIL/CORPORATE "
            "au seuil de 50M XOF (~P99.7 de la distribution d'encours agrégé)"
        ),
        module="data_layer.segmentation",
        parents=[{"dataset_name": "depot_clean", "dataset_version_hash": depot_hash}],
        row_count=len(segments),
        column_count=6,
    )

    # ----------------------------------------------------------------
    # 3. Profiling statistique
    # ----------------------------------------------------------------
    print("\n[3/4] Profiling statistique complet ...")
    report = compute_profiling_report(depot_clean, segments)
    report_path = DOCS_DIR / "phase1_profiling_report.json"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    save_profiling_report(report, report_path)
    print(f"  Rapport écrit dans   : {report_path.relative_to(PROJECT_ROOT)}")

    audit_trail.log(
        actor="system:data_layer",
        event_type=EventType.DATA_VALIDATION,
        module="data_layer.profiling",
        payload={
            "n_types_depot": len(report["par_type_depot"]),
            "encours_mean_xof": report["encours_global"]["mean"],
            "encours_median_xof": report["encours_global"]["median"],
        },
    )

    # ----------------------------------------------------------------
    # 4. Vérification de gouvernance
    # ----------------------------------------------------------------
    print("\n[4/4] Vérification d'intégrité de l'audit trail ...")
    audit_trail.verify_integrity()
    print("  Intégrité chaîne de hash : OK")

    print()
    print("=" * 70)
    print("PHASE 1 TERMINÉE")
    print("=" * 70)
    print(f"Entrées audit trail   : {audit_trail.count()}")
    print(f"Entrées data lineage  : {lineage.count()}")
    print(f"Modèles en inventaire : {model_inventory.count()} (attendu : 0)")

    return n_loaded


if __name__ == "__main__":
    main()
