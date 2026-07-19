"""
run_phase2c.py — Phase 2c : Feature Store
==========================================
Snapshots Retail : âges 6, 12, 24 mois
Snapshots Corporate : âges 2, 4, 6, 8 trimestres
"""
from __future__ import annotations
import sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from governance import AuditTrail, EventType, DataLineage, hash_dataframe
from feature_store import (
    build_retail_feature_store, build_corporate_feature_store,
    load_retail_feature_store, load_corporate_feature_store,
)
from data_engineering import (
    managed_connection, start_run, complete_run,
    read_fact_credit_accounts, read_fact_monthly_dpd_panel,
    read_fact_quarterly_rating_panel, read_dim_macro,
    enforce_dq_gate,
)

PROC = PROJECT_ROOT / "data" / "processed"
LOGS = PROJECT_ROOT / "logs"


def main():
    print("=" * 70)
    print("PHASE 2c — Feature Store (snapshots multi-âges)")
    print("=" * 70)

    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase2c")

    try:
        n_loaded = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_loaded)


def _run(run_id: int) -> int:
    audit   = AuditTrail(LOGS / "audit_trail.jsonl")
    lineage = DataLineage(LOGS / "data_lineage.jsonl")
    PROC.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Chargement des données Phase 2a (PostgreSQL staging) ...")
    with managed_connection() as conn:
        retail_accounts = read_fact_credit_accounts(conn, segment="RETAIL")
        retail_panel    = read_fact_monthly_dpd_panel(conn)
        corp_accounts   = read_fact_credit_accounts(conn, segment="CORPORATE")
        corp_panel      = read_fact_quarterly_rating_panel(conn)
        macro_df        = read_dim_macro(conn)

    print("\n[2/5] Feature Store Retail ...")
    t0 = time.time()
    retail_fs = build_retail_feature_store(retail_accounts, retail_panel, macro_df)
    print(f"  Total : {len(retail_fs):,} lignes × {len(retail_fs.columns)} colonnes  ({time.time()-t0:.1f}s)")
    print(f"  Taux défaut label : {retail_fs['label_default_12m'].mean():.2%}")

    assert "pd_initiale" not in retail_fs.columns, "LEAKAGE: pd_initiale dans Retail FS"
    assert retail_fs["label_default_12m"].isin([0,1]).all(), "Label Retail non binaire"
    retail_fs.to_parquet(PROC / "feature_retail_snapshots.parquet", index=False)

    print("\n[3/5] Feature Store Corporate ...")
    t0 = time.time()
    corp_fs = build_corporate_feature_store(corp_accounts, corp_panel, macro_df)
    print(f"  Total : {len(corp_fs):,} lignes × {len(corp_fs.columns)} colonnes  ({time.time()-t0:.1f}s)")
    print(f"  Taux défaut label : {corp_fs['label_default_4q'].mean():.2%}")

    assert "pd_initiale" not in corp_fs.columns, "LEAKAGE: pd_initiale dans Corp FS"
    assert corp_fs["label_default_4q"].isin([0,1]).all(), "Label Corporate non binaire"
    corp_fs.to_parquet(PROC / "feature_corporate_snapshots.parquet", index=False)

    print("\n[4/5] DQ Gate + Chargement PostgreSQL (features) ...")
    with managed_connection() as conn:
        enforce_dq_gate(conn, run_id, "phase2c", retail_fs, "features.feature_retail_snapshots",
                         key_cols=["account_id", "snapshot_age"],
                         required_cols=["account_id", "snapshot_age"], label_col="label_default_12m")
        enforce_dq_gate(conn, run_id, "phase2c", corp_fs, "features.feature_corporate_snapshots",
                         key_cols=["account_id", "snapshot_age"],
                         required_cols=["account_id", "snapshot_age"], label_col="label_default_4q")

        n_retail_loaded = load_retail_feature_store(conn, run_id, retail_fs)
        n_corp_loaded   = load_corporate_feature_store(conn, run_id, corp_fs)
    n_loaded = n_retail_loaded + n_corp_loaded
    print(f"  features.feature_retail_snapshots    : {n_retail_loaded:,} lignes")
    print(f"  features.feature_corporate_snapshots : {n_corp_loaded:,} lignes")

    print("\n[5/5] Validation ...")
    print(f"  Retail  taux/snapshot : { {k:f'{v:.2%}' for k,v in retail_fs.groupby('snapshot_age')['label_default_12m'].mean().to_dict().items()} }")
    print(f"  Corp    taux/snapshot : { {k:f'{v:.2%}' for k,v in corp_fs.groupby('snapshot_age')['label_default_4q'].mean().to_dict().items()} }")
    print("  Anti-leakage pd_initiale : ✅")

    audit.log("system:phase2c", EventType.DATA_TRANSFORMATION, "feature_store",
        {"retail_rows": len(retail_fs), "corp_rows": len(corp_fs),
         "retail_default_rate": float(retail_fs["label_default_12m"].mean()),
         "corp_default_rate":   float(corp_fs["label_default_4q"].mean())})
    lineage.register(
        dataset_name="feature_retail_snapshots",
        dataset_version_hash=hash_dataframe(retail_fs),
        source_type="derived",
        transformation="Snapshots multi-âges Retail (6,12,24 mois) : features statiques + DPD + macro + label_default_12m",
        module="feature_store.retail_features",
        parents=[{"dataset_name": p} for p in ["staging.fact_credit_accounts","staging.fact_monthly_dpd_panel","staging.dim_macro"]],
        row_count=len(retail_fs), column_count=len(retail_fs.columns),
    )
    lineage.register(
        dataset_name="feature_corporate_snapshots",
        dataset_version_hash=hash_dataframe(corp_fs),
        source_type="derived",
        transformation="Snapshots multi-âges Corporate (2,4,6,8 trimestres) : ratios + migration rating + macro + label_default_4q",
        module="feature_store.corporate_features",
        parents=[{"dataset_name": p} for p in ["staging.fact_credit_accounts","staging.fact_quarterly_rating_panel","staging.dim_macro"]],
        row_count=len(corp_fs), column_count=len(corp_fs.columns),
    )

    print("\n" + "=" * 70)
    print("PHASE 2c TERMINÉE")
    print(f"  Retail    : {len(retail_fs):,} lignes × {len(retail_fs.columns)} colonnes")
    print(f"  Corporate : {len(corp_fs):,} lignes × {len(corp_fs.columns)} colonnes")
    print("=" * 70)

    return n_loaded


if __name__ == "__main__":
    main()
