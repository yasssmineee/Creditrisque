"""
run_phase5.py — Phase 5 : IFRS 9 Engine
=========================================

Calcule l'ECL IFRS 9 pour tout le portefeuille :
  1. Survival Analysis (Kaplan-Meier + Cox PH → Lifetime PD)
  2. SICR Engine (staging Retail + Corporate)
  3. IFRS 9 Engine (ECL Stage 1/2/3)
  4. Résumé portefeuille + matrice de migration

Lecture staging.*/features.* depuis PostgreSQL ; écriture
risk.fact_ifrs9_ecl / risk.fact_ifrs9_km_curves (DQ Gate inclus).
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import numpy as np
import mlflow

from engines.model_pipeline import ModelPipeline
from engines.survival_engine import SurvivalEngine
from engines.sicr_engine import SICREngine
from engines.ifrs9_engine import IFRS9Engine
from credit_risk_models.data_split import (
    split_retail, split_corporate,
    RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS,
)
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_feature_retail_snapshots, read_feature_corporate_snapshots,
    read_fact_credit_accounts, read_fact_monthly_dpd_panel, read_fact_quarterly_rating_panel,
    load_fact_ifrs9_ecl, load_fact_ifrs9_km_curves,
)

ROOT   = Path(__file__).resolve().parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase5")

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
    print("=" * 65)
    print("PHASE 5 — IFRS 9 Engine (SICR + ECL + Survival Analysis)")
    print("=" * 65)

    # ── Chargement ─────────────────────────────────────────────
    print("\n[1/6] Chargement des données (PostgreSQL) et du pipeline Phase 3 ...")
    pipeline = ModelPipeline.load(MODELS)

    with managed_connection() as conn:
        retail_fs    = read_feature_retail_snapshots(conn)
        corp_fs      = read_feature_corporate_snapshots(conn)
        retail_accs  = read_fact_credit_accounts(conn, segment="RETAIL")
        corp_accs    = read_fact_credit_accounts(conn, segment="CORPORATE")
        retail_panel = read_fact_monthly_dpd_panel(conn)
        corp_panel   = read_fact_quarterly_rating_panel(conn)

    # Snapshot le plus récent pour le calcul ECL
    snap_retail = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()].copy()
    snap_corp   = corp_fs[corp_fs["snapshot_age"] == corp_fs["snapshot_age"].max()].copy()
    print(f"  Retail snapshot : âge {snap_retail['snapshot_age'].iloc[0]} mois, {len(snap_retail):,} comptes")
    print(f"  Corporate snapshot : âge {snap_corp['snapshot_age'].iloc[0]} trimestres, {len(snap_corp):,} comptes")

    # ── MLflow ─────────────────────────────────────────────────
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
    mlflow.set_experiment("credit_risk_uemoa_phase5")

    with mlflow.start_run(run_name="phase5_ifrs9"):

        # ── Survival Analysis Retail ───────────────────────────
        print("\n[2/6] Survival Analysis — RETAIL (Kaplan-Meier + Cox PH)")
        survival_data_r = SurvivalEngine.build_survival_data(
            retail_panel, retail_accs, segment="RETAIL"
        )
        print(f"  Données survie Retail : {len(survival_data_r):,} comptes, "
              f"{survival_data_r['event'].sum():,} défauts "
              f"({survival_data_r['event'].mean():.2%})")

        survival_retail = SurvivalEngine(segment="RETAIL", penalizer=0.1)
        survival_retail.fit(survival_data_r)

        mlflow.log_metric("retail_km_median_survival", survival_retail.median_survival_)
        mlflow.log_metric("retail_cox_c_index", survival_retail.metadata_.get("c_index", 0))

        # ── Survival Analysis Corporate ────────────────────────
        print("\n[3/6] Survival Analysis — CORPORATE (Kaplan-Meier + Cox PH)")
        survival_data_c = SurvivalEngine.build_survival_data(
            corp_panel, corp_accs, segment="CORPORATE"
        )
        print(f"  Données survie Corporate : {len(survival_data_c):,} comptes, "
              f"{survival_data_c['event'].sum():,} défauts "
              f"({survival_data_c['event'].mean():.2%})")

        survival_corp = SurvivalEngine(segment="CORPORATE", penalizer=0.1)
        survival_corp.fit(survival_data_c)

        mlflow.log_metric("corp_km_median_survival", survival_corp.median_survival_)
        mlflow.log_metric("corp_cox_c_index", survival_corp.metadata_.get("c_index", 0))

        # ── SICR Engine ────────────────────────────────────────
        print("\n[4/6] SICR Engine — Staging IFRS 9")
        sicr_retail    = SICREngine(segment="RETAIL")
        sicr_corporate = SICREngine(segment="CORPORATE")
        sicr_retail.fit(snap_retail)
        sicr_corporate.fit(snap_corp)

        dist_r = sicr_retail.stage_distribution(snap_retail)
        dist_c = sicr_corporate.stage_distribution(snap_corp)
        print("\n  Distribution Stages — RETAIL :")
        print(dist_r.to_string(index=False))
        print("\n  Distribution Stages — CORPORATE :")
        print(dist_c.to_string(index=False))

        for _, row in dist_r.iterrows():
            mlflow.log_metric(f"retail_stage{int(row['stage'])}_pct", row["pct"])
        for _, row in dist_c.iterrows():
            mlflow.log_metric(f"corp_stage{int(row['stage'])}_pct", row["pct"])

        # ── IFRS 9 ECL ────────────────────────────────────────
        print("\n[5/6] Calcul ECL IFRS 9 (Stage 1/2/3)")
        ifrs9 = IFRS9Engine(
            pd_retail       = pipeline.pd_retail,
            pd_corporate    = pipeline.pd_corporate,
            lgd_engine      = pipeline.lgd,
            ead_engine      = pipeline.ead,
            sicr_retail     = sicr_retail,
            sicr_corporate  = sicr_corporate,
            survival_retail = survival_retail,
            survival_corp   = survival_corp,
        )
        ifrs9.fit(snap_retail)

        ecl_df = ifrs9.compute_ecl(snap_retail, snap_corp)
        summary = ifrs9.portfolio_summary(ecl_df)

        print(f"\n  ECL total          : {summary['ecl_total_xof']/1e9:.2f} Mds XOF")
        print(f"  EAD total          : {summary['ead_total_xof']/1e9:.2f} Mds XOF")
        print(f"  Coverage ratio     : {summary['coverage_ratio']:.2%}")
        print(f"  Stage 1 (Sain)     : {summary['stage1_n']:,} comptes ({summary['stage1_pct']:.1f}%)")
        print(f"  Stage 2 (SICR)     : {summary['stage2_n']:,} comptes ({summary['stage2_pct']:.1f}%)")
        print(f"  Stage 3 (Défaut)   : {summary['stage3_n']:,} comptes ({summary['stage3_pct']:.1f}%)")

        mlflow.log_metric("ecl_total_mxof",    summary["ecl_total_xof"] / 1e6)
        mlflow.log_metric("ead_total_mxof",     summary["ead_total_xof"] / 1e6)
        mlflow.log_metric("coverage_ratio",     summary["coverage_ratio"])
        mlflow.log_metric("stage1_pct",         summary["stage1_pct"])
        mlflow.log_metric("stage2_pct",         summary["stage2_pct"])
        mlflow.log_metric("stage3_pct",         summary["stage3_pct"])

        # ── Sauvegarde ─────────────────────────────────────────
        print("\n[6/6] DQ Gate + Chargement PostgreSQL (risk) ...")
        ecl_df.to_parquet(PROC / "ifrs9_ecl_results.parquet", index=False)

        km_r = survival_retail.get_km_curve()
        km_c = survival_corp.get_km_curve()
        km_r["segment"] = "RETAIL"
        km_c["segment"] = "CORPORATE"
        km_all = pd.concat([km_r, km_c], ignore_index=True)
        km_all.to_parquet(PROC / "ifrs9_km_curves.parquet", index=False)

        with managed_connection() as conn:
            enforce_dq_gate(conn, run_id, "phase5", ecl_df, "risk.fact_ifrs9_ecl",
                             key_cols=["account_id"],
                             required_cols=["account_id", "segment", "stage", "pd_used", "ecl_xof"])
            enforce_dq_gate(conn, run_id, "phase5", km_all, "risk.fact_ifrs9_km_curves",
                             key_cols=["segment", "time"],
                             required_cols=["segment", "time"])
            n_ecl = load_fact_ifrs9_ecl(conn, run_id, ecl_df)
            n_km  = load_fact_ifrs9_km_curves(conn, run_id, km_all)
        n_loaded = n_ecl + n_km
        print(f"  risk.fact_ifrs9_ecl        : {n_ecl:,} lignes")
        print(f"  risk.fact_ifrs9_km_curves  : {n_km:,} lignes")

        # Engines
        survival_retail.save(MODELS / "survival_engine_retail.joblib")
        survival_corp.save(MODELS / "survival_engine_corporate.joblib")
        sicr_retail.save(MODELS / "sicr_engine_retail.joblib")
        sicr_corporate.save(MODELS / "sicr_engine_corporate.joblib")
        ifrs9.save(MODELS / "ifrs9_engine.joblib")

        # Résumé JSON
        summary_full = {
            "ecl_summary":      summary,
            "survival_retail":  survival_retail.summary(),
            "survival_corp":    survival_corp.summary(),
            "sicr_thresholds":  {
                "retail":    sicr_retail.thresholds_,
                "corporate": sicr_corporate.thresholds_,
            },
            "stage_distribution": {
                "retail":    dist_r.to_dict("records"),
                "corporate": dist_c.to_dict("records"),
            },
        }
        (LOGS / "phase5_summary.json").write_text(
            json.dumps(summary_full, indent=2, ensure_ascii=False, default=str)
        )
        mlflow.log_artifact(str(LOGS / "phase5_summary.json"), artifact_path="ifrs9")

        # Gouvernance
        try:
            from governance import AuditTrail, EventType, DataLineage
            audit   = AuditTrail(LOGS / "audit_trail.jsonl")
            lineage = DataLineage(LOGS / "data_lineage.jsonl")
            audit.log("system:phase5", EventType.MODEL_TRAINING,
                      "engines.ifrs9_engine",
                      {"ecl_total_mxof": summary["ecl_total_xof"]/1e6,
                       "n_accounts": summary["n_accounts"],
                       "coverage_ratio": summary["coverage_ratio"]})
            lineage.register(
                dataset_name="risk.fact_ifrs9_ecl",
                dataset_version_hash="phase5_v1",
                source_type="derived",
                transformation="SICR + Survival Analysis + ECL Stage 1/2/3",
                module="run_phase5",
                parents=[
                    {"dataset_name": "features.feature_retail_snapshots"},
                    {"dataset_name": "features.feature_corporate_snapshots"},
                    {"dataset_name": "pd_engine_retail.joblib"},
                    {"dataset_name": "lgd_engine.joblib"},
                ],
                row_count=len(ecl_df), column_count=len(ecl_df.columns),
            )
            print("  [GOV] AuditTrail ✅  DataLineage ✅")
        except Exception as e:
            print(f"  [GOV] Non disponible : {e}")

    print("\n" + "=" * 65)
    print("BILAN PHASE 5 — IFRS 9 ENGINE")
    print("=" * 65)
    print(f"  ECL total     : {summary['ecl_total_xof']/1e9:.3f} Mds XOF")
    print(f"  Coverage      : {summary['coverage_ratio']:.2%}")
    print(f"  Stage 1       : {summary['stage1_n']:,} comptes")
    print(f"  Stage 2       : {summary['stage2_n']:,} comptes")
    print(f"  Stage 3       : {summary['stage3_n']:,} comptes")
    print(f"  Survie Retail : médiane {survival_retail.median_survival_:.0f} mois")
    print(f"  C-index Cox   : {survival_retail.metadata_.get('c_index', 0):.4f}")
    print("=" * 65)

    return n_loaded


if __name__ == "__main__":
    main()
