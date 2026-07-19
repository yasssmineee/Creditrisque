"""
run_phase3.py — Phase 3 : Credit Risk Models (POO native)
==========================================================
Point d'entrée unique. Toute la logique est dans ModelPipeline.
Lecture Feature Store / recovery depuis PostgreSQL — les modèles restent
sauvegardés en .joblib + MLflow (jamais en base), seules leurs métadonnées
sont tracées dans governance.model_training_runs.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

from credit_risk_models.data_split import split_retail, split_corporate
from engines.model_pipeline import ModelPipeline
from data_engineering import (
    managed_connection, start_run, complete_run, load_model_training_runs,
    read_feature_retail_snapshots, read_feature_corporate_snapshots,
    read_fact_defaults_recovery,
)

ROOT    = Path(__file__).resolve().parent
PROC    = ROOT / "data" / "processed"
MODELS  = PROC / "models"


def _build_model_training_records(pipeline: ModelPipeline) -> list[dict]:
    """Mêmes 5 modèles que ModelInventory (cf. model_pipeline._log_to_governance) —
    binaires .joblib inchangés, seules les métadonnées vont en Postgres."""
    pd_retail, pd_corp, lgd = pipeline.pd_retail, pipeline.pd_corporate, pipeline.lgd
    return [
        {
            "model_name": "PD_Retail_LR", "segment": "RETAIL",
            "algorithm": "LogisticRegression", "role": "champion",
            "metrics": pd_retail.metrics_.get("lr", {}),
            "artifact_path": str(MODELS / "pd_engine_retail.joblib"),
        },
        {
            "model_name": "PD_Retail_XGBoost", "segment": "RETAIL",
            "algorithm": "XGBoost_Optuna", "role": "challenger",
            "metrics": pd_retail.metrics_.get("xgb", {}),
            "artifact_path": str(MODELS / "pd_engine_retail.joblib"),
        },
        {
            "model_name": "PD_Corporate_LightGBM", "segment": "CORPORATE",
            "algorithm": "LightGBM_Optuna", "role": "champion",
            "metrics": pd_corp.metrics_.get("lgbm", {}),
            "artifact_path": str(MODELS / "pd_engine_corporate.joblib"),
        },
        {
            "model_name": "PD_Corporate_XGBoost", "segment": "CORPORATE",
            "algorithm": "XGBoost_Optuna", "role": "challenger",
            "metrics": pd_corp.metrics_.get("xgb", {}),
            "artifact_path": str(MODELS / "pd_engine_corporate.joblib"),
        },
        {
            "model_name": "LGD_Model", "segment": "ALL",
            "algorithm": lgd.champion_, "role": "production",
            "metrics": lgd.metrics_.get(lgd.champion_, {}),
            "artifact_path": str(MODELS / "lgd_engine.joblib"),
        },
    ]


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase3")

    try:
        n_models = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_models)


def _run(run_id: int) -> int:
    print("Chargement des données (PostgreSQL) ...")
    with managed_connection() as conn:
        retail_fs   = read_feature_retail_snapshots(conn)
        corp_fs     = read_feature_corporate_snapshots(conn)
        recovery_df = read_fact_defaults_recovery(conn)

    retail_split = split_retail(retail_fs)
    corp_split   = split_corporate(corp_fs)

    pipeline = ModelPipeline(n_optuna=50, calib_method="both", random_state=42)
    pipeline.fit(retail_split, corp_split, recovery_df, retail_fs)
    pipeline.save(MODELS)

    records = _build_model_training_records(pipeline)
    with managed_connection() as conn:
        n_models = load_model_training_runs(conn, run_id, records)
    print(f"\ngovernance.model_training_runs : {n_models} modèles tracés (run_id={run_id})")

    return n_models


if __name__ == "__main__":
    main()
