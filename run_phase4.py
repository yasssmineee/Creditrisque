"""
run_phase4.py — Phase 4 : Explainability Layer (SHAP)
======================================================

Calcule les SHAP values globales et individuelles
pour tous les modèles PD (champion + challengers).

Architecture :
  SHAPEngine Retail    → LR + XGBoost
  SHAPEngine Corporate → LightGBM + XGBoost + LR

Lecture Feature Store depuis PostgreSQL ; écriture
risk.fact_shap_global / risk.fact_shap_decisions (DQ Gate inclus).
Parquets conservés comme trace locale (mêmes fichiers qu'avant).
"""

import sys, json, uuid
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import numpy as np
import mlflow

from engines.model_pipeline import ModelPipeline
from engines.shap_engine import SHAPEngine
from credit_risk_models.data_split import (
    split_retail, split_corporate,
    RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
)
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_feature_retail_snapshots, read_feature_corporate_snapshots,
    load_fact_shap_global, load_fact_shap_decisions,
)

ROOT   = Path(__file__).resolve().parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"


def _shap_wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme le format large (feature_N/shap_N/feature_val_N) en format long
    pour risk.fact_shap_decisions — une ligne par (compte, feature)."""
    rows = []
    ts = pd.Timestamp.now()
    for _, row in df.iterrows():
        decision_id = str(uuid.uuid4())
        n = 1
        while f"feature_{n}" in row.index:
            rows.append({
                "decision_id":   decision_id,
                "account_id":    row["account_id"],
                "segment":       row["segment"],
                "algo":          row["algo"],
                "model_name":    f"{row['segment']}_{row['algo']}",
                "feature_name":  row[f"feature_{n}"],
                "shap_value":    float(row[f"shap_{n}"]),
                "feature_value": float(row.get(f"feature_val_{n}", 0.0)),
                "prediction":    float(row["pd_calibree"]),
                "rank":          n,
                "timestamp":     ts,
            })
            n += 1
    return pd.DataFrame(rows)


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase4")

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
    print("PHASE 4 — Explainability Layer (SHAP)")
    print("=" * 65)

    # ── Chargement données + engines ─────────────────────────
    print("\n[1/5] Chargement du pipeline Phase 3 ...")
    pipeline = ModelPipeline.load(MODELS)

    with managed_connection() as conn:
        retail_fs = read_feature_retail_snapshots(conn)
        corp_fs   = read_feature_corporate_snapshots(conn)

    retail_split = split_retail(retail_fs)
    corp_split   = split_corporate(corp_fs)

    X_train_r = retail_split["X_train"]
    X_test_r  = retail_split["X_test"]
    y_test_r  = retail_split["y_test"]

    X_train_c = corp_split["X_train"].fillna(0)
    X_test_c  = corp_split["X_test"].fillna(0)
    y_test_c  = corp_split["y_test"]

    # ── MLflow ─────────────────────────────────────────────────
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
    mlflow.set_experiment("credit_risk_uemoa_phase4")

    with mlflow.start_run(run_name="phase4_shap"):

        # ── SHAP Retail ────────────────────────────────────────
        print("\n[2/5] SHAP Engine — RETAIL")
        shap_retail = SHAPEngine(n_background=100, top_n=10)
        shap_retail.fit(
            pd_engine    = pipeline.pd_retail,
            X_background = X_train_r,
            X_explain    = X_test_r,
            y_explain    = y_test_r,
        )

        global_retail = pd.concat(list(shap_retail.shap_values_global_.values()), ignore_index=True)
        global_retail.to_parquet(PROC / "shap_global_retail.parquet", index=False)
        print(f"  ✅ SHAP global Retail sauvegardé ({len(global_retail)} lignes)")

        print("  Calcul SHAP individuel (50 comptes Retail) ...")
        sample_r = X_test_r.sample(n=50, random_state=42)
        acc_ids_r = [f"RETAIL_{i:05d}" for i in range(50)]
        shap_ind_retail = shap_retail.explain_batch(
            sample_r, pipeline.pd_retail, account_ids=acc_ids_r
        )
        shap_ind_retail.to_parquet(PROC / "shap_individual_retail_sample.parquet", index=False)
        print(f"  ✅ SHAP individuel Retail ({len(shap_ind_retail)} comptes)")

        for key, df in shap_retail.shap_values_global_.items():
            top3 = df.head(3)["feature"].tolist()
            mlflow.log_param(f"shap_{key.lower()}_top3", str(top3))

        # ── SHAP Corporate ─────────────────────────────────────
        print("\n[3/5] SHAP Engine — CORPORATE")
        shap_corp = SHAPEngine(n_background=100, top_n=10)
        shap_corp.fit(
            pd_engine    = pipeline.pd_corporate,
            X_background = X_train_c,
            X_explain    = X_test_c,
            y_explain    = y_test_c,
        )

        global_corp = pd.concat(list(shap_corp.shap_values_global_.values()), ignore_index=True)
        global_corp.to_parquet(PROC / "shap_global_corporate.parquet", index=False)
        print(f"  ✅ SHAP global Corporate sauvegardé ({len(global_corp)} lignes)")

        print("  Calcul SHAP individuel (30 comptes Corporate) ...")
        sample_c = X_test_c.sample(n=30, random_state=42)
        acc_ids_c = [f"CORP_{i:05d}" for i in range(30)]
        shap_ind_corp = shap_corp.explain_batch(
            sample_c, pipeline.pd_corporate, account_ids=acc_ids_c
        )
        shap_ind_corp.to_parquet(PROC / "shap_individual_corporate_sample.parquet", index=False)
        print(f"  ✅ SHAP individuel Corporate ({len(shap_ind_corp)} comptes)")

        # ── DQ Gate + Chargement PostgreSQL ────────────────────
        print("\n[4/5] DQ Gate + Chargement PostgreSQL (risk) ...")
        global_all = pd.concat([global_retail, global_corp], ignore_index=True)
        decisions_long = pd.concat([
            _shap_wide_to_long(shap_ind_retail),
            _shap_wide_to_long(shap_ind_corp),
        ], ignore_index=True)

        with managed_connection() as conn:
            enforce_dq_gate(conn, run_id, "phase4", global_all, "risk.fact_shap_global",
                             key_cols=["segment", "algo", "feature"],
                             required_cols=["segment", "algo", "feature", "shap_mean_abs"])
            enforce_dq_gate(conn, run_id, "phase4", decisions_long, "risk.fact_shap_decisions",
                             key_cols=["decision_id", "feature_name"],
                             required_cols=["decision_id", "account_id", "feature_name", "shap_value"])
            n_global = load_fact_shap_global(conn, run_id, global_all)
            n_decisions = load_fact_shap_decisions(conn, run_id, decisions_long)
        n_loaded = n_global + n_decisions
        print(f"  risk.fact_shap_global     : {n_global:,} lignes")
        print(f"  risk.fact_shap_decisions  : {n_decisions:,} lignes")

        # ── Sauvegarde engines SHAP ────────────────────────────
        print("\n[5/5] Sauvegarde des engines SHAP ...")
        shap_retail.save(MODELS / "shap_engine_retail.joblib")
        shap_corp.save(MODELS / "shap_engine_corporate.joblib")

        summary = {
            "retail": {
                "models_explained": list(shap_retail.explainers_.keys()),
                "top_features_champion": (
                    shap_retail.shap_values_global_
                    .get(f"RETAIL_{pipeline.pd_retail.champion_}", pd.DataFrame())
                    .head(10)[["feature","shap_mean_abs"]]
                    .to_dict("records")
                ),
            },
            "corporate": {
                "models_explained": list(shap_corp.explainers_.keys()),
                "top_features_champion": (
                    shap_corp.shap_values_global_
                    .get(f"CORPORATE_{pipeline.pd_corporate.champion_}", pd.DataFrame())
                    .head(10)[["feature","shap_mean_abs"]]
                    .to_dict("records")
                ),
            },
        }
        (LOGS / "shap_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )

        # ── Gouvernance ───────────────────────────────────────
        print("[GOV] Gouvernance SHAP ...")
        from governance import hash_dataframe
        shap_retail.log_governance(
            segment="RETAIL",
            input_hash=hash_dataframe(retail_split["train_df"]),
            output_hash=str(len(global_retail)),
        )
        shap_corp.log_governance(
            segment="CORPORATE",
            input_hash=hash_dataframe(corp_split["train_df"]),
            output_hash=str(len(global_corp)),
        )

        mlflow.log_metric("n_retail_accounts_explained", len(shap_ind_retail))
        mlflow.log_metric("n_corporate_accounts_explained", len(shap_ind_corp))
        mlflow.log_param("n_background", 100)
        mlflow.log_param("top_n", 10)
        mlflow.log_artifact(str(LOGS / "shap_summary.json"), artifact_path="shap")

    # ── Bilan ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("BILAN PHASE 4 — EXPLAINABILITY LAYER")
    print("=" * 65)
    print(f"\nRetail — Top 10 features ({pipeline.pd_retail.champion_.upper()}) :")
    champion_r = f"RETAIL_{pipeline.pd_retail.champion_}"
    if champion_r in shap_retail.shap_values_global_:
        print(shap_retail.shap_values_global_[champion_r]
              .head(10)[["rank","feature","shap_mean_abs"]]
              .to_string(index=False))

    print(f"\nCorporate — Top 10 features ({pipeline.pd_corporate.champion_.upper()}) :")
    champion_c = f"CORPORATE_{pipeline.pd_corporate.champion_}"
    if champion_c in shap_corp.shap_values_global_:
        print(shap_corp.shap_values_global_[champion_c]
              .head(10)[["rank","feature","shap_mean_abs"]]
              .to_string(index=False))
    print("=" * 65)

    return n_loaded


if __name__ == "__main__":
    main()
