"""
model_pipeline.py — ModelPipeline : Orchestrateur Phase 3
===========================================================

Orchestre PDEngine (Retail + Corporate), LGDEngine, EADEngine.
Connecte automatiquement tous les engines à la gouvernance :

    PDEngine.fit()
        → MLflow run (metrics + params + artifacts)
        → AuditTrail (MODEL_TRAINING)
        → ModelInventory (register_model)
        → DataLineage (register)

Architecture de gouvernance à deux niveaux :
    MLflow         → registre technique/expérimental
                     (metrics, params, artifacts, runs)
    ModelInventory → registre bancaire officiel
                     (validation indépendante, rôles, statut)

Les deux coexistent avec des responsabilités distinctes.
"""

from __future__ import annotations
import json
from pathlib import Path
from datetime import date
import tempfile

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from engines.base_engine import BaseEngine
from engines.pd_engine import PDEngine
from engines.lgd_engine import LGDEngine
from engines.ead_engine import EADEngine

ROOT = Path(__file__).resolve().parent.parent.parent


class ModelPipeline:
    """Orchestrateur complet Phase 3."""

    def __init__(
        self,
        n_optuna:     int = 50,
        calib_method: str = "both",
        random_state: int = 42,
        mlflow_experiment: str = "credit_risk_uemoa_phase3",
    ):
        self.n_optuna          = n_optuna
        self.calib_method      = calib_method
        self.random_state      = random_state
        self.mlflow_experiment = mlflow_experiment

        self.pd_retail    = PDEngine(segment="RETAIL",    calib_method=calib_method,
                                     n_optuna=n_optuna,  random_state=random_state)
        self.pd_corporate = PDEngine(segment="CORPORATE", calib_method=calib_method,
                                     n_optuna=n_optuna,  random_state=random_state)
        self.lgd = LGDEngine(segment="ALL", select_by="bic")
        self.ead = EADEngine(ccf_bfr=0.75)
        self.is_fitted_ = False

    # ── Gouvernance helpers ────────────────────────────────────

    def _get_governance(self):
        """Charge les modules de gouvernance."""
        import sys
        sys.path.append(str(ROOT / "src"))
        from governance import AuditTrail, EventType, DataLineage, ModelInventory, ModelSegment, ModelStatus
        logs = ROOT / "logs"
        return (
            AuditTrail(logs / "audit_trail.jsonl"),
            DataLineage(logs / "data_lineage.jsonl"),
            ModelInventory(logs / "model_inventory.json"),
            EventType, ModelSegment, ModelStatus,
        )

    def _log_to_governance(
        self, audit, lineage, inventory,
        EventType, ModelSegment, ModelStatus,
        mlflow_run_id: str,
        retail_hash: str, corp_hash: str, recovery_hash: str,
    ) -> None:
        """Enregistre tous les modèles dans la gouvernance."""

        today = date.today().isoformat()

        # AuditTrail
        audit.log(
            "system:phase3",
            EventType.MODEL_TRAINING,
            "engines.model_pipeline",
            {
                "engines":       ["PDEngine_Retail", "PDEngine_Corporate", "LGDEngine", "EADEngine"],
                "mlflow_run_id": mlflow_run_id,
                "n_optuna":      self.n_optuna,
                "calib_method":  self.calib_method,
            },
        )

        # DataLineage
        lineage.register(
            dataset_name="trained_engines_phase3",
            dataset_version_hash=mlflow_run_id[:8],
            source_type="derived",
            transformation="POO native — PDEngine + LGDEngine + EADEngine",
            module="engines.model_pipeline",
            parents=[
                {"dataset_name": "feature_retail_snapshots.parquet",    "hash": retail_hash},
                {"dataset_name": "feature_corporate_snapshots.parquet", "hash": corp_hash},
                {"dataset_name": "fact_defaults_recovery.parquet",      "hash": recovery_hash},
            ],
            row_count=0, column_count=0,
        )

        # ModelInventory — 5 modèles
        registry_entries = [
            {
                "model_name":  "PD_Retail_LR",
                "algorithm":   "LogisticRegression",
                "segment":     ModelSegment.RETAIL,
                "role":        "champion",
                "auc":         self.pd_retail.metrics_.get("lr", {}).get("auc"),
                "brier":       self.pd_retail.metrics_.get("lr", {}).get("brier"),
                "ece":         self.pd_retail.metrics_.get("lr", {}).get("ece"),
                "notes":       f"Phase 3 POO — Champion Retail — entraîné le {today}",
            },
            {
                "model_name":  "PD_Retail_XGBoost",
                "algorithm":   "XGBoost_Optuna",
                "segment":     ModelSegment.RETAIL,
                "role":        "challenger",
                "auc":         self.pd_retail.metrics_.get("xgb", {}).get("auc"),
                "brier":       self.pd_retail.metrics_.get("xgb", {}).get("brier"),
                "ece":         self.pd_retail.metrics_.get("xgb", {}).get("ece"),
                "notes":       f"Phase 3 POO — Challenger Retail — entraîné le {today}",
            },
            {
                "model_name":  "PD_Corporate_LightGBM",
                "algorithm":   "LightGBM_Optuna",
                "segment":     ModelSegment.CORPORATE,
                "role":        "champion",
                "auc":         self.pd_corporate.metrics_.get("lgbm", {}).get("auc"),
                "brier":       self.pd_corporate.metrics_.get("lgbm", {}).get("brier"),
                "ece":         self.pd_corporate.metrics_.get("lgbm", {}).get("ece"),
                "notes":       f"Phase 3 POO — Champion Corporate — entraîné le {today}",
            },
            {
                "model_name":  "PD_Corporate_XGBoost",
                "algorithm":   "XGBoost_Optuna",
                "segment":     ModelSegment.CORPORATE,
                "role":        "challenger",
                "auc":         self.pd_corporate.metrics_.get("xgb", {}).get("auc"),
                "brier":       self.pd_corporate.metrics_.get("xgb", {}).get("brier"),
                "ece":         self.pd_corporate.metrics_.get("xgb", {}).get("ece"),
                "notes":       f"Phase 3 POO — Challenger Corporate — entraîné le {today}",
            },
            {
                "model_name":  "LGD_Model",
                "algorithm":   f"BetaRegression_champion" if self.lgd.champion_ == "beta" else "LinearRegression",
                "segment":     ModelSegment.ALL,
                "role":        "production",
                "notes":       f"Phase 3 POO — LGD champion={self.lgd.champion_} — entraîné le {today}",
            },
        ]

        for entry in registry_entries:
            record = inventory.register_model(
                model_name=entry["model_name"],
                model_version="2.0",
                model_family=entry["model_name"].split("_")[0],
                algorithm=entry["algorithm"],
                segment=entry["segment"],
                owner="data_science_team",
                training_data_hash=retail_hash if "Retail" in entry["model_name"] else corp_hash,
                mlflow_run_id=mlflow_run_id,
                notes=entry["notes"],
            )

    # ── Entraînement ───────────────────────────────────────────

    def fit(
        self,
        retail_split: dict,
        corp_split:   dict,
        recovery_df:  pd.DataFrame,
        retail_fs:    pd.DataFrame,
    ) -> "ModelPipeline":

        print("=" * 65)
        print("MODEL PIPELINE — Phase 3 (POO native + Gouvernance)")
        print("=" * 65)

        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
        mlflow.set_experiment(self.mlflow_experiment)

        # Hash des datasets pour la gouvernance
        from governance import hash_dataframe
        retail_hash   = hash_dataframe(retail_split["train_df"])
        corp_hash     = hash_dataframe(corp_split["train_df"])
        recovery_hash = hash_dataframe(recovery_df)

        with mlflow.start_run(run_name="phase3_full_pipeline") as run:
            mlflow_run_id = run.info.run_id

            # ── Params globaux ─────────────────────────────────
            mlflow.log_param("n_optuna",      self.n_optuna)
            mlflow.log_param("calib_method",  self.calib_method)
            mlflow.log_param("random_state",  self.random_state)
            mlflow.log_param("pipeline_version", "2.0_poo_native")

            # ── PD Retail ──────────────────────────────────────
            print("\n[1/4] PD Engine — RETAIL")
            from credit_risk_models.data_split import RETAIL_FEATURE_COLS
            X_calib_r = retail_fs[retail_fs["snapshot_age"] == 12][RETAIL_FEATURE_COLS]
            y_calib_r = retail_fs[retail_fs["snapshot_age"] == 12]["label_default_12m"]

            self.pd_retail.fit(
                X_train=retail_split["X_train"], y_train=retail_split["y_train"],
                X_calib=X_calib_r,              y_calib=y_calib_r,
                X_test=retail_split["X_test"],  y_test=retail_split["y_test"],
            )

            for algo, m in self.pd_retail.metrics_.items():
                pfx = f"retail_{algo}"
                mlflow.log_metric(f"{pfx}_auc",   round(m["auc"],   4))
                mlflow.log_metric(f"{pfx}_gini",  round(m["gini"],  4))
                mlflow.log_metric(f"{pfx}_ks",    round(m["ks"],    4))
                mlflow.log_metric(f"{pfx}_brier", round(m["brier"], 4))
                mlflow.log_metric(f"{pfx}_ece",   round(m["ece"],   4))
                mlflow.log_param(f"{pfx}_pd_moy_cal", round(m["pd_moy_cal"], 4))

            mlflow.log_param("retail_champion", self.pd_retail.champion_)
            mlflow.log_param("retail_algorithms", str(self.pd_retail.algos_))
            mlflow.log_param("retail_calib_method", self.calib_method)

            # ── PD Corporate ───────────────────────────────────
            print("\n[2/4] PD Engine — CORPORATE")
            from credit_risk_models.data_split import CORPORATE_FEATURE_COLS
            penultimate = corp_split["folds"][-2]
            X_calib_c   = corp_split["X"].iloc[penultimate["val_idx"]][CORPORATE_FEATURE_COLS]
            y_calib_c   = corp_split["y"].iloc[penultimate["val_idx"]]

            self.pd_corporate.fit(
                X_train=corp_split["X_train"], y_train=corp_split["y_train"],
                X_calib=X_calib_c,            y_calib=y_calib_c,
                X_test=corp_split["X_test"],  y_test=corp_split["y_test"],
            )

            for algo, m in self.pd_corporate.metrics_.items():
                pfx = f"corporate_{algo}"
                mlflow.log_metric(f"{pfx}_auc",   round(m["auc"],   4))
                mlflow.log_metric(f"{pfx}_gini",  round(m["gini"],  4))
                mlflow.log_metric(f"{pfx}_ks",    round(m["ks"],    4))
                mlflow.log_metric(f"{pfx}_brier", round(m["brier"], 4))
                mlflow.log_metric(f"{pfx}_ece",   round(m["ece"],   4))
                mlflow.log_param(f"{pfx}_pd_moy_cal", round(m["pd_moy_cal"], 4))

            mlflow.log_param("corporate_champion",      self.pd_corporate.champion_)
            mlflow.log_param("corporate_algorithms",    str(self.pd_corporate.algos_))
            mlflow.log_param("corporate_calib_method",  self.calib_method)

            # ── LGD ────────────────────────────────────────────
            print("\n[3/4] LGD Engine")
            self.lgd.fit(recovery_df, recovery_df["lgd_observed"])

            for model_name, m in self.lgd.metrics_.items():
                mlflow.log_metric(f"lgd_{model_name}_rmse", round(m["rmse"], 4))
                mlflow.log_metric(f"lgd_{model_name}_r2",   round(m["r2"],   4))
                mlflow.log_metric(f"lgd_{model_name}_bic",  round(m["bic"],  2))

            mlflow.log_param("lgd_champion",   self.lgd.champion_)
            mlflow.log_param("lgd_select_by",  self.lgd.select_by)

            # ── EAD ────────────────────────────────────────────
            print("\n[4/4] EAD Engine")
            self.ead.fit(retail_fs)
            ead_val = self.ead.validate(retail_fs)
            mlflow.log_metric("ead_pct_zero",  round(ead_val["pct_ead_zero"],  4))
            mlflow.log_metric("ead_mean_mxof", round(ead_val["ead_mean_xof"] / 1e6, 2))
            mlflow.log_param("ead_ccf_bfr", self.ead.ccf_bfr)

            # ── Artifacts MLflow ───────────────────────────────
            # Features list
            features_info = {
                "retail_features":    retail_split["X_train"].columns.tolist(),
                "corporate_features": corp_split["X_train"].columns.tolist(),
            }
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
                json.dump(features_info, f, indent=2)
                mlflow.log_artifact(f.name, artifact_path="features")

            # Résumé engines
            summary_data = {
                "pd_retail":    self.pd_retail.summary(),
                "pd_corporate": self.pd_corporate.summary(),
                "lgd":          self.lgd.summary(),
                "ead":          self.ead.summary(),
            }
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False, default=str)
                mlflow.log_artifact(f.name, artifact_path="summaries")

        # ── Gouvernance ────────────────────────────────────────
        print("\n[GOV] Connexion gouvernance ...")
        try:
            audit, lineage, inventory, EventType, ModelSegment, ModelStatus = self._get_governance()
            self._log_to_governance(
                audit, lineage, inventory,
                EventType, ModelSegment, ModelStatus,
                mlflow_run_id, retail_hash, corp_hash, recovery_hash,
            )
            print("  AuditTrail ✅  DataLineage ✅  ModelInventory ✅")
        except Exception as e:
            print(f"  Gouvernance non disponible ({e}) — MLflow seul actif")

        self.is_fitted_ = True
        self._print_summary()
        return self

    # ── Sauvegarde / Chargement ────────────────────────────────

    def save(self, output_dir: str | Path) -> None:
        if not self.is_fitted_:
            raise RuntimeError("Pipeline non entraîné.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.pd_retail.save(out / "pd_engine_retail.joblib")
        self.pd_corporate.save(out / "pd_engine_corporate.joblib")
        self.lgd.save(out / "lgd_engine.joblib")
        self.ead.save(out / "ead_engine.joblib")

        summary = {
            "pd_retail":    self.pd_retail.summary(),
            "pd_corporate": self.pd_corporate.summary(),
            "lgd":          self.lgd.summary(),
            "ead":          self.ead.summary(),
            "saved_at":     date.today().isoformat(),
        }
        (out / "pipeline_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )
        print(f"\nEngines sauvegardés dans {out.relative_to(ROOT)}/")

    @classmethod
    def load(cls, output_dir: str | Path) -> "ModelPipeline":
        out = Path(output_dir)
        pipeline = cls.__new__(cls)
        pipeline.pd_retail    = PDEngine.load(out / "pd_engine_retail.joblib")
        pipeline.pd_corporate = PDEngine.load(out / "pd_engine_corporate.joblib")
        pipeline.lgd          = LGDEngine.load(out / "lgd_engine.joblib")
        pipeline.ead          = EADEngine.load(out / "ead_engine.joblib")
        pipeline.is_fitted_   = True
        return pipeline

    def _print_summary(self) -> None:
        print("\n" + "=" * 65)
        print("BILAN PHASE 3 — MODEL PIPELINE")
        print("=" * 65)
        print(f"\nPD Retail — Champion : {self.pd_retail.champion_.upper()}")
        print(self.pd_retail.compare_algorithms()[
            ["algorithme","role","auc","brier","ece","pd_moy_cal","taux_reel"]
        ].to_string(index=False))
        print(f"\nPD Corporate — Champion : {self.pd_corporate.champion_.upper()}")
        print(self.pd_corporate.compare_algorithms()[
            ["algorithme","role","auc","brier","ece","pd_moy_cal","taux_reel"]
        ].to_string(index=False))
        print(f"\nLGD — Champion : {self.lgd.champion_.upper()}")
        print(self.lgd.compare_models()[["modele","role","rmse","r2","bic"]].to_string(index=False))
        print("\nEAD — formule mécanique validée ✅")
        print("=" * 65)
