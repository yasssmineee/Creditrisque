"""
pipeline_connector.py — Pipeline Connector (Batch + Online)
===========================================================
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


class PipelineConnector:
    """Connecteur batch/online vers les engines Phase 1-8."""

    def __init__(self, pd_retail=None, pd_corporate=None, lgd_engine=None,
                 ead_engine=None, prof_engine=None, decision_engine=None,
                 shap_retail=None, shap_corporate=None):
        self.pd_retail       = pd_retail
        self.pd_corporate    = pd_corporate
        self.lgd_engine      = lgd_engine
        self.ead_engine      = ead_engine
        self.prof_engine     = prof_engine
        self.decision_engine = decision_engine
        self.shap_retail     = shap_retail
        self.shap_corporate  = shap_corporate

    @classmethod
    def load_engines(cls) -> "PipelineConnector":
        import sys; sys.path.append(str(ROOT / "src"))
        MODELS = ROOT / "data" / "processed" / "models"
        from engines.model_pipeline import ModelPipeline
        from engines.profitability_engine import ProfitabilityEngine
        from engines.decision_engine import DecisionEngine
        from engines.shap_engine import SHAPEngine
        pipeline = ModelPipeline.load(MODELS)
        prof     = ProfitabilityEngine.load(MODELS / "profitability_engine.joblib")
        decision = DecisionEngine.load(MODELS / "decision_engine.joblib")
        shap_r = shap_c = None
        try:
            shap_r = SHAPEngine.load(MODELS / "shap_engine_retail.joblib")
            shap_c = SHAPEngine.load(MODELS / "shap_engine_corporate.joblib")
        except Exception:
            pass
        return cls(pd_retail=pipeline.pd_retail, pd_corporate=pipeline.pd_corporate,
                   lgd_engine=pipeline.lgd, ead_engine=pipeline.ead, prof_engine=prof,
                   decision_engine=decision, shap_retail=shap_r, shap_corporate=shap_c)

    def score_online(
        self,
        client_id:   str,
        segment:     str,
        features_df: pd.DataFrame,
        annual_rate: float = 0.145,
        stage:       int = 1,
        concentration: float = 0.0,
    ) -> dict:
        """Score un client individuel en temps réel."""
        import sys; sys.path.append(str(ROOT / "src"))
        from credit_risk_models.data_split import RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS

        feat_cols = RETAIL_FEATURE_COLS if segment == "RETAIL" else CORPORATE_FEATURE_COLS
        pd_engine = self.pd_retail if segment == "RETAIL" else self.pd_corporate
        X_feat    = features_df[[c for c in feat_cols if c in features_df.columns]].fillna(0)

        # Compléter les colonnes manquantes
        for col in feat_cols:
            if col not in X_feat.columns:
                X_feat[col] = 0.0
        X_feat = X_feat[feat_cols]

        pd_val = float(pd_engine.predict_proba(X_feat)[0])

        ratio_c = float(features_df.get("ratio_couverture", pd.Series([0.8])).iloc[0]
                        if "ratio_couverture" in features_df.columns else 0.8)
        lgd_in  = pd.DataFrame({"ratio_couverture": [ratio_c], "type_garantie": ["caution"]})
        lgd     = float(self.lgd_engine.predict(lgd_in)[0])

        if not self.ead_engine.is_fitted_:
            self.ead_engine.fit(features_df)
        ead     = float(self.ead_engine.predict(features_df)[0])
        ecl     = pd_val * lgd * ead
        raroc   = self.prof_engine.compute_raroc(ead, annual_rate, pd_val, lgd)
        taux_s  = self.prof_engine.compute_pricing(pd_val, lgd)

        decision_record = None
        if self.decision_engine and self.decision_engine.is_fitted_:
            decision_record = self.decision_engine.decide(
                client_id, features_df, segment, annual_rate, concentration, stage
            )

        shap_eng = self.shap_retail if segment == "RETAIL" else self.shap_corporate
        shap_top = []
        if shap_eng and shap_eng.is_fitted_:
            try:
                ex = shap_eng.explain_one(client_id, X_feat, pd_engine)
                shap_top = ex.get("top_risk_factors", [])[:5]
            except Exception:
                pass

        return {
            "client_id": client_id, "segment": segment,
            "timestamp": datetime.now().isoformat(),
            "scores": {
                "pd": round(pd_val, 6), "lgd": round(lgd, 4),
                "ead_xof": round(ead), "ecl_xof": round(ecl),
                "raroc": round(raroc, 4), "taux_suggere": round(taux_s, 4),
            },
            "decision": {
                "decision":    decision_record.decision if decision_record else "N/A",
                "label":       decision_record.decision_label if decision_record else "N/A",
                "conditions":  decision_record.conditions if decision_record else [],
                "explanation": decision_record.explanation_text if decision_record else "",
            },
            "shap_top_factors": shap_top,
        }

    def score_batch(self, retail_fs: pd.DataFrame, corp_fs: pd.DataFrame | None = None) -> pd.DataFrame:
        """Score le portefeuille complet en batch."""
        import sys; sys.path.append(str(ROOT / "src"))
        from credit_risk_models.data_split import RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        results = []

        for seg, fs, feat_cols, pd_eng in [
            ("RETAIL",    retail_fs, RETAIL_FEATURE_COLS,    self.pd_retail),
            ("CORPORATE", corp_fs,   CORPORATE_FEATURE_COLS, self.pd_corporate),
        ]:
            if fs is None or len(fs) == 0:
                continue
            X     = fs[[c for c in feat_cols if c in fs.columns]].fillna(0)
            for col in feat_cols:
                if col not in X.columns: X[col] = 0.0
            X = X[feat_cols]

            pd_v  = pd_eng.predict_proba(X)
            lgd_in= pd.DataFrame({"ratio_couverture": fs.get("ratio_couverture",
                                   pd.Series(0.8, index=fs.index)).values,
                                   "type_garantie": ["caution"]*len(fs)})
            lgd   = self.lgd_engine.predict(lgd_in)
            if not self.ead_engine.is_fitted_: self.ead_engine.fit(fs)
            ead   = self.ead_engine.predict(fs)
            ecl   = pd_v * lgd * ead

            results.append(pd.DataFrame({
                "account_id": fs.get("account_id", pd.Series(range(len(fs)))).values,
                "segment": seg, "pd_cal": pd_v, "lgd": lgd, "ead_xof": ead, "ecl_xof": ecl,
            }))

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
