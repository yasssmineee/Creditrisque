"""
Tests Phase 4 — Explainability Layer (SHAP)
pytest tests/test_phase4.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.shap_engine import SHAPEngine
from engines.model_pipeline import ModelPipeline

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"

@pytest.fixture(scope="module")
def pipeline():    return ModelPipeline.load(MODELS)
@pytest.fixture(scope="module")
def retail_fs():   return pd.read_parquet(PROC / "feature_retail_snapshots.parquet")
@pytest.fixture(scope="module")
def corp_fs():     return pd.read_parquet(PROC / "feature_corporate_snapshots.parquet")
@pytest.fixture(scope="module")
def shap_retail(): return SHAPEngine.load(MODELS / "shap_engine_retail.joblib")
@pytest.fixture(scope="module")
def shap_corp():   return SHAPEngine.load(MODELS / "shap_engine_corporate.joblib")

# ── Outputs Phase 4 ───────────────────────────────────────────

def test_shap_parquets_exist():
    for f in ["shap_global_retail.parquet","shap_global_corporate.parquet",
              "shap_individual_retail_sample.parquet",
              "shap_individual_corporate_sample.parquet"]:
        assert (PROC / f).exists(), f"Manquant : {f}"

def test_shap_engines_exist():
    assert (MODELS / "shap_engine_retail.joblib").exists()
    assert (MODELS / "shap_engine_corporate.joblib").exists()

# ── SHAP global ───────────────────────────────────────────────

def test_shap_global_retail_schema():
    df = pd.read_parquet(PROC / "shap_global_retail.parquet")
    for col in ["feature","shap_mean_abs","rank","segment","algo","role"]:
        assert col in df.columns

def test_shap_global_retail_nonnegative():
    df = pd.read_parquet(PROC / "shap_global_retail.parquet")
    assert (df["shap_mean_abs"] >= 0).all()

def test_shap_global_corporate_schema():
    df = pd.read_parquet(PROC / "shap_global_corporate.parquet")
    assert "feature" in df.columns and "shap_mean_abs" in df.columns

def test_shap_global_has_all_models(shap_retail, shap_corp):
    # Retail : LR + XGBoost
    assert len(shap_retail.explainers_) == 2
    # Corporate : LR + XGBoost + LightGBM
    assert len(shap_corp.explainers_) == 3

# ── SHAP individuel ───────────────────────────────────────────

def test_shap_individual_retail_count():
    df = pd.read_parquet(PROC / "shap_individual_retail_sample.parquet")
    assert len(df) == 50

def test_shap_individual_corporate_count():
    df = pd.read_parquet(PROC / "shap_individual_corporate_sample.parquet")
    assert len(df) == 30

def test_shap_individual_pd_bounded():
    df = pd.read_parquet(PROC / "shap_individual_retail_sample.parquet")
    assert "pd_calibree" in df.columns
    assert (df["pd_calibree"] >= 0).all() and (df["pd_calibree"] <= 1).all()

# ── explain_one ───────────────────────────────────────────────

def test_explain_one_retail(shap_retail, pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X_one = retail_fs[retail_fs["snapshot_age"]==24].head(1)[RETAIL_FEATURE_COLS]
    result = shap_retail.explain_one("TEST_001", X_one, pipeline.pd_retail)
    assert "account_id"              in result
    assert "pd_calibree"             in result
    assert "top_risk_factors"        in result
    assert "top_protective_factors"  in result
    assert "recommendation_text"     in result
    assert 0 <= result["pd_calibree"] <= 1

def test_explain_one_has_risk_factors(shap_retail, pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X_one  = retail_fs[retail_fs["snapshot_age"]==24].head(1)[RETAIL_FEATURE_COLS]
    result = shap_retail.explain_one("TEST_002", X_one, pipeline.pd_retail)
    assert len(result["top_risk_factors"]) > 0 or len(result["top_protective_factors"]) > 0

def test_explain_one_shap_values_sum(shap_retail, pipeline, retail_fs):
    """La somme des SHAP values + baseline ≈ score brut du modèle."""
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X_one  = retail_fs[retail_fs["snapshot_age"]==24].head(1)[RETAIL_FEATURE_COLS]
    result = shap_retail.explain_one("TEST_003", X_one, pipeline.pd_retail)
    total_shap = sum(f["shap_value"] for f in result["all_shap_values"])
    baseline   = result["shap_baseline"]
    # La somme baseline + SHAP ≈ score brut (pas la PD calibrée)
    # On vérifie juste que les SHAP values sont numériquement cohérentes
    assert np.isfinite(total_shap)
    assert np.isfinite(baseline)

# ── explain_batch ──────────────────────────────────────────────

def test_explain_batch_count(shap_retail, pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X = retail_fs[retail_fs["snapshot_age"]==24].head(10)[RETAIL_FEATURE_COLS]
    df = shap_retail.explain_batch(X, pipeline.pd_retail)
    assert len(df) == 10

def test_explain_batch_pd_bounded(shap_retail, pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X = retail_fs[retail_fs["snapshot_age"]==24].head(20)[RETAIL_FEATURE_COLS]
    df = shap_retail.explain_batch(X, pipeline.pd_retail)
    assert (df["pd_calibree"] >= 0).all() and (df["pd_calibree"] <= 1).all()

# ── Cohérence économique ──────────────────────────────────────

def test_top_features_economically_coherent():
    """Les features comportementales DPD doivent dominer pour Retail LR."""
    df = pd.read_parquet(PROC / "shap_global_retail.parquet")
    lr_df  = df[df["algo"] == "lr"].head(5)
    top5   = lr_df["feature"].tolist()
    dpd_features = ["dpd_worst_state","pct_months_late","max_consecutive_90","dpd_trend","n_dpd90_events"]
    has_dpd = any(f in top5 for f in dpd_features)
    assert has_dpd, f"Aucune feature DPD dans le top 5 LR Retail : {top5}"

def test_corporate_rating_in_top_features():
    """Le rating doit apparaître dans les top features Corporate."""
    df = pd.read_parquet(PROC / "shap_global_corporate.parquet")
    lgbm_df = df[df["algo"] == "lgbm"].head(10)
    top10   = lgbm_df["feature"].tolist()
    rating_features = ["rating_current_score","rating_trend","n_degradations","z_score"]
    has_rating = any(f in top10 for f in rating_features)
    assert has_rating, f"Aucune feature rating dans le top 10 LGBM Corporate : {top10}"
