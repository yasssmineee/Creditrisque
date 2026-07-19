"""
Tests Phase 5 — IFRS 9 Engine (SICR + Survival + ECL)
pytest tests/test_phase5.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.survival_engine import SurvivalEngine
from engines.sicr_engine import SICREngine
from engines.ifrs9_engine import IFRS9Engine
from engines.model_pipeline import ModelPipeline

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"


@pytest.fixture(scope="module")
def retail_fs():   return pd.read_parquet(PROC / "feature_retail_snapshots.parquet")
@pytest.fixture(scope="module")
def corp_fs():     return pd.read_parquet(PROC / "feature_corporate_snapshots.parquet")
@pytest.fixture(scope="module")
def ecl_df():      return pd.read_parquet(PROC / "ifrs9_ecl_results.parquet")
@pytest.fixture(scope="module")
def pipeline():    return ModelPipeline.load(MODELS)
@pytest.fixture(scope="module")
def survival_r():  return SurvivalEngine.load(MODELS / "survival_engine_retail.joblib")
@pytest.fixture(scope="module")
def survival_c():  return SurvivalEngine.load(MODELS / "survival_engine_corporate.joblib")
@pytest.fixture(scope="module")
def sicr_r():      return SICREngine.load(MODELS / "sicr_engine_retail.joblib")
@pytest.fixture(scope="module")
def sicr_c():      return SICREngine.load(MODELS / "sicr_engine_corporate.joblib")
@pytest.fixture(scope="module")
def ifrs9():       return IFRS9Engine.load(MODELS / "ifrs9_engine.joblib")


# ── Outputs ────────────────────────────────────────────────────

def test_ecl_parquet_exists():
    assert (PROC / "ifrs9_ecl_results.parquet").exists()

def test_km_curves_exist():
    assert (PROC / "ifrs9_km_curves.parquet").exists()

def test_engines_exist():
    for f in ["survival_engine_retail.joblib", "survival_engine_corporate.joblib",
              "sicr_engine_retail.joblib", "sicr_engine_corporate.joblib",
              "ifrs9_engine.joblib"]:
        assert (MODELS / f).exists(), f"Manquant : {f}"


# ── Survival Analysis ─────────────────────────────────────────

def test_survival_retail_fitted(survival_r):
    assert survival_r.is_fitted_
    assert survival_r.km_fitter_ is not None
    assert survival_r.cox_fitter_ is not None

def test_survival_corporate_fitted(survival_c):
    assert survival_c.is_fitted_
    assert survival_c.cox_fitter_ is not None

def test_survival_retail_c_index(survival_r):
    c_index = survival_r.metadata_.get("c_index", 0)
    # C-index > 0.5 = meilleur que l'aléatoire
    assert c_index > 0.50, f"C-index trop faible : {c_index}"

def test_survival_km_curve(survival_r):
    km = survival_r.get_km_curve()
    assert "time" in km.columns
    assert "survival_proba" in km.columns
    assert (km["survival_proba"] >= 0).all()
    assert (km["survival_proba"] <= 1).all()

def test_lifetime_pd_bounded(survival_r, retail_fs):
    cov_cols = [c for c in survival_r.covariates_ if c in retail_fs.columns]
    X = retail_fs.head(20)[cov_cols].fillna(0)
    pd_lt = survival_r.predict_lifetime_pd(X)
    assert (pd_lt >= 0).all() and (pd_lt <= 1).all()

def test_lifetime_pd_gt_pd12m(survival_r, pipeline, retail_fs):
    """Lifetime PD doit être ≥ PD 12 mois en moyenne."""
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    sample = retail_fs.head(50)
    cov_cols = [c for c in survival_r.covariates_ if c in sample.columns]
    X_cov  = sample[cov_cols].fillna(0)
    X_feat = sample[RETAIL_FEATURE_COLS].fillna(0)
    pd_lt  = survival_r.predict_lifetime_pd(X_cov)
    pd_12m = pipeline.pd_retail.predict_proba(X_feat)
    assert pd_lt.mean() >= pd_12m.mean(), "Lifetime PD < PD 12M en moyenne"


# ── SICR Engine ────────────────────────────────────────────────

def test_sicr_stages_valid(ecl_df):
    assert ecl_df["stage"].isin([1, 2, 3]).all()

def test_sicr_stage3_is_default_only(ecl_df):
    """Stage 3 seulement pour les comptes is_default=True."""
    stage3 = ecl_df[ecl_df["stage"] == 3]
    if len(stage3) > 0:
        assert stage3["is_default"].all()

def test_sicr_stage_distribution_sums_to_100(retail_fs, sicr_r):
    sicr_r.fit(retail_fs.head(100))
    dist = sicr_r.stage_distribution(retail_fs.head(100))
    assert abs(dist["pct"].sum() - 100.0) < 0.1

def test_sicr_retail_thresholds(sicr_r):
    assert sicr_r.thresholds_["dpd_threshold"] == 30
    assert sicr_r.thresholds_["late_rate_threshold"] == 0.20


# ── ECL ────────────────────────────────────────────────────────

def test_ecl_nonnegative(ecl_df):
    assert (ecl_df["ecl_xof"] >= 0).all()

def test_ecl_le_ead(ecl_df):
    """ECL ne peut pas dépasser EAD × 100%."""
    assert (ecl_df["ecl_xof"] <= ecl_df["ead_xof"] * 1.01).all()

def test_coverage_ratio_realistic(ecl_df):
    coverage = ecl_df["ecl_xof"].sum() / ecl_df["ead_xof"].sum()
    assert 0.01 <= coverage <= 0.30, f"Coverage ratio hors plage : {coverage:.2%}"

def test_ecl_schema(ecl_df):
    required = ["account_id","segment","stage","pd_12m","pd_lifetime",
                "pd_used","lgd","ead_xof","ecl_xof"]
    for col in required:
        assert col in ecl_df.columns, f"Colonne manquante : {col}"

def test_pd_used_stage1_is_pd12m(ecl_df):
    """Pour Stage 1, pd_used doit être la PD 12 mois."""
    stage1 = ecl_df[ecl_df["stage"] == 1]
    if len(stage1) > 0:
        diff = np.abs(stage1["pd_used"] - stage1["pd_12m"])
        assert (diff < 1e-6).all()

def test_pd_used_stage3_is_one(ecl_df):
    """Pour Stage 3, pd_used doit être 1.0."""
    stage3 = ecl_df[ecl_df["stage"] == 3]
    if len(stage3) > 0:
        assert (stage3["pd_used"] == 1.0).all()

def test_lgd_bounded(ecl_df):
    assert (ecl_df["lgd"] >= 0).all() and (ecl_df["lgd"] <= 1).all()

def test_both_segments_present(ecl_df):
    assert "RETAIL" in ecl_df["segment"].values
    assert "CORPORATE" in ecl_df["segment"].values


# ── Gouvernance ────────────────────────────────────────────────

def test_audit_trail_has_phase5():
    import json
    lines = open(ROOT / "logs" / "audit_trail.jsonl").readlines()
    events = [json.loads(l) for l in lines]
    phase5 = [e for e in events if e.get("module") == "engines.ifrs9_engine"]
    assert len(phase5) > 0, "Aucun événement Phase 5 dans l'AuditTrail"

def test_datalineage_has_ecl():
    import json
    lines = open(ROOT / "logs" / "data_lineage.jsonl").readlines()
    datasets = [json.loads(l) for l in lines]
    ecl_ds = [d for d in datasets if "ifrs9_ecl" in d.get("dataset_name", "")]
    assert len(ecl_ds) > 0, "ECL non tracé dans DataLineage"
