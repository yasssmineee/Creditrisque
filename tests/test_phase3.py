"""
Tests Phase 3 — Architecture POO native (engines/)
pytest tests/test_phase3.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.calibration_module import CalibrationModule
from engines.ead_engine import EADEngine
from engines.model_pipeline import ModelPipeline

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"

@pytest.fixture(scope="module")
def retail_fs():   return pd.read_parquet(PROC / "feature_retail_snapshots.parquet")
@pytest.fixture(scope="module")
def corp_fs():     return pd.read_parquet(PROC / "feature_corporate_snapshots.parquet")
@pytest.fixture(scope="module")
def recovery_df(): return pd.read_parquet(PROC / "fact_defaults_recovery.parquet")
@pytest.fixture(scope="module")
def pipeline():    return ModelPipeline.load(MODELS)

# Calibration
def test_calibration_platt():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.3, 0.7, 500)
    y   = (rng.uniform(0,1,500) < 0.05).astype(float)
    cal = CalibrationModule(method="platt")
    cal.fit(raw, y)
    out = cal.transform(raw)
    assert (out >= 0).all() and (out <= 1).all()
    assert out.mean() < raw.mean()

def test_calibration_both_compare():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.3, 0.7, 500)
    y   = (rng.uniform(0,1,500) < 0.05).astype(float)
    cal = CalibrationModule(method="both")
    cal.fit(raw, y)
    r = cal.compare(raw, y)
    assert r["methode_recommandee"] in ("platt","isotonic")

def test_calibration_not_fitted_raises():
    cal = CalibrationModule(method="platt")
    with pytest.raises(RuntimeError):
        cal.transform(np.array([0.5]))

# EAD
def test_ead_origination():
    assert EADEngine.ead_amortissable(1_000_000, 0, 24) == pytest.approx(1_000_000)
def test_ead_maturity():
    assert EADEngine.ead_amortissable(1_000_000, 24, 24) == 0.0
def test_ead_midpoint():
    assert EADEngine.ead_amortissable(1_000_000, 12, 24) == pytest.approx(500_000)
def test_ead_past_maturity():
    assert EADEngine.ead_amortissable(1_000_000, 30, 24) == 0.0
def test_ead_bfr_utilisation():
    assert EADEngine().ead_bfr(10_000_000, 0.6) == pytest.approx(6_000_000)
def test_ead_bfr_ccf():
    assert EADEngine().ead_bfr(10_000_000, None) == pytest.approx(7_500_000)
def test_ead_validation(retail_fs):
    e = EADEngine(); e.fit(retail_fs)
    v = e.validate(retail_fs)
    assert v["ead_positive"] and v["ead_le_initial"]

# LGD
def test_lgd_champion(recovery_df):
    from engines.lgd_engine import LGDEngine
    e = LGDEngine.load(MODELS / "lgd_engine.joblib")
    assert e.champion_ in ("beta","linear")
def test_lgd_bounded(recovery_df):
    from engines.lgd_engine import LGDEngine
    e = LGDEngine.load(MODELS / "lgd_engine.joblib")
    p = e.predict(recovery_df.head(50))
    assert (p >= 0).all() and (p <= 1).all()
def test_lgd_hierarchy(recovery_df):
    from engines.lgd_engine import LGDEngine
    e = LGDEngine.load(MODELS / "lgd_engine.joblib")
    hyp = e.predict(pd.DataFrame({"ratio_couverture":[1.5],"type_garantie":["hypotheque"]}))[0]
    san = e.predict(pd.DataFrame({"ratio_couverture":[0.0],"type_garantie":["sans"]}))[0]
    assert hyp < san
def test_lgd_uncertainty(recovery_df):
    from engines.lgd_engine import LGDEngine
    e  = LGDEngine.load(MODELS / "lgd_engine.joblib")
    df = e.predict_with_uncertainty(recovery_df.head(20))
    assert (df["lgd_lower"] <= df["lgd_pred"]).all()
    assert (df["lgd_pred"]  <= df["lgd_upper"]).all()

# PD
def test_pd_retail_champion(pipeline):
    assert pipeline.pd_retail.champion_ == "lr"
def test_pd_corp_champion(pipeline):
    assert pipeline.pd_corporate.champion_ in ("lgbm","xgb")
def test_pd_retail_bounded(pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X  = retail_fs[retail_fs["snapshot_age"]==24].head(50)[RETAIL_FEATURE_COLS]
    pd = pipeline.pd_retail.predict_proba(X)
    assert (pd >= 0).all() and (pd <= 1).all()
def test_pd_retail_calibrated(pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    X  = retail_fs[retail_fs["snapshot_age"]==24][RETAIL_FEATURE_COLS]
    pd = pipeline.pd_retail.predict_proba(X)
    assert pd.mean() < 0.10
def test_pd_corp_bounded(pipeline, corp_fs):
    from credit_risk_models.data_split import CORPORATE_FEATURE_COLS
    X  = corp_fs.head(50)[CORPORATE_FEATURE_COLS].fillna(0)
    pd = pipeline.pd_corporate.predict_proba(X)
    assert (pd >= 0).all() and (pd <= 1).all()
def test_anti_leakage(retail_fs, corp_fs):
    assert "pd_initiale" not in retail_fs.columns
    assert "pd_initiale" not in corp_fs.columns

# Pipeline
def test_artifacts_exist():
    for f in ["pd_engine_retail.joblib","pd_engine_corporate.joblib",
              "lgd_engine.joblib","ead_engine.joblib","pipeline_summary.json"]:
        assert (MODELS/f).exists(), f"Manquant: {f}"
def test_pipeline_summary():
    import json
    s = json.loads((MODELS/"pipeline_summary.json").read_text())
    for k in ["pd_retail","pd_corporate","lgd","ead"]:
        assert k in s
def test_expected_loss_positive(pipeline, retail_fs):
    from credit_risk_models.data_split import RETAIL_FEATURE_COLS
    from engines.lgd_engine import LGDEngine
    sample  = retail_fs[retail_fs["snapshot_age"]==24].head(20)
    X       = sample[RETAIL_FEATURE_COLS]
    pd_vals = pipeline.pd_retail.predict_proba(X)
    lgd_e   = LGDEngine.load(MODELS / "lgd_engine.joblib")
    lgd_in  = pd.DataFrame({"ratio_couverture": sample["ratio_couverture"].values,
                             "type_garantie": ["caution"]*len(sample)})
    lgd     = lgd_e.predict(lgd_in)
    ead_e   = EADEngine(); ead_e.fit(sample)
    ead     = ead_e.predict(sample)
    el      = pd_vals * lgd * ead
    assert (el >= 0).all()
