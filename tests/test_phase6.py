"""
Tests Phase 6 — Portfolio Loss Forecasting + Stress Testing
pytest tests/test_phase6.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.monte_carlo_engine import MonteCarloEngine
from engines.stress_engine import StressEngine
from engines.portfolio_optimizer import PortfolioOptimizer

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"

@pytest.fixture(scope="module")
def ecl_df():   return pd.read_parquet(PROC / "ifrs9_ecl_results.parquet")
@pytest.fixture(scope="module")
def mc():       return MonteCarloEngine.load(MODELS / "monte_carlo_engine.joblib")
@pytest.fixture(scope="module")
def stress():   return StressEngine.load(MODELS / "stress_engine.joblib")

# ── Outputs ────────────────────────────────────────────────────
def test_outputs_exist():
    for f in ["mc_loss_percentiles.parquet","stress_comparison.parquet",
              "portfolio_optimization.parquet",
              "stress_ecl_baseline.parquet",
              "stress_ecl_adverse.parquet",
              "stress_ecl_severe.parquet"]:
        assert (PROC / f).exists(), f"Manquant : {f}"

def test_engines_saved():
    assert (MODELS / "monte_carlo_engine.joblib").exists()
    assert (MODELS / "stress_engine.joblib").exists()

# ── Monte Carlo ────────────────────────────────────────────────
def test_mc_fitted(mc):
    assert mc.is_fitted_
    assert mc.loss_distribution_ is not None
    assert len(mc.loss_distribution_) == 10_000

def test_mc_loss_nonnegative(mc):
    assert (mc.loss_distribution_ >= 0).all()

def test_mc_el_lt_var(mc):
    """EL doit être inférieure à la VaR 95%."""
    assert mc.metrics_["el_xof"] <= mc.metrics_["var_xof"]

def test_mc_var_lt_cvar(mc):
    """VaR doit être inférieure ou égale à CVaR."""
    assert mc.metrics_["var_xof"] <= mc.metrics_["cvar_mxof"] * 1e6 + 1

def test_mc_ul_positive(mc):
    """UL = VaR - EL doit être positive."""
    assert mc.metrics_["ul_xof"] >= 0

def test_mc_segment_metrics(mc):
    assert "RETAIL" in mc.segment_metrics_
    assert "CORPORATE" in mc.segment_metrics_

def test_mc_percentiles():
    df = pd.read_parquet(PROC / "mc_loss_percentiles.parquet")
    assert "percentile" in df.columns
    assert "loss_mxof" in df.columns
    # Percentiles croissants
    assert df["loss_mxof"].is_monotonic_increasing

# ── Stress Testing ─────────────────────────────────────────────
def test_stress_3_scenarios(stress):
    assert set(stress.results_.keys()) == {"baseline","adverse","severe"}

def test_stress_ecl_monotonic(stress):
    """ECL baseline ≤ adverse ≤ severe."""
    ecl_b = stress.results_["baseline"]["ecl_total_mxof"]
    ecl_a = stress.results_["adverse"]["ecl_total_mxof"]
    ecl_s = stress.results_["severe"]["ecl_total_mxof"]
    assert ecl_b <= ecl_a <= ecl_s

def test_stress_adverse_ratio(stress):
    """Adverse doit être entre 1.5× et 2.5× le baseline."""
    ratios = stress.ecl_ratio_vs_baseline()
    assert 1.5 <= ratios["adverse"] <= 2.5, f"Ratio adverse hors plage : {ratios['adverse']}"

def test_stress_severe_ratio(stress):
    """Sévère doit être entre 2.5× et 5× le baseline."""
    ratios = stress.ecl_ratio_vs_baseline()
    assert 2.5 <= ratios["severe"] <= 5.0, f"Ratio sévère hors plage : {ratios['severe']}"

def test_stress_pd_bounded(stress):
    """PD stressée doit rester dans [0,1]."""
    for scen_key, ecl_s in stress.ecl_stressed_.items():
        assert (ecl_s["pd_used"] >= 0).all()
        assert (ecl_s["pd_used"] <= 1).all()

def test_stress_comparison_table(stress):
    df = stress.comparison_table()
    assert len(df) == 3
    for col in ["scenario","ecl_total_mxof","coverage_ratio_pct","var_95_mxof"]:
        assert col in df.columns

# ── Portfolio Optimization ─────────────────────────────────────
def test_optimization_output_exists():
    df = pd.read_parquet(PROC / "portfolio_optimization.parquet")
    assert len(df) > 0
    for col in ["pct_refused","ecl_mxof","raroc","delta_raroc_pp"]:
        assert col in df.columns

def test_optimization_raroc_increases(ecl_df):
    """Plus on refuse, plus le RAROC doit augmenter (moins de risque)."""
    opt = PortfolioOptimizer()
    opt.fit(ecl_df)
    res = opt.simulate_rejection([0.0, 0.05, 0.10, 0.20])
    rarocs = res["raroc"].values
    assert rarocs[-1] >= rarocs[0], "RAROC ne s'améliore pas avec le refus"

def test_optimization_ecl_decreases(ecl_df):
    """Plus on refuse, moins l'ECL est élevé."""
    opt = PortfolioOptimizer()
    opt.fit(ecl_df)
    res = opt.simulate_rejection([0.0, 0.05, 0.20])
    ecls = res["ecl_mxof"].values
    assert ecls[-1] <= ecls[0], "ECL ne diminue pas avec le refus"

# ── Gouvernance ────────────────────────────────────────────────
def test_audit_trail_phase6():
    import json
    lines = open(ROOT / "logs" / "audit_trail.jsonl").readlines()
    events = [json.loads(l) for l in lines]
    phase6 = [e for e in events if e.get("module") == "run_phase6"]
    assert len(phase6) > 0

def test_phase6_summary_json():
    import json
    s = json.loads((ROOT / "logs" / "phase6_summary.json").read_text())
    assert "monte_carlo_baseline" in s
    assert "stress_comparison" in s
    assert "portfolio_optimization" in s
