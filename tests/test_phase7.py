"""
Tests Phase 7 — Profitability Engine (RAROC / EVA / Pricing)
pytest tests/test_phase7.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.profitability_engine import ProfitabilityEngine

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"


@pytest.fixture(scope="module")
def prof():     return ProfitabilityEngine.load(MODELS / "profitability_engine.joblib")
@pytest.fixture(scope="module")
def results():  return pd.read_parquet(PROC / "profitability_results.parquet")
@pytest.fixture(scope="module")
def ecl_df():   return pd.read_parquet(PROC / "ifrs9_ecl_results.parquet")


# ── Outputs ────────────────────────────────────────────────────

def test_outputs_exist():
    assert (PROC / "profitability_results.parquet").exists()
    assert (MODELS / "profitability_engine.joblib").exists()
    assert (ROOT / "logs" / "phase7_summary.json").exists()

def test_results_schema(results):
    for col in ["account_id","segment","raroc","eva_xof",
                "taux_suggere","above_hurdle","capital_eco_xof"]:
        assert col in results.columns, f"Colonne manquante : {col}"


# ── Formules ───────────────────────────────────────────────────

def test_pricing_formula():
    """Taux suggéré = BCEAO + spread + PD×LGD + OpEx."""
    engine = ProfitabilityEngine()
    pd_val, lgd_val = 0.05, 0.40
    taux = engine.compute_pricing(pd_val, lgd_val)
    expected = 0.055 + 0.015 + 0.05*0.40 + 0.020
    assert abs(taux - expected) < 1e-8

def test_raroc_formula():
    """RAROC = (Revenu_net - EL - OpEx) / Capital_éco."""
    engine = ProfitabilityEngine()
    raroc  = engine.compute_raroc(
        ead=1_000_000, annual_rate=0.15, pd=0.05, lgd=0.40
    )
    revenu_net  = 1e6 * 0.15 - 1e6 * (0.055 + 0.015)
    el          = 0.05 * 0.40 * 1e6
    opex        = 1e6 * 0.020
    capital     = 1e6 * 0.08
    expected    = (revenu_net - el - opex) / capital
    assert abs(raroc - expected) < 1e-6

def test_eva_formula():
    """EVA = (RAROC - hurdle) × Capital_éco."""
    engine = ProfitabilityEngine(hurdle_retail=0.13)
    eva = engine.compute_eva(raroc=0.20, ead=1_000_000, segment="RETAIL")
    expected = (0.20 - 0.13) * 1_000_000 * 0.08
    assert abs(eva - expected) < 1e-4

def test_pricing_monotone_with_pd():
    """Plus la PD est élevée, plus le taux suggéré est élevé."""
    engine = ProfitabilityEngine()
    t1 = engine.compute_pricing(pd=0.02, lgd=0.40)
    t2 = engine.compute_pricing(pd=0.10, lgd=0.40)
    assert t2 > t1

def test_hurdle_configurable():
    """Hurdle rate différent par segment."""
    engine = ProfitabilityEngine(hurdle_retail=0.13, hurdle_corporate=0.15)
    assert engine.get_hurdle("RETAIL")    == 0.13
    assert engine.get_hurdle("CORPORATE") == 0.15


# ── Résultats économiques ──────────────────────────────────────

def test_taux_suggere_positive(results):
    """Taux suggéré doit toujours être positif."""
    assert (results["taux_suggere"] > 0).all()

def test_capital_eco_positive(results):
    """Capital économique = EAD × 8% > 0."""
    assert (results["capital_eco_xof"] >= 0).all()

def test_above_hurdle_boolean(results):
    assert results["above_hurdle"].dtype == bool or \
           results["above_hurdle"].isin([True, False, 0, 1]).all()

def test_both_segments_present(results):
    assert "RETAIL" in results["segment"].values
    assert "CORPORATE" in results["segment"].values

def test_portfolio_kpis_present(prof):
    k = prof.portfolio_kpis_
    for key in ["raroc_portfolio_pct","eva_total_mxof",
                "revenu_net_mxof","el_total_mxof","pct_above_hurdle"]:
        assert key in k, f"KPI manquant : {key}"

def test_segment_summary(prof):
    df = prof.segment_summary()
    assert len(df) == 2
    assert "raroc_pct" in df.columns
    assert "eva_mxof" in df.columns

def test_top_eva_accounts(prof):
    top = prof.top_accounts_by_eva(5)
    assert len(top) == 5
    # EVA décroissante
    eva_vals = top["eva_xof"].values
    assert all(eva_vals[i] >= eva_vals[i+1] for i in range(len(eva_vals)-1))

def test_raroc_coherent_with_eva(results):
    """above_hurdle=True ↔ EVA > 0."""
    above = results[results["above_hurdle"] == True]
    below = results[results["above_hurdle"] == False]
    if len(above) > 0:
        assert (above["eva_xof"] >= -1e-4).all()
    if len(below) > 0:
        assert (below["eva_xof"] <= 1e-4).all()


# ── Gouvernance ────────────────────────────────────────────────

def test_audit_trail_phase7():
    import json
    lines = open(ROOT / "logs" / "audit_trail.jsonl").readlines()
    events = [json.loads(l) for l in lines]
    phase7 = [e for e in events if e.get("module") == "run_phase7"]
    assert len(phase7) > 0

def test_phase7_summary_json():
    import json
    s = json.loads((ROOT / "logs" / "phase7_summary.json").read_text())
    assert "portfolio_kpis" in s
    assert "segment_summary" in s
    assert "stress_impact" in s
    assert "pricing_params" in s
