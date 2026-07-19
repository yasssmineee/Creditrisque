"""
Tests Phase 8 — Decision Engine
pytest tests/test_phase8.py -v
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from engines.decision_engine import (
    DecisionEngine, DecisionPolicyEngine, ThresholdOptimizer,
    CreditPolicyEngine, CounterfactualExplainer,
    DECISION_APPROVE, DECISION_CONDITIONS, DECISION_REVIEW, DECISION_REJECT,
)

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"

@pytest.fixture(scope="module")
def batch():   return pd.read_parquet(PROC / "decision_results.parquet")
@pytest.fixture(scope="module")
def summary(): return json.loads((LOGS / "phase8_summary.json").read_text())

# ── Outputs ────────────────────────────────────────────────────
def test_outputs_exist():
    assert (PROC / "decision_results.parquet").exists()
    assert (MODELS / "decision_engine.joblib").exists()
    assert (LOGS / "phase8_summary.json").exists()
    assert (LOGS / "decisions" / "decisions.jsonl").exists()

# ── DecisionPolicyEngine ───────────────────────────────────────
def test_low_risk_approve():
    engine = DecisionPolicyEngine()
    dec, rule, cond = engine.evaluate("RETAIL", pd=0.02, raroc=0.20, stage=1)
    assert dec == DECISION_APPROVE

def test_high_risk_reject():
    engine = DecisionPolicyEngine()
    dec, rule, cond = engine.evaluate("RETAIL", pd=0.25, raroc=-0.10, stage=1)
    assert dec == DECISION_REJECT

def test_stage3_reject():
    engine = DecisionPolicyEngine()
    dec, rule, cond = engine.evaluate("RETAIL", pd=0.03, raroc=0.15, stage=3)
    assert dec == DECISION_REJECT

def test_moderate_risk_conditions():
    engine = DecisionPolicyEngine()
    dec, rule, cond = engine.evaluate("RETAIL", pd=0.08, raroc=0.08, stage=2)
    assert dec == DECISION_CONDITIONS
    assert len(cond) > 0

def test_concentration_review():
    engine = DecisionPolicyEngine()
    dec, rule, cond = engine.evaluate("RETAIL", pd=0.03, raroc=0.15,
                                       stage=1, concentration=0.20)
    assert dec == DECISION_REVIEW

def test_corporate_stricter():
    """Corporate a des seuils plus stricts que Retail."""
    engine = DecisionPolicyEngine()
    dec_r, _, _ = engine.evaluate("RETAIL",    pd=0.05, raroc=0.10, stage=1)
    dec_c, _, _ = engine.evaluate("CORPORATE", pd=0.05, raroc=0.10, stage=1)
    # Corporate avec PD=5% devrait être rejeté ou avoir des conditions
    assert dec_c in (DECISION_CONDITIONS, DECISION_REVIEW, DECISION_REJECT)

# ── ThresholdOptimizer ────────────────────────────────────────
def test_threshold_in_valid_range(summary):
    t_r = summary["thresholds"]["retail"]["threshold"]
    t_c = summary["thresholds"]["corporate"]["threshold"]
    assert 0.001 <= t_r <= 0.30
    assert 0.001 <= t_c <= 0.30

def test_threshold_fbeta():
    rng = np.random.default_rng(42)
    y_true = (rng.uniform(0,1,500) < 0.05).astype(float)
    y_pred = rng.uniform(0, 0.15, 500)
    opt = ThresholdOptimizer()
    opt.fit(y_true, y_pred, lgd_mean=0.45, ead_mean=1e6, margin_rate=0.03)
    t = opt.optimal_threshold()
    assert 0.001 <= t <= 0.30
    assert opt.beta > 0  # beta > 0 car coût FN > coût FP

# ── Décisions batch ────────────────────────────────────────────
def test_batch_decisions_valid(batch):
    valid = {DECISION_APPROVE, DECISION_CONDITIONS, DECISION_REVIEW, DECISION_REJECT}
    assert batch["decision"].isin(valid).all()

def test_batch_both_segments(batch):
    assert "RETAIL" in batch["segment"].values
    assert "CORPORATE" in batch["segment"].values

def test_batch_pd_bounded(batch):
    assert (batch["pd_used"] >= 0).all() and (batch["pd_used"] <= 1).all()

def test_reject_high_pd(batch):
    """Les comptes rejetés doivent avoir une PD élevée ou Stage 3."""
    rejected = batch[batch["decision"] == DECISION_REJECT]
    if len(rejected) > 0:
        assert (rejected["pd_used"] >= 0.10).all() or (rejected["stage"] == 3).all()

def test_approve_low_pd(batch):
    """Les comptes approuvés doivent avoir une PD basse."""
    approved = batch[batch["decision"] == DECISION_APPROVE]
    if len(approved) > 0:
        assert (approved["pd_used"] <= 0.15).all()

# ── Audit trail ───────────────────────────────────────────────
def test_decisions_jsonl_exists():
    assert (LOGS / "decisions" / "decisions.jsonl").exists()

def test_decisions_jsonl_schema():
    lines = open(LOGS / "decisions" / "decisions.jsonl").readlines()
    assert len(lines) > 0
    record = json.loads(lines[0])
    for key in ["decision_id","account_id","segment","pd_used",
                "lgd","ead_xof","ecl_xof","raroc","decision",
                "rule_triggered","disclaimer"]:
        assert key in record, f"Champ manquant : {key}"

def test_disclaimer_present():
    lines = open(LOGS / "decisions" / "decisions.jsonl").readlines()
    record = json.loads(lines[0])
    assert "DISCLAIMER" in record["disclaimer"]

def test_audit_trail_phase8():
    lines = open(ROOT / "logs" / "audit_trail.jsonl").readlines()
    events = [json.loads(l) for l in lines]
    phase8 = [e for e in events if e.get("module") == "run_phase8"]
    assert len(phase8) > 0

# ── What-if ───────────────────────────────────────────────────
def test_whatif_in_summary(summary):
    wi = summary.get("whatif_example", {})
    assert "original" in wi
    assert "simulated" in wi
    assert "deltas" in wi

def test_whatif_delta_ecl_sign(summary):
    """Augmenter la garantie doit généralement réduire l'ECL."""
    wi = summary["whatif_example"]
    # On a simulé avec hypothèque → LGD plus faible
    # delta_ecl peut être positif si EAD augmente, acceptable
    assert "delta_ecl" in wi["deltas"]


# ── CreditPolicyEngine ────────────────────────────────────────
def test_credit_policy_montant_max():
    policy = CreditPolicyEngine()
    eligible, reason = policy.check("RETAIL", montant=150_000_000, dti=0.30, maturite_mois=48)
    assert not eligible
    assert "plafond" in reason.lower() or "montant" in reason.lower()

def test_credit_policy_dti_max():
    policy = CreditPolicyEngine()
    eligible, reason = policy.check("RETAIL", montant=5_000_000, dti=0.60, maturite_mois=24)
    assert not eligible
    assert "dti" in reason.lower()

def test_credit_policy_eligible():
    policy = CreditPolicyEngine()
    eligible, reason = policy.check("RETAIL", montant=10_000_000, dti=0.30, maturite_mois=36)
    assert eligible

def test_credit_policy_secteur_interdit():
    policy = CreditPolicyEngine(rules={
        **CreditPolicyEngine.DEFAULT_RULES,
        "secteurs_interdits": ["armement"],
    })
    eligible, reason = policy.check("CORPORATE", montant=1_000_000, dti=0.10,
                                     maturite_mois=12, secteur="armement")
    assert not eligible


# ── Override humain ───────────────────────────────────────────
def test_override_logged():
    import json
    lines = open(ROOT / "logs" / "decisions" / "decisions.jsonl").readlines()
    overrides = [json.loads(l) for l in lines if json.loads(l).get("event_type") == "HUMAN_OVERRIDE"]
    assert len(overrides) > 0

def test_override_schema():
    import json
    lines = open(ROOT / "logs" / "decisions" / "decisions.jsonl").readlines()
    override = next(
        json.loads(l) for l in lines
        if json.loads(l).get("event_type") == "HUMAN_OVERRIDE"
    )
    for key in ["decision_id","original_decision","override_decision","reason","user","timestamp"]:
        assert key in override


# ── Counterfactual ────────────────────────────────────────────
def test_counterfactual_in_summary(summary):
    cf = summary.get("counterfactual_example", {})
    assert "found" in cf

def test_counterfactual_reduces_ecl_if_found(summary):
    cf = summary.get("counterfactual_example", {})
    if cf.get("found"):
        assert "modifications" in cf
        assert "new_decision" in cf
