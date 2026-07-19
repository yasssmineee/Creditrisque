"""
Tests Phase 2a — Credit Risk Simulation Engine
================================================

Vérifie les propriétés essentielles du dataset synthétique généré.
Exécuter avec : pytest tests/test_phase2a.py -v
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

PROC = PROJECT_ROOT / "data" / "processed"

@pytest.fixture(scope="module")
def retail_accounts(): return pd.read_parquet(PROC / "retail_credit_accounts.parquet")

@pytest.fixture(scope="module")
def retail_panel(): return pd.read_parquet(PROC / "retail_credit_monthly_panel.parquet")

@pytest.fixture(scope="module")
def corp_accounts(): return pd.read_parquet(PROC / "corporate_credit_accounts.parquet")

@pytest.fixture(scope="module")
def corp_panel(): return pd.read_parquet(PROC / "corporate_rating_quarterly_panel.parquet")

@pytest.fixture(scope="module")
def recovery(): return pd.read_parquet(PROC / "fact_defaults_recovery.parquet")

@pytest.fixture(scope="module")
def macro(): return pd.read_parquet(PROC / "macro_baseline.parquet")


# ── Tests Macro ───────────────────────────────────────────────
def test_macro_60_months(macro):
    assert len(macro) == 60

def test_macro_taux_directeur_coherent(macro):
    assert macro["taux_directeur_bceao"].between(0.02, 0.12).all()

def test_macro_croissance_coherente(macro):
    assert macro["croissance_pib_annualisee"].between(-0.05, 0.15).all()


# ── Tests Retail Accounts ─────────────────────────────────────
def test_retail_compte_count(retail_accounts):
    assert len(retail_accounts) == 26_961

def test_retail_dti_positif(retail_accounts):
    assert (retail_accounts["dti"] >= 0).all()

def test_retail_dti_pd_monotone(retail_accounts):
    """DTI élevé → PD initiale plus élevée (hiérarchie causale DAG)."""
    bins   = [0, 0.2, 0.4, 0.6, 1.0, 999]
    labels = ["<20%", "20-40%", "40-60%", "60-100%", ">100%"]
    retail_accounts["dti_bin"] = pd.cut(retail_accounts["dti"], bins=bins, labels=labels, right=False)
    pd_by_dti = retail_accounts.groupby("dti_bin", observed=True)["pd_initiale"].mean()
    vals = [pd_by_dti[l] for l in labels if l in pd_by_dti.index]
    assert all(vals[i] <= vals[i+1] for i in range(len(vals)-1)), f"Non-monotone: {vals}"

def test_retail_restruct_pd_monotone(retail_accounts):
    pd_r = retail_accounts.groupby("n_restructurations")["pd_initiale"].mean()
    vals = [pd_r[k] for k in sorted(pd_r.index)]
    assert all(vals[i] <= vals[i+1] for i in range(len(vals)-1))

def test_retail_dpd_history_pd_monotone(retail_accounts):
    pd_d = retail_accounts.groupby("max_dpd_previous")["pd_initiale"].mean()
    vals = [pd_d[k] for k in sorted(pd_d.index)]
    assert all(vals[i] <= vals[i+1] for i in range(len(vals)-1))

def test_retail_stabilite_pd_directional(retail_accounts):
    pd_s = retail_accounts.groupby("stabilite_profil")["pd_initiale"].mean()
    assert pd_s.get("tres_stable", 1) < pd_s.get("faible", 0)

def test_retail_pd_initiale_absent_du_feature_store():
    """pd_initiale ne doit pas être accessible dans feature_retail_snapshots."""
    feat_path = PROC / "feature_retail_snapshots.parquet"
    if feat_path.exists():
        feat = pd.read_parquet(feat_path)
        assert "pd_initiale" not in feat.columns, "LEAKAGE: pd_initiale présente dans le Feature Store"

def test_retail_guarantee_coherent(retail_accounts):
    from synthetic.config import RETAIL_GUARANTEE_PROBS
    for loan_type, allowed in RETAIL_GUARANTEE_PROBS.items():
        observed = set(retail_accounts[retail_accounts["loan_type"]==loan_type]["type_garantie"].unique())
        assert observed <= set(allowed.keys()), f"Garantie invalide pour {loan_type}: {observed}"


# ── Tests DPD Panel ───────────────────────────────────────────
def test_retail_default_rate_in_range(retail_accounts, retail_panel):
    n_def  = retail_panel[retail_panel["is_default"]]["account_id"].nunique()
    rate   = n_def / len(retail_accounts)
    assert 0.04 <= rate <= 0.10, f"Taux de défaut hors plage: {rate:.2%}"

def test_retail_etat_absorbant(retail_panel):
    def_accs = retail_panel[retail_panel["is_default"]]["account_id"].unique()
    for acc in def_accs[:50]:
        acc_rows  = retail_panel[retail_panel["account_id"]==acc].sort_values("month")
        first_def = acc_rows[acc_rows["is_default"]].index[0]
        assert acc_rows.loc[first_def:]["is_default"].all(), f"État absorbant violé: {acc}"


# ── Tests Corporate ───────────────────────────────────────────
def test_corporate_count(corp_accounts):
    assert len(corp_accounts) == 1_500

def test_corporate_real_clients_preserved(corp_accounts):
    assert corp_accounts["is_real_client"].sum() == 556

def test_corporate_zscore_rating_monotone(corp_accounts):
    rating_order = ["AAA","AA","A","BBB","BB","B","CCC"]
    z_by_rating  = corp_accounts.groupby("rating_initial")["z_score_initial"].mean()
    vals = [z_by_rating[r] for r in rating_order if r in z_by_rating.index]
    assert all(vals[i] >= vals[i+1] for i in range(len(vals)-1)), f"Z-Score non-monotone: {vals}"

def test_corporate_default_rate_in_range(corp_accounts, corp_panel):
    n_def = corp_panel[corp_panel["is_default"]]["account_id"].nunique()
    rate  = n_def / len(corp_accounts)
    assert 0.11 <= rate <= 0.17, f"Taux défaut Corporate hors plage: {rate:.2%}"

def test_corporate_utilisation_bfr_only(corp_accounts, corp_panel):
    inv_ids = set(corp_accounts[corp_accounts["loan_type"]=="INVESTISSEMENT"]["account_id"])
    inv_rows = corp_panel[corp_panel["account_id"].isin(inv_ids)]
    assert inv_rows["utilisation_taux"].isna().all()

def test_corporate_etat_absorbant(corp_panel):
    def_accs = corp_panel[corp_panel["is_default"]]["account_id"].unique()
    for acc in def_accs[:30]:
        acc_rows  = corp_panel[corp_panel["account_id"]==acc].sort_values("quarter")
        first_def = acc_rows[acc_rows["is_default"]].index[0]
        assert acc_rows.loc[first_def:]["is_default"].all()


# ── Tests Recovery / LGD ─────────────────────────────────────
def test_lgd_bornes(recovery):
    assert (recovery["lgd_observed"] >= 0).all()
    assert (recovery["lgd_observed"] <= 1).all()

def test_lgd_hierarchie_garantie(recovery):
    lgd_g = recovery.groupby("type_garantie")["lgd_observed"].mean()
    if "hypotheque" in lgd_g.index and "sans" in lgd_g.index:
        assert lgd_g["hypotheque"] < lgd_g["sans"]

def test_recovery_net_bornes(recovery):
    assert (recovery["recovery_net"] >= 0).all()
    assert (recovery["recovery_net"] <= 1).all()


# ── Tests reproductibilité ────────────────────────────────────
def test_retail_count_reproductible(retail_accounts):
    assert len(retail_accounts) == 26_961

def test_corporate_count_reproductible(corp_accounts):
    assert len(corp_accounts) == 1_500
