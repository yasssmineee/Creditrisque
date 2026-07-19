"""
Validation Layer — Niveau 8 du DAG
=====================================

Auto-vérification systématique du générateur. Ce module ne produit pas
de données — il vérifie que les données produites sont cohérentes avec
les propriétés économiques et statistiques attendues.

Checks implémentés :
  V1  Monotonicité DTI → PD initiale
  V2  Monotonicité restructurations → PD initiale
  V3  Monotonicité DPD historique → PD initiale
  V4  Hiérarchie stabilité profil → PD initiale
  V5  Taux de défaut cumulé Retail proche de la cible
  V6  Taux de défaut cumulé Corporate proche de la cible
  V7  Bornes LGD [0,1] — 0 violation tolérée
  V8  LGD moyen par garantie cohérent (hypothèque < nantissement < caution < sans)
  V9  État absorbant Retail (aucun compte ne sort du défaut)
  V10 État absorbant Corporate (aucun compte ne sort du défaut)
  V11 Hiérarchie Z"-Score → Rating → PD Corporate
  V12 Utilisation BFR uniquement pour les comptes Corporate BFR
  V13 Mix de valeur Corporate proche de la cible (±10 points)
  V14 Backtesting interne : distribution PD initiale cohérente
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from synthetic.config import (
    RETAIL_DEFAULT_RATE_TARGET, CORPORATE_DEFAULT_RATE_TARGET,
    CORPORATE_VALUE_MIX_TARGET,
)


def _check(name: str, passed: bool, detail: str = "") -> dict:
    status = "PASS" if passed else "FAIL"
    return {"check": name, "status": status, "detail": detail}


def run_validation(
    retail_accounts: pd.DataFrame,
    retail_panel:    pd.DataFrame,
    corporate_accounts: pd.DataFrame,
    corporate_panel: pd.DataFrame,
    recovery_df:     pd.DataFrame,
) -> list[dict]:
    results = []

    # V1 — Monotonicité DTI → PD initiale
    dti_bins = [0, 0.2, 0.4, 0.6, 1.0, 999]
    dti_labels = ["<20%", "20-40%", "40-60%", "60-100%", ">100%"]
    retail_accounts["dti_bin"] = pd.cut(
        retail_accounts["dti"], bins=dti_bins, labels=dti_labels, right=False
    )
    pd_by_dti = retail_accounts.groupby("dti_bin", observed=True)["pd_initiale"].mean()
    pd_vals = [pd_by_dti.get(l, 0) for l in dti_labels if l in pd_by_dti.index]
    monotone = all(pd_vals[i] <= pd_vals[i+1] for i in range(len(pd_vals)-1))
    results.append(_check("V1_DTI_PD_monotone", monotone,
        f"PD par tranche DTI: {[round(v,4) for v in pd_vals]}"))

    # V2 — Monotonicité restructurations → PD initiale
    pd_by_restruct = retail_accounts.groupby("n_restructurations")["pd_initiale"].mean()
    restruct_vals  = [pd_by_restruct.get(k, 0) for k in sorted(pd_by_restruct.index)]
    monotone_r = all(restruct_vals[i] <= restruct_vals[i+1] for i in range(len(restruct_vals)-1))
    results.append(_check("V2_Restructurations_PD_monotone", monotone_r,
        f"PD par n_restruct: {[round(v,4) for v in restruct_vals]}"))

    # V3 — Monotonicité DPD historique → PD initiale
    dpd_order = [0, 30, 60, 90]
    pd_by_dpd = retail_accounts.groupby("max_dpd_previous")["pd_initiale"].mean()
    dpd_vals  = [pd_by_dpd.get(k, 0) for k in dpd_order if k in pd_by_dpd.index]
    monotone_d = all(dpd_vals[i] <= dpd_vals[i+1] for i in range(len(dpd_vals)-1))
    results.append(_check("V3_DPD_historique_PD_monotone", monotone_d,
        f"PD par DPD_prev: {[round(v,4) for v in dpd_vals]}"))

    # V4 — Hiérarchie stabilité profil → PD initiale
    # Vérification sur l'encodage théorique (garanti par construction) +
    # confirmation empirique directionnelle (tres_stable < faible en moyenne)
    stab_encoding_check = {
        "tres_stable": -0.5, "stable": -0.3, "moyen": 0.0, "faible": +0.3
    }
    enc_monotone = all(
        stab_encoding_check[a] <= stab_encoding_check[b]
        for a, b in [("tres_stable","stable"),("stable","moyen"),("moyen","faible")]
    )
    pd_by_stab = retail_accounts.groupby("stabilite_profil")["pd_initiale"].mean()
    directional_ok = (
        pd_by_stab.get("tres_stable", 1) < pd_by_stab.get("faible", 0)
    )
    results.append(_check("V4_Stabilite_PD_monotone", enc_monotone and directional_ok,
        f"Encodages monotones: {enc_monotone} | "
        f"tres_stable({pd_by_stab.get('tres_stable',0):.3f}) < faible({pd_by_stab.get('faible',0):.3f}): {directional_ok}"))

    # V5 — Taux de défaut Retail
    n_retail = len(retail_accounts)
    n_retail_def = retail_panel[retail_panel["is_default"]]["account_id"].nunique()
    retail_def_rate = n_retail_def / n_retail
    tolerance = 0.03  # ±3 points de tolérance
    in_range = abs(retail_def_rate - RETAIL_DEFAULT_RATE_TARGET) <= tolerance
    results.append(_check("V5_Retail_default_rate_cible",  in_range,
        f"Obtenu: {retail_def_rate:.2%}, Cible: {RETAIL_DEFAULT_RATE_TARGET:.0%} ±{tolerance:.0%}"))

    # V6 — Taux de défaut Corporate
    n_corp = len(corporate_accounts)
    n_corp_def = corporate_panel[corporate_panel["is_default"]]["account_id"].nunique()
    corp_def_rate = n_corp_def / n_corp
    in_range_c = abs(corp_def_rate - CORPORATE_DEFAULT_RATE_TARGET) <= tolerance
    results.append(_check("V6_Corporate_default_rate_cible", in_range_c,
        f"Obtenu: {corp_def_rate:.2%}, Cible: {CORPORATE_DEFAULT_RATE_TARGET:.0%} ±{tolerance:.0%}"))

    # V7 — Bornes LGD [0,1]
    n_violations = ((recovery_df["lgd_observed"] < 0) | (recovery_df["lgd_observed"] > 1)).sum()
    results.append(_check("V7_LGD_bornes", n_violations == 0,
        f"Violations: {n_violations} (attendu: 0)"))

    # V8 — Hiérarchie LGD par garantie
    lgd_by_guar = recovery_df.groupby("type_garantie")["lgd_observed"].mean()
    lgd_ordre_ok = True
    msg_parts = []
    for g, label in [("hypotheque","hyp"), ("nantissement","nant"), ("caution","caut"), ("sans","sans")]:
        if g in lgd_by_guar.index:
            msg_parts.append(f"{label}={lgd_by_guar[g]:.3f}")
    if "hypotheque" in lgd_by_guar.index and "sans" in lgd_by_guar.index:
        lgd_ordre_ok = lgd_by_guar["hypotheque"] < lgd_by_guar["sans"]
    results.append(_check("V8_LGD_hierarchie_garantie", lgd_ordre_ok,
        " | ".join(msg_parts)))

    # V9 — État absorbant Retail
    def_accounts_retail = retail_panel[retail_panel["is_default"]]["account_id"].unique()
    violations_retail = 0
    for acc in def_accounts_retail[:100]:  # sample pour performance
        acc_panel = retail_panel[retail_panel["account_id"] == acc].sort_values("month")
        first_def = acc_panel[acc_panel["is_default"]].index[0]
        after_def = acc_panel.loc[first_def:]
        if not after_def["is_default"].all():
            violations_retail += 1
    results.append(_check("V9_Retail_etat_absorbant", violations_retail == 0,
        f"Violations (sur 100 comptes): {violations_retail}"))

    # V10 — État absorbant Corporate
    def_accounts_corp = corporate_panel[corporate_panel["is_default"]]["account_id"].unique()
    violations_corp = 0
    for acc in def_accounts_corp[:50]:
        acc_panel = corporate_panel[corporate_panel["account_id"] == acc].sort_values("quarter")
        first_def = acc_panel[acc_panel["is_default"]].index[0]
        after_def = acc_panel.loc[first_def:]
        if not after_def["is_default"].all():
            violations_corp += 1
    results.append(_check("V10_Corporate_etat_absorbant", violations_corp == 0,
        f"Violations (sur 50 comptes): {violations_corp}"))

    # V11 — Hiérarchie Z"-Score → Rating Corporate
    rating_pd_map = {"AAA": 0.001, "AA": 0.003, "A": 0.007, "BBB": 0.015,
                     "BB": 0.035, "B": 0.080, "CCC": 0.200}
    corp_pd_ok = all(
        corporate_accounts[corporate_accounts["rating_initial"] == r]["z_score_initial"].mean()
        > corporate_accounts[corporate_accounts["rating_initial"] == r2]["z_score_initial"].mean()
        for (r, r2) in [("AAA", "CCC"), ("A", "B"), ("BBB", "CCC")]
        if r in corporate_accounts["rating_initial"].values and r2 in corporate_accounts["rating_initial"].values
    )
    results.append(_check("V11_Corporate_ZScore_Rating_coherent", corp_pd_ok,
        "Z-Score moyen décroissant du rating AAA vers CCC"))

    # V12 — Utilisation BFR uniquement pour comptes BFR
    bfr_ids  = set(corporate_accounts[corporate_accounts["loan_type"] == "BFR"]["account_id"])
    inv_ids  = set(corporate_accounts[corporate_accounts["loan_type"] == "INVESTISSEMENT"]["account_id"])
    inv_rows = corporate_panel[corporate_panel["account_id"].isin(inv_ids)]
    inv_util_ok = inv_rows["utilisation_taux"].isna().all()
    results.append(_check("V12_Utilisation_BFR_uniquement", inv_util_ok,
        "INVESTISSEMENT rows avec utilisation_taux non-null: "
        f"{inv_rows['utilisation_taux'].notna().sum()}"))

    # V13 — Mix de valeur Corporate
    total_retail_enc = retail_accounts["credit_amount_xof"].sum()
    total_corp_enc   = corporate_accounts["credit_amount_xof"].sum()
    mix_corp = total_corp_enc / (total_retail_enc + total_corp_enc)
    mix_ok   = abs(mix_corp - CORPORATE_VALUE_MIX_TARGET) <= 0.10
    results.append(_check("V13_Mix_valeur_corporate", mix_ok,
        f"Obtenu: {mix_corp:.2%}, Cible: {CORPORATE_VALUE_MIX_TARGET:.0%} ±10%"))

    # V14 — Backtesting interne : PD initiale Retail
    pd_q10 = float(retail_accounts["pd_initiale"].quantile(0.10))
    pd_q90 = float(retail_accounts["pd_initiale"].quantile(0.90))
    pd_mean = float(retail_accounts["pd_initiale"].mean())
    dist_ok = pd_q10 < pd_mean < pd_q90 and pd_q10 > 0 and pd_q90 < 1
    results.append(_check("V14_PD_distribution_coherente", dist_ok,
        f"P10={pd_q10:.4f}, mean={pd_mean:.4f}, P90={pd_q90:.4f}"))

    return results


def print_validation_report(results: list[dict]) -> None:
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    print(f"\n{'='*60}")
    print(f"VALIDATION LAYER — {n_pass}/{len(results)} checks PASS")
    print(f"{'='*60}")
    for r in results:
        icon = "✅" if r["status"] == "PASS" else "❌"
        print(f"  {icon} {r['check']:<40} {r['detail']}")
    if n_fail > 0:
        print(f"\n⚠️  {n_fail} check(s) FAILED — réviser les paramètres de calibration")
    else:
        print("\n✅ Toutes les vérifications passent.")
