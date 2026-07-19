"""
Modèle EAD — Exposure at Default
=====================================

Contrairement à PD et LGD, l'EAD n'est PAS un modèle statistique entraîné
sur des données — c'est une formule mécanique déterministe, conforme à
la pratique bancaire standard pour les crédits amortissables et les
lignes revolving (BFR).

Cette approche est délibérée : l'EAD dépend de caractéristiques
contractuelles connues (montant initial, durée, taux), pas de
comportements à prédire. Un modèle statistique introduirait une
incertitude artificielle là où l'information est en réalité disponible.

FORMULES :

  Crédits amortissables (CONSO, EQUIPEMENT, IMMOBILIER, INVESTISSEMENT) :
    EAD(t) = Capital_initial × (1 - t/duree_totale)
    [approximation linéaire du capital restant dû —
     une formule actuarielle exacte sera utilisée en Phase 6
     pour le calcul du Cost of Risk si la précision devient critique]

  Lignes revolving (BFR) — Credit Conversion Factor :
    EAD = Limite_autorisée × CCF + Encours_tiré × (1 - CCF)
    CCF = 0.75 [paramètre calibré, cohérent avec les pratiques
                bancaires standard pour les lignes BFR PME/ETI]

    Approximation simplifiée utilisée ici (cohérente avec Phase 2a) :
    EAD = Montant_ligne × Taux_utilisation_courant
"""

from __future__ import annotations
import numpy as np
import pandas as pd


CCF_BFR = 0.75  # Credit Conversion Factor pour les lignes BFR — paramètre calibré


def compute_ead_amortissable(
    capital_initial: float, age_mois: int, duree_totale_mois: int
) -> float:
    """EAD pour un crédit amortissable — approximation linéaire du capital restant dû."""
    if duree_totale_mois <= 0:
        return float(capital_initial)
    proportion_restante = max(0.0, 1.0 - age_mois / duree_totale_mois)
    return float(capital_initial * proportion_restante)


def compute_ead_bfr(
    montant_ligne: float, taux_utilisation: float | None
) -> float:
    """EAD pour une ligne BFR — encours tiré actuel.

    Si le taux d'utilisation n'est pas disponible (compte sans historique
    BFR observé), applique le CCF standard sur la limite autorisée.
    """
    if taux_utilisation is not None and not np.isnan(taux_utilisation):
        return float(montant_ligne * taux_utilisation)
    return float(montant_ligne * CCF_BFR)


def compute_ead_for_account(row: pd.Series) -> float:
    """Calcule l'EAD pour une ligne du Feature Store (Retail ou Corporate).

    Args:
        row : ligne contenant credit_amount_xof, duration_months,
              snapshot_age, et pour Corporate is_bfr + util_last
    """
    if "is_bfr" in row.index and row.get("is_bfr") == 1:
        util = row.get("util_last", None)
        return compute_ead_bfr(row["credit_amount_xof"], util)

    age = row.get("snapshot_age", 0)
    # Conversion trimestres → mois pour Corporate
    if "snapshot_quarter" in row.index:
        age = age * 3

    return compute_ead_amortissable(
        row["credit_amount_xof"], age, row["duration_months"]
    )


def compute_ead_batch(df: pd.DataFrame) -> pd.Series:
    """Calcule l'EAD pour un DataFrame complet (Feature Store Retail ou Corporate)."""
    return df.apply(compute_ead_for_account, axis=1)


def validate_ead_formula(retail_fs: pd.DataFrame, corp_fs: pd.DataFrame) -> dict:
    """Valide que l'EAD calculée est cohérente : toujours positive,
    jamais supérieure au montant initial du crédit.
    """
    retail_ead = compute_ead_batch(retail_fs)
    corp_ead = compute_ead_batch(corp_fs)

    checks = {
        "retail_ead_positive": bool((retail_ead >= 0).all()),
        "retail_ead_le_initial": bool((retail_ead <= retail_fs["credit_amount_xof"] * 1.01).all()),
        "corporate_ead_positive": bool((corp_ead >= 0).all()),
        "corporate_ead_le_initial": bool((corp_ead <= corp_fs["credit_amount_xof"] * 1.01).all()),
        "retail_ead_mean_xof": float(retail_ead.mean()),
        "corporate_ead_mean_xof": float(corp_ead.mean()),
    }
    return checks
