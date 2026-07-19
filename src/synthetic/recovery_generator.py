"""
Générateur Recovery / LGD / EAD — Niveau 7 du DAG
====================================================

Pour chaque premier événement de défaut observé dans le panel :
  Recovery_Rate   = tirage Beta(α, β) conditionnel au type de garantie
  Recovery_Amount = EAD × Recovery_Rate  actualisé et net des coûts
  LGD             = 1 - Recovery_Amount/EAD  [borné [0,1] par construction]
  EAD             = encours résiduel estimé (mécanique)

Formule LGD bornée par construction (pas de clip artificiel) :
  Recovery_brute    = clip(ratio_couverture × recovery_rate, 0, 1)
  Recovery_actualisée = Recovery_brute / (1 + taux_directeur)^(mois/12)
  Recovery_net      = Recovery_actualisée × (1 - workout_cost_rate)
  LGD               = 1 - Recovery_net  ∈ [0,1] garanti

Cette formule produit LGD ∈ [0,1] parce que chacun de ses composants
est lui-même dans [0,1] :
  - Recovery_brute clippé ∈ [0,1]
  - Facteur d'actualisation ∈ ]0,1]
  - (1 - workout_cost) ∈ [0.85, 0.95]
  → Recovery_net ∈ [0,1] → LGD ∈ [0,1]
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from synthetic.config import (
    make_rng, RECOVERY_RATE_BETA_PARAMS,
    RECOVERY_MONTHS_PARAMS, WORKOUT_COST_RATE_PARAMS,
)


def generate_recovery(
    accounts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    segment: str,
) -> pd.DataFrame:
    """Génère les données de recovery pour chaque premier défaut observé.

    Args:
        accounts_df : DataFrame des comptes (colonnes: account_id, type_garantie,
                      ratio_couverture, credit_amount_xof, annual_rate,
                      origination_month/quarter, duration_months)
        panel_df    : Panel DPD ou rating avec colonne is_default
        macro_df    : Trajectoire macro
        segment     : 'RETAIL' ou 'CORPORATE'

    Returns:
        DataFrame avec une ligne par premier défaut, colonnes :
        account_id, segment, default_period, exposure_at_default_xof,
        type_garantie, ratio_couverture, recovery_rate, recovery_months,
        workout_cost_rate, taux_directeur_au_defaut,
        recovery_net, lgd_observed
    """
    rng_rec = make_rng(f"recovery_{segment.lower()}")

    period_col = "month" if segment == "RETAIL" else "quarter"
    macro_df = macro_df.copy()
    if segment == "CORPORATE":
        macro_df["quarter"] = macro_df["month"] // 3
        macro_df = macro_df[macro_df["month"] % 3 == 0]

    macro_by_period = {int(r[period_col]): r for _, r in macro_df.iterrows()}

    # Premier défaut par compte
    defaults = (
        panel_df[panel_df["is_default"]]
        .groupby("account_id")[period_col]
        .min()
        .reset_index()
        .rename(columns={period_col: "default_period"})
    )

    acct_idx = accounts_df.set_index("account_id")
    rows = []

    for _, row in defaults.iterrows():
        account_id     = row["account_id"]
        default_period = int(row["default_period"])

        acc = acct_idx.loc[account_id]
        type_garantie  = acc["type_garantie"]
        ratio_couv     = float(acc["ratio_couverture"])
        amount         = float(acc["credit_amount_xof"])
        annual_rate    = float(acc["annual_rate"])
        duration       = int(acc["duration_months"])

        # EAD mécanique : encours résiduel estimé au moment du défaut
        orig_period = int(acc["origination_month" if segment == "RETAIL" else "origination_quarter"])
        age = default_period - orig_period
        if segment == "CORPORATE":
            age = age * 3  # convertir trimestres en mois
        age = max(0, age)
        proportion_restante = max(0.0, 1.0 - age / max(duration, 1))
        ead = amount * proportion_restante

        # Taux directeur au moment du défaut
        macro_row = macro_by_period.get(default_period, list(macro_by_period.values())[-1])
        taux_directeur = float(macro_row["taux_directeur_bceao"])

        # Recovery rate — Beta(α, β) conditionnel au type de garantie
        alpha, beta = RECOVERY_RATE_BETA_PARAMS[type_garantie]
        recovery_rate = float(rng_rec.beta(alpha, beta))

        # Temps de recouvrement
        rp = RECOVERY_MONTHS_PARAMS[type_garantie]
        recovery_months = max(1, int(rng_rec.normal(rp["mean"], rp["std"])))

        # Workout cost
        wc_mean, wc_std = WORKOUT_COST_RATE_PARAMS["mean"], WORKOUT_COST_RATE_PARAMS["std"]
        workout_cost = float(np.clip(rng_rec.normal(wc_mean, wc_std), 0.01, 0.20))

        # Formule LGD bornée par construction
        recovery_brute      = float(np.clip(ratio_couv * recovery_rate, 0.0, 1.0))
        recovery_actualisee = recovery_brute / (1.0 + taux_directeur) ** (recovery_months / 12.0)
        recovery_net        = recovery_actualisee * (1.0 - workout_cost)
        lgd_observed        = 1.0 - recovery_net

        rows.append({
            "account_id":               account_id,
            "segment":                  segment,
            "default_period":           default_period,
            "exposure_at_default_xof":  round(ead, 2),
            "type_garantie":            type_garantie,
            "ratio_couverture":         round(ratio_couv, 4),
            "recovery_rate":            round(recovery_rate, 4),
            "recovery_months":          recovery_months,
            "workout_cost_rate":        round(workout_cost, 4),
            "taux_directeur_au_defaut": round(taux_directeur, 4),
            "recovery_net":             round(recovery_net, 4),
            "lgd_observed":             round(lgd_observed, 4),
        })

    return pd.DataFrame(rows)
