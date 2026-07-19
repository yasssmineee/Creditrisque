"""
Générateur Macro Baseline — Niveau 0 du DAG
=============================================

Simule une trajectoire macro-économique sur 60 mois via un processus
Ornstein-Uhlenbeck discret (mean-reverting) pour 4 variables :
  - Taux directeur BCEAO
  - Croissance PIB annualisée
  - Inflation YoY
  - Taux de chômage

Le processus OU est le standard pour simuler des variables économiques
qui oscillent autour d'un niveau de long terme sans dériver indéfiniment.

Formule discrète :
  X(t+1) = X(t) + θ × (μ - X(t)) × Δt + σ × √Δt × ε(t)
  ε(t) ~ N(0, 1)
  Δt = 1/12 (mois)

Ce module est déterministe étant donné SEED_MASTER — la trajectoire
macro est identique à chaque exécution.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from synthetic.config import (
    HORIZON_MONTHS, MACRO_LONG_TERM, MACRO_MEAN_REVERSION_SPEED,
    MACRO_VOLATILITY, make_rng,
)


def generate_macro_baseline() -> pd.DataFrame:
    """Génère la trajectoire macro Baseline sur HORIZON_MONTHS mois.

    Retourne un DataFrame avec colonnes :
      month (1..60),
      taux_directeur_bceao, croissance_pib_annualisee,
      inflation_yoy, taux_chomage,
      dev_taux (déviation vs μ long terme),
      dev_croissance, dev_inflation, dev_chomage
    """
    rng = make_rng("macro_baseline")
    dt  = 1 / 12

    variables = list(MACRO_LONG_TERM.keys())
    n = HORIZON_MONTHS

    values = {v: np.zeros(n + 1) for v in variables}
    for v in variables:
        values[v][0] = MACRO_LONG_TERM[v]  # on part du niveau long terme

    for t in range(n):
        for v in variables:
            theta = MACRO_MEAN_REVERSION_SPEED[v]
            mu    = MACRO_LONG_TERM[v]
            sigma = MACRO_VOLATILITY[v]
            eps   = rng.standard_normal()
            values[v][t + 1] = (
                values[v][t]
                + theta * (mu - values[v][t]) * dt
                + sigma * np.sqrt(dt) * eps
            )

    rows = []
    for t in range(1, n + 1):
        row = {"month": t}
        for v in variables:
            row[v] = float(values[v][t])
        rows.append(row)

    df = pd.DataFrame(rows)

    # Déviations par rapport au niveau de long terme (utilisées dans le DAG)
    df["dev_taux"]      = df["taux_directeur_bceao"]      - MACRO_LONG_TERM["taux_directeur_bceao"]
    df["dev_croissance"]= df["croissance_pib_annualisee"] - MACRO_LONG_TERM["croissance_pib_annualisee"]
    df["dev_inflation"] = df["inflation_yoy"]              - MACRO_LONG_TERM["inflation_yoy"]
    df["dev_chomage"]   = df["taux_chomage"]               - MACRO_LONG_TERM["taux_chomage"]

    return df


def get_macro_at_month(macro_df: pd.DataFrame, month: int) -> dict:
    """Retourne les valeurs macro (absolues et déviations) pour un mois donné."""
    row = macro_df[macro_df["month"] == month].iloc[0]
    return row.to_dict()
