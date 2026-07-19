"""
stress_engine.py — StressEngine : Stress Testing macro
========================================================

Applique 3 scénarios macro au portefeuille et mesure
l'impact sur les PD, l'ECL et le RAROC.

Scénarios :
  Baseline : conditions actuelles (taux observés)
  Adverse  : choc modéré — hausse chômage +35%, croissance ×0.75,
             inflation +2pp, taux directeur +1pp
  Sévère   : choc fort — hausse chômage +70%, croissance ×0.45,
             inflation +4pp, taux directeur +2pp

Calibration des multiplicateurs :
  Ces multiplicateurs sont des hypothèses raisonnables pour
  marchés émergents d'Afrique de l'Ouest, calibrées sur :
  - Crises économiques africaines documentées (2008, 2020 COVID)
  - Rapports BCEAO (stress tests sectoriels disponibles)
  Source : hypothèse de travail — niveau de confiance moyen.
  Alternative : calibration sur séries macro historiques BCEAO.

Impact sur la PD :
  PD_stressed = PD_baseline × multiplicateur_pd(scénario, secteur)
  Le multiplicateur PD est dérivé de la sensibilité macro observée
  dans les données synthétiques Phase 2a.

Corrélation inter-scénario :
  Retail et Corporate sont stressés simultanément —
  un choc macro affecte les deux segments (pas de diversification
  naïve entre segments sous stress systémique).
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from engines.base_engine import BaseEngine
from engines.monte_carlo_engine import MonteCarloEngine


# ── Définition des scénarios ──────────────────────────────────

SCENARIOS = {
    "baseline": {
        "label":            "Baseline",
        "description":      "Conditions macroéconomiques actuelles",
        "macro": {
            "chomage_mult":   1.00,
            "croissance_mult":1.00,
            "inflation_add":  0.00,
            "taux_dir_add":   0.00,
        },
        "pd_multiplier_retail":    1.0,
        "pd_multiplier_corporate": 1.0,
    },
    "adverse": {
        "label":       "Adverse",
        "description": "Choc modéré — ralentissement économique régional",
        "macro": {
            "chomage_mult":   1.35,
            "croissance_mult":0.75,
            "inflation_add":  2.00,
            "taux_dir_add":   1.00,
        },
        "pd_multiplier_retail":    1.90,
        "pd_multiplier_corporate": 2.10,
    },
    "severe": {
        "label":       "Sévère",
        "description": "Choc fort — crise systémique (type COVID-2020)",
        "macro": {
            "chomage_mult":   1.70,
            "croissance_mult":0.45,
            "inflation_add":  4.00,
            "taux_dir_add":   2.00,
        },
        "pd_multiplier_retail":    3.10,
        "pd_multiplier_corporate": 3.80,
    },
}


class StressEngine(BaseEngine):
    """Engine de stress testing — 3 scénarios macro.

    Parameters
    ----------
    n_simulations : simulations Monte Carlo par scénario
    confidence    : niveau de confiance VaR/CVaR
    random_state  : seed
    """

    def __init__(
        self,
        n_simulations: int   = 10_000,
        confidence:    float = 0.95,
        random_state:  int   = 42,
        version:       str   = "1.0",
        role:          str   = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)
        self.n_simulations = n_simulations
        self.confidence    = confidence
        self.random_state  = random_state

        # Résultats après fit()
        self.results_      = {}   # {scenario: dict résultats}
        self.ecl_stressed_ = {}   # {scenario: DataFrame ECL stressé}

    def fit(
        self,
        ecl_df:    pd.DataFrame,
        y:         pd.Series | None = None,
        **kwargs,
    ) -> "StressEngine":
        """Applique les 3 scénarios au portefeuille ECL.

        Parameters
        ----------
        ecl_df : DataFrame produit par IFRS9Engine.compute_ecl()
        """
        for scenario_key, scenario in SCENARIOS.items():
            print(f"  [{scenario['label']}] application du scénario ...")

            # 1. Stresser les PD
            ecl_stressed = ecl_df.copy()

            mult_retail = scenario["pd_multiplier_retail"]
            mult_corp   = scenario["pd_multiplier_corporate"]

            mask_r = ecl_stressed["segment"] == "RETAIL"
            mask_c = ecl_stressed["segment"] == "CORPORATE"

            ecl_stressed.loc[mask_r, "pd_used"] = np.clip(
                ecl_stressed.loc[mask_r, "pd_used"] * mult_retail, 0.0, 1.0
            )
            ecl_stressed.loc[mask_c, "pd_used"] = np.clip(
                ecl_stressed.loc[mask_c, "pd_used"] * mult_corp, 0.0, 1.0
            )

            # 2. Recalculer ECL stressé
            ecl_stressed["ecl_xof"] = (
                ecl_stressed["pd_used"]
                * ecl_stressed["lgd"]
                * ecl_stressed["ead_xof"]
            )
            self.ecl_stressed_[scenario_key] = ecl_stressed

            # 3. Monte Carlo sur le portefeuille stressé
            mc = MonteCarloEngine(
                n_simulations=self.n_simulations,
                confidence=self.confidence,
                random_state=self.random_state,
            )
            mc.fit(ecl_stressed)

            # 4. Résumé ECL stressé
            ecl_total   = float(ecl_stressed["ecl_xof"].sum())
            ead_total   = float(ecl_stressed["ead_xof"].sum())
            coverage    = ecl_total / max(ead_total, 1)

            stage_dist = ecl_stressed.groupby("stage")["ecl_xof"].agg(
                ["sum", "count"]
            ).rename(columns={"sum": "ecl", "count": "n"})

            self.results_[scenario_key] = {
                "scenario":          scenario["label"],
                "description":       scenario["description"],
                "macro":             scenario["macro"],
                "pd_multiplier":     {
                    "retail":    mult_retail,
                    "corporate": mult_corp,
                },
                "ecl_total_mxof":    round(ecl_total / 1e6, 2),
                "ead_total_mxof":    round(ead_total / 1e6, 2),
                "coverage_ratio":    round(coverage, 4),
                "monte_carlo":       mc.metrics_,
                "stage_distribution": stage_dist.to_dict(),
                "n_accounts":        len(ecl_stressed),
            }

            el   = mc.metrics_["el_mxof"]
            var  = mc.metrics_["var_mxof"]
            cvar = mc.metrics_["cvar_mxof"]
            print(f"    ECL={ecl_total/1e6:.1f}M  Coverage={coverage:.2%}  "
                  f"EL={el:.1f}M  VaR={var:.1f}M  CVaR={cvar:.1f}M")

        self._mark_fitted({
            "scenarios":      list(SCENARIOS.keys()),
            "n_simulations":  self.n_simulations,
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne les ECL stressés pour chaque scénario (comme array)."""
        self._check_fitted()
        return np.array([
            self.results_[s]["ecl_total_mxof"]
            for s in ["baseline", "adverse", "severe"]
        ])

    def comparison_table(self) -> pd.DataFrame:
        """Tableau comparatif des 3 scénarios."""
        self._check_fitted()
        rows = []
        for key, res in self.results_.items():
            mc = res["monte_carlo"]
            rows.append({
                "scenario":          res["scenario"],
                "ecl_total_mxof":    res["ecl_total_mxof"],
                "coverage_ratio_pct":round(res["coverage_ratio"] * 100, 2),
                "el_mxof":           mc["el_mxof"],
                "var_95_mxof":       mc["var_mxof"],
                "cvar_95_mxof":      mc["cvar_mxof"],
                "ul_mxof":           mc["ul_mxof"],
                "pd_mult_retail":    res["pd_multiplier"]["retail"],
                "pd_mult_corporate": res["pd_multiplier"]["corporate"],
            })
        return pd.DataFrame(rows)

    def ecl_ratio_vs_baseline(self) -> dict:
        """Ratio ECL stressed / ECL baseline pour chaque scénario."""
        self._check_fitted()
        baseline_ecl = self.results_["baseline"]["ecl_total_mxof"]
        return {
            key: round(res["ecl_total_mxof"] / max(baseline_ecl, 0.01), 2)
            for key, res in self.results_.items()
        }

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "scenarios":     list(self.results_.keys()),
            "ecl_by_scenario": {
                k: v["ecl_total_mxof"]
                for k, v in self.results_.items()
            },
        })
        return base
