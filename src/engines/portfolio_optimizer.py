"""
portfolio_optimizer.py — PortfolioOptimizer : simulation refus
==============================================================

Répond à la question du directeur :
  "Que se passe-t-il si on refuse les X% de clients les plus risqués ?"

Simule l'impact sur RAROC, ECL, EAD et profit d'une politique
d'octroi plus restrictive, en filtrant les comptes par PD décroissante.

Logique :
  1. Trier les comptes par PD décroissante
  2. "Refuser" les X% les plus risqués (les exclure du portefeuille)
  3. Recalculer ECL, EAD, RAROC sur le portefeuille résiduel
  4. Comparer avec le portefeuille complet (baseline)

Hypothèse :
  Le taux d'intérêt et la marge brute sont supposés constants.
  Un modèle de pricing dynamique (Phase 7) affinera cette estimation.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


class PortfolioOptimizer:
    """Simulateur d'impact d'une politique d'octroi restrictive.

    Usage :
        opt = PortfolioOptimizer(hurdle_rate=0.13)
        opt.fit(ecl_df, annual_rate_col="annual_rate")
        results = opt.simulate_rejection(pct_rejected=[0.01, 0.05, 0.10, 0.15, 0.20])
        opt.print_report(results)
    """

    def __init__(
        self,
        hurdle_rate:    float = 0.13,   # coût des fonds propres UEMOA
        capital_ratio:  float = 0.08,   # ratio de capital Bâle II
        opex_rate:      float = 0.02,   # coûts opérationnels / EAD
    ):
        self.hurdle_rate   = hurdle_rate
        self.capital_ratio = capital_ratio
        self.opex_rate     = opex_rate

        self.portfolio_     = None
        self.baseline_raroc = None
        self.is_fitted_     = False

    def fit(
        self,
        ecl_df:          pd.DataFrame,
        annual_rate_col: str = "annual_rate",
    ) -> "PortfolioOptimizer":
        """Prépare le portefeuille pour l'optimisation.

        Parameters
        ----------
        ecl_df          : DataFrame de l'IFRS9Engine avec PD, LGD, EAD, ECL
        annual_rate_col : colonne du taux annuel (si disponible)
        """
        df = ecl_df.copy()

        # Taux annuel moyen si non disponible
        if annual_rate_col not in df.columns:
            df["annual_rate"] = 0.145  # taux moyen hypothèse UEMOA

        # Revenu brut par compte = EAD × taux annuel
        df["revenu_brut_xof"] = df["ead_xof"] * df.get("annual_rate", 0.145)

        # Capital économique par compte = EAD × ratio capital
        df["capital_eco_xof"] = df["ead_xof"] * self.capital_ratio

        # RAROC par compte
        # RAROC = (Revenu brut - ECL - OpEx) / Capital économique
        df["opex_xof"]  = df["ead_xof"] * self.opex_rate
        df["raroc"]     = (
            (df["revenu_brut_xof"] - df["ecl_xof"] - df["opex_xof"])
            / df["capital_eco_xof"].replace(0, np.nan)
        ).fillna(0)

        self.portfolio_ = df.sort_values("pd_used", ascending=False).reset_index(drop=True)

        # RAROC baseline (portefeuille complet)
        total_rev   = df["revenu_brut_xof"].sum()
        total_ecl   = df["ecl_xof"].sum()
        total_opex  = df["opex_xof"].sum()
        total_cap   = df["capital_eco_xof"].sum()
        self.baseline_raroc = (total_rev - total_ecl - total_opex) / max(total_cap, 1)

        self.is_fitted_ = True
        return self

    def simulate_rejection(
        self,
        pct_rejected: list[float] | None = None,
    ) -> pd.DataFrame:
        """Simule l'impact de différents taux de refus.

        Parameters
        ----------
        pct_rejected : liste de pourcentages de refus à simuler
                       ex: [0.01, 0.05, 0.10, 0.15, 0.20]

        Returns
        -------
        DataFrame avec pour chaque taux de refus :
            ecl_xof, ead_xof, raroc, delta_raroc, n_refused
        """
        if not self.is_fitted_:
            raise RuntimeError("PortfolioOptimizer non entraîné — appelez fit() d'abord.")

        if pct_rejected is None:
            pct_rejected = [0.0, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30]

        n_total = len(self.portfolio_)
        rows    = []

        for pct in pct_rejected:
            n_refused = int(n_total * pct)
            # Conserver les (1-pct)% moins risqués
            residual  = self.portfolio_.iloc[n_refused:].copy()

            if len(residual) == 0:
                continue

            total_ecl  = float(residual["ecl_xof"].sum())
            total_ead  = float(residual["ead_xof"].sum())
            total_rev  = float(residual["revenu_brut_xof"].sum())
            total_opex = float(residual["opex_xof"].sum())
            total_cap  = float(residual["capital_eco_xof"].sum())

            raroc       = (total_rev - total_ecl - total_opex) / max(total_cap, 1)
            delta_raroc = raroc - self.baseline_raroc
            coverage    = total_ecl / max(total_ead, 1)

            # Profit net
            profit_net = total_rev - total_ecl - total_opex

            # PD moyenne pondérée résiduelle
            pd_moy_pond = (
                (residual["pd_used"] * residual["ead_xof"]).sum()
                / max(total_ead, 1)
            )

            rows.append({
                "pct_refused":       round(pct * 100, 1),
                "n_refused":         n_refused,
                "n_residual":        len(residual),
                "ecl_mxof":          round(total_ecl / 1e6, 2),
                "ead_mxof":          round(total_ead / 1e6, 2),
                "coverage_pct":      round(coverage * 100, 2),
                "raroc":             round(raroc, 4),
                "raroc_pct":         round(raroc * 100, 2),
                "delta_raroc_pp":    round(delta_raroc * 100, 2),
                "profit_net_mxof":   round(profit_net / 1e6, 2),
                "pd_moy_pond_pct":   round(pd_moy_pond * 100, 4),
                "above_hurdle":      raroc >= self.hurdle_rate,
            })

        return pd.DataFrame(rows)

    def optimal_cutoff(
        self,
        results_df:  pd.DataFrame,
        objective:   str = "raroc",
    ) -> dict:
        """Identifie le taux de refus optimal.

        Parameters
        ----------
        results_df : résultats de simulate_rejection()
        objective  : "raroc" (maximiser RAROC) ou "profit" (maximiser profit)

        Returns
        -------
        dict avec le taux de refus optimal et les métriques correspondantes
        """
        if objective == "raroc":
            opt_row = results_df.loc[results_df["raroc"].idxmax()]
        else:
            opt_row = results_df.loc[results_df["profit_net_mxof"].idxmax()]

        return opt_row.to_dict()

    def print_report(self, results_df: pd.DataFrame) -> None:
        """Affiche le rapport d'optimisation."""
        print(f"\n  RAROC baseline (portefeuille complet) : {self.baseline_raroc:.2%}")
        print(f"  Hurdle rate : {self.hurdle_rate:.2%}")
        print()
        print(f"  {'Refus%':>6} {'N refusés':>10} {'ECL (M)':>10} "
              f"{'RAROC':>8} {'ΔRAROC (pp)':>12} {'Profit (M)':>12}")
        print("  " + "-" * 65)
        for _, row in results_df.iterrows():
            marker = " ← OPTIMAL" if row["raroc"] == results_df["raroc"].max() else ""
            print(f"  {row['pct_refused']:>5.1f}%  {row['n_refused']:>10,}  "
                  f"{row['ecl_mxof']:>10.1f}  {row['raroc_pct']:>7.2f}%  "
                  f"{row['delta_raroc_pp']:>+11.2f}  {row['profit_net_mxof']:>11.1f}"
                  f"{marker}")
