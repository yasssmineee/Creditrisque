"""
monte_carlo_engine.py — MonteCarloEngine : Distribution des pertes
===================================================================

Simule la distribution des pertes du portefeuille par Monte Carlo.

Modèle de corrélation :
  Les défauts ne sont pas indépendants — en période de stress,
  plusieurs clients défautent simultanément (contagion macro).
  On utilise un modèle à facteur commun inspiré de Bâle II :

    X_i = √ρ × Z + √(1-ρ) × ε_i

  où :
    Z    = facteur systémique (macro commun à tous les comptes)
    ε_i  = facteur idiosyncratique (risque propre au compte i)
    ρ    = corrélation d'actifs (0.12 Retail, 0.20 Corporate — Bâle II IRB)

  Le compte i défaute si X_i < N⁻¹(PD_i)
  où N⁻¹ est l'inverse de la CDF normale.

Métriques produites :
  EL   : Expected Loss = E[Pertes] = moyenne des simulations
  VaR  : Value at Risk au niveau de confiance α (95%)
         Perte maximale dans (1-α)% des cas
  CVaR : Conditional VaR = Expected Shortfall
         Perte moyenne au-delà de la VaR — plus conservative
  UL   : Unexpected Loss = VaR - EL
         Capital économique nécessaire pour absorber les pertes
         inattendues (au-delà de l'espérance)

Hypothèses documentées :
  - ρ_Retail = 0.12 : cohérent avec Bâle II (Annexe A, §272)
  - ρ_Corporate = 0.20 : cohérent avec Bâle II (§272 pour PME/ETI)
  - LGD fixée à la valeur prédite par le modèle (pas stochastique)
    → simplification acceptable pour ce niveau d'analyse ;
    une LGD stochastique (Beta) serait l'amélioration naturelle
  - EAD fixée (pas de modèle CCF stochastique)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

from engines.base_engine import BaseEngine


# ── Corrélations d'actifs (Bâle II IRB) ──────────────────────
RHO_RETAIL    = 0.12  # Retail : ρ = 12% (Bâle II §272)
RHO_CORPORATE = 0.20  # Corporate : ρ = 20% (Bâle II §272)


class MonteCarloEngine(BaseEngine):
    """Engine Monte Carlo — distribution des pertes portefeuille.

    Parameters
    ----------
    n_simulations : nombre de simulations (standard : 10 000)
    confidence    : niveau de confiance pour VaR/CVaR (0.95)
    random_state  : seed de reproductibilité
    rho_retail    : corrélation d'actifs Retail (Bâle II = 0.12)
    rho_corporate : corrélation d'actifs Corporate (Bâle II = 0.20)
    """

    def __init__(
        self,
        n_simulations: int   = 10_000,
        confidence:    float = 0.95,
        random_state:  int   = 42,
        rho_retail:    float = RHO_RETAIL,
        rho_corporate: float = RHO_CORPORATE,
        version:       str   = "1.0",
        role:          str   = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)
        self.n_simulations = n_simulations
        self.confidence    = confidence
        self.random_state  = random_state
        self.rho_retail    = rho_retail
        self.rho_corporate = rho_corporate

        # Résultats après fit()
        self.loss_distribution_  = None   # array (n_simulations,)
        self.metrics_            = {}
        self.segment_metrics_    = {}

    def fit(
        self,
        ecl_df: pd.DataFrame,
        y:      pd.Series | None = None,
        **kwargs,
    ) -> "MonteCarloEngine":
        """Lance la simulation Monte Carlo sur le portefeuille ECL.

        Parameters
        ----------
        ecl_df : DataFrame produit par IFRS9Engine.compute_ecl()
                 colonnes : account_id, segment, pd_used, lgd, ead_xof, ecl_xof
        """
        print(f"  Monte Carlo : {self.n_simulations:,} simulations ...")

        rng = np.random.default_rng(self.random_state)

        # Séparer Retail et Corporate
        retail  = ecl_df[ecl_df["segment"] == "RETAIL"].copy()
        corp    = ecl_df[ecl_df["segment"] == "CORPORATE"].copy()

        # Simulation par segment
        losses_retail = self._simulate_segment(retail, self.rho_retail, rng)
        losses_corp   = self._simulate_segment(corp, self.rho_corporate, rng)

        # Pertes totales = somme des deux segments
        self.loss_distribution_ = losses_retail + losses_corp

        # Métriques globales
        self.metrics_ = self._compute_metrics(
            self.loss_distribution_, "portfolio"
        )

        # Métriques par segment
        self.segment_metrics_ = {
            "RETAIL":    self._compute_metrics(losses_retail, "RETAIL"),
            "CORPORATE": self._compute_metrics(losses_corp, "CORPORATE"),
        }

        self._mark_fitted({
            "n_simulations":    self.n_simulations,
            "confidence":       self.confidence,
            "rho_retail":       self.rho_retail,
            "rho_corporate":    self.rho_corporate,
            "metrics":          self.metrics_,
        })
        return self

    def _simulate_segment(
        self,
        seg_df: pd.DataFrame,
        rho:    float,
        rng:    np.random.Generator,
    ) -> np.ndarray:
        """Simule les pertes pour un segment via modèle à facteur commun.

        Returns
        -------
        np.ndarray de shape (n_simulations,) — pertes en XOF
        """
        if len(seg_df) == 0:
            return np.zeros(self.n_simulations)

        pd_arr  = seg_df["pd_used"].values.astype(float)
        lgd_arr = seg_df["lgd"].values.astype(float)
        ead_arr = seg_df["ead_xof"].values.astype(float)
        n       = len(pd_arr)

        # Seuil de défaut pour chaque compte : N⁻¹(PD_i)
        pd_clipped = np.clip(pd_arr, 1e-6, 1-1e-6)
        threshold  = stats.norm.ppf(pd_clipped)  # shape (n,)

        # Simulation Monte Carlo
        losses = np.zeros(self.n_simulations)

        for sim in range(self.n_simulations):
            # Facteur systémique commun (macro)
            Z = rng.standard_normal()

            # Facteur idiosyncratique par compte
            eps = rng.standard_normal(n)

            # Score composite par compte
            X = np.sqrt(rho) * Z + np.sqrt(1 - rho) * eps

            # Défaut si X_i < seuil_i
            defaults = X < threshold

            # Perte = LGD × EAD pour les comptes en défaut
            losses[sim] = np.sum(defaults * lgd_arr * ead_arr)

        return losses

    def _compute_metrics(
        self,
        losses: np.ndarray,
        label:  str,
    ) -> dict:
        """Calcule EL, VaR, CVaR, UL à partir de la distribution des pertes."""
        el   = float(np.mean(losses))
        var  = float(np.percentile(losses, self.confidence * 100))
        cvar = float(np.mean(losses[losses >= var]))
        ul   = float(var - el)

        return {
            "label":           label,
            "el_xof":          el,
            "var_xof":         var,
            "cvar_xof":        cvar,
            "ul_xof":          ul,
            "confidence":      self.confidence,
            "el_mxof":         round(el / 1e6, 2),
            "var_mxof":        round(var / 1e6, 2),
            "cvar_mxof":       round(cvar / 1e6, 2),
            "ul_mxof":         round(ul / 1e6, 2),
            "loss_min_mxof":   round(float(losses.min()) / 1e6, 2),
            "loss_max_mxof":   round(float(losses.max()) / 1e6, 2),
            "loss_std_mxof":   round(float(losses.std()) / 1e6, 2),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne la distribution des pertes simulées."""
        self._check_fitted()
        return self.loss_distribution_

    def get_loss_percentiles(self) -> pd.DataFrame:
        """Distribution complète des pertes par percentile."""
        self._check_fitted()
        percentiles = [50, 75, 90, 95, 99, 99.9]
        return pd.DataFrame({
            "percentile": percentiles,
            "loss_mxof":  [
                round(float(np.percentile(self.loss_distribution_, p)) / 1e6, 2)
                for p in percentiles
            ],
        })

    def print_report(self) -> None:
        """Affiche le rapport Monte Carlo."""
        self._check_fitted()
        m = self.metrics_
        print(f"\n  Monte Carlo ({self.n_simulations:,} simulations, "
              f"confiance {self.confidence:.0%}) :")
        print(f"    EL   (Expected Loss)    : {m['el_mxof']:>10.2f} M XOF")
        print(f"    VaR  ({self.confidence:.0%})              : {m['var_mxof']:>10.2f} M XOF")
        print(f"    CVaR ({self.confidence:.0%})              : {m['cvar_mxof']:>10.2f} M XOF")
        print(f"    UL   (Unexpected Loss)  : {m['ul_mxof']:>10.2f} M XOF")
        print(f"    Perte max simulée       : {m['loss_max_mxof']:>10.2f} M XOF")

        for seg, sm in self.segment_metrics_.items():
            print(f"\n  {seg} :")
            print(f"    EL={sm['el_mxof']:.2f}M  VaR={sm['var_mxof']:.2f}M  "
                  f"CVaR={sm['cvar_mxof']:.2f}M  UL={sm['ul_mxof']:.2f}M")

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "n_simulations": self.n_simulations,
            "confidence":    self.confidence,
            "metrics":       self.metrics_,
        })
        return base
