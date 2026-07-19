"""
sicr_engine.py — SICREngine : Significant Increase in Credit Risk
==================================================================

Détecte les comptes dont le risque de crédit a significativement
augmenté depuis l'origination (passage Stage 1 → Stage 2 selon IFRS 9).

Critères SICR par segment :

  RETAIL :
    Critère 1 — DPD : dpd_worst_state ≥ 30 jours
    Critère 2 — Comportement : pct_months_late > 20% sur la fenêtre
    Critère 3 — Utilisation : ratio_couverture < 0.8 (détérioration garantie)
    → SICR = au moins 1 critère déclenché

  CORPORATE :
    Critère 1 — Rating : dégradation de 2+ crans depuis l'origination
    Critère 2 — Distress : z_score < 1.23 (zone distress Altman)
    Critère 3 — Macro : chomage en hausse + croissance négative
    → SICR = au moins 1 critère déclenché

Règles IFRS 9 sur le staging :
  Stage 1 : pas de SICR, pas de défaut       → ECL 12 mois
  Stage 2 : SICR détecté, pas de défaut      → ECL Lifetime
  Stage 3 : défaut avéré (DPD ≥ 90 jours)   → ECL Lifetime + PD=1

Note réglementaire :
  La présomption réfutable de SICR à DPD ≥ 30 jours est définie
  dans IFRS 9.B5.5.19. Cette présomption peut être réfutée si
  l'entité dispose d'informations raisonnables montrant que le
  risque de crédit n'a pas significativement augmenté.
  Dans notre implémentation, on ne réfute pas la présomption —
  approche conservatrice alignée avec les pratiques bancaires BCEAO.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from engines.base_engine import BaseEngine


# ── Seuils SICR (configurables) ───────────────────────────────
RETAIL_DPD_THRESHOLD        = 30    # jours
RETAIL_LATE_RATE_THRESHOLD  = 0.20  # 20% des mois en retard
RETAIL_COVERAGE_THRESHOLD   = 0.80  # ratio couverture minimum

CORPORATE_RATING_DOWNGRADE  = 2     # nombre de crans de dégradation
CORPORATE_ZSCORE_DISTRESS   = 1.23  # seuil zone distress Altman Z"-Score
CORPORATE_MACRO_CHOMAGE_INC = 0.01  # hausse chômage > 1%
CORPORATE_MACRO_GROWTH_NEG  = 0.0   # croissance négative

# Définition ordonnée des ratings (ordre croissant de risque)
RATING_ORDER = {"AAA":0,"AA":1,"A":2,"BBB":3,"BB":4,"B":5,"CCC":6,"D":7}


class SICREngine(BaseEngine):
    """Engine SICR — détection augmentation significative du risque.

    Parameters
    ----------
    segment : "RETAIL" | "CORPORATE"
    """

    def __init__(
        self,
        segment: str = "RETAIL",
        version: str = "1.0",
        role:    str = "production",
    ):
        super().__init__(segment=segment, version=version, role=role)

        self.thresholds_ = self._init_thresholds()

    def _init_thresholds(self) -> dict:
        if self.segment == "RETAIL":
            return {
                "dpd_threshold":        RETAIL_DPD_THRESHOLD,
                "late_rate_threshold":  RETAIL_LATE_RATE_THRESHOLD,
                "coverage_threshold":   RETAIL_COVERAGE_THRESHOLD,
            }
        return {
            "rating_downgrade":     CORPORATE_RATING_DOWNGRADE,
            "zscore_distress":      CORPORATE_ZSCORE_DISTRESS,
            "macro_chomage_inc":    CORPORATE_MACRO_CHOMAGE_INC,
            "macro_growth_neg":     CORPORATE_MACRO_GROWTH_NEG,
        }

    # ── SICR Retail ────────────────────────────────────────────

    def _sicr_retail(self, row: pd.Series) -> dict:
        """Évalue les critères SICR pour un compte Retail."""
        c1_dpd       = row.get("dpd_worst_state", 0) >= self.thresholds_["dpd_threshold"]
        c2_late_rate = row.get("pct_months_late", 0) > self.thresholds_["late_rate_threshold"]
        c3_coverage  = row.get("ratio_couverture", 1) < self.thresholds_["coverage_threshold"]

        return {
            "sicr_c1_dpd":       bool(c1_dpd),
            "sicr_c2_late_rate": bool(c2_late_rate),
            "sicr_c3_coverage":  bool(c3_coverage),
            "sicr_triggered":    bool(c1_dpd or c2_late_rate or c3_coverage),
        }

    # ── SICR Corporate ─────────────────────────────────────────

    def _sicr_corporate(self, row: pd.Series) -> dict:
        """Évalue les critères SICR pour un compte Corporate."""
        # C1 : dégradation rating
        rating_init    = RATING_ORDER.get(row.get("rating_initial", "BBB"), 3)
        rating_current = RATING_ORDER.get(row.get("rating_current", "BBB"), 3)
        downgrade      = rating_current - rating_init
        c1_rating      = downgrade >= self.thresholds_["rating_downgrade"]

        # C2 : zone distress Altman
        c2_distress = row.get("z_score", 3.0) < self.thresholds_["zscore_distress"]

        # C3 : choc macro
        c3_macro = (
            row.get("macro_dev_chomage", 0) > self.thresholds_["macro_chomage_inc"]
            and row.get("macro_croissance", 1) < self.thresholds_["macro_growth_neg"]
        )

        return {
            "sicr_c1_rating":   bool(c1_rating),
            "sicr_c2_distress": bool(c2_distress),
            "sicr_c3_macro":    bool(c3_macro),
            "sicr_triggered":   bool(c1_rating or c2_distress or c3_macro),
        }

    # ── Staging IFRS 9 ─────────────────────────────────────────

    @staticmethod
    def assign_stage(
        is_default:      bool,
        sicr_triggered:  bool,
        dpd_worst_state: float = 0,
    ) -> int:
        """Assigne le Stage IFRS 9 (1, 2 ou 3).

        Stage 3 : défaut avéré (DPD ≥ 90 consécutifs)
        Stage 2 : SICR déclenché, pas de défaut
        Stage 1 : ni SICR, ni défaut
        """
        if is_default or dpd_worst_state >= 90:
            return 3
        if sicr_triggered:
            return 2
        return 1

    # ── Interface publique ─────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None, **kwargs) -> "SICREngine":
        """Pas d'entraînement — les règles SICR sont déterministes.
        Valide uniquement les colonnes requises.
        """
        if self.segment == "RETAIL":
            required = ["dpd_worst_state", "pct_months_late"]
        else:
            required = ["z_score"]

        missing = [c for c in required if c not in X.columns]
        if missing:
            print(f"  ⚠️  Colonnes SICR manquantes (non bloquant) : {missing}")

        self._mark_fitted({
            "thresholds":  self.thresholds_,
            "n_accounts":  len(X),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne le Stage IFRS 9 (1, 2 ou 3) pour chaque compte.

        Parameters
        ----------
        X : Feature Store (Retail ou Corporate)

        Returns
        -------
        np.ndarray d'entiers (1, 2 ou 3)
        """
        self._check_fitted()
        results = self.predict_detailed(X)
        return results["stage"].values

    def predict_detailed(self, X: pd.DataFrame) -> pd.DataFrame:
        """Retourne le Stage + détail des critères SICR pour chaque compte."""
        self._check_fitted()
        rows = []

        for _, row in X.iterrows():
            if self.segment == "RETAIL":
                sicr_detail = self._sicr_retail(row)
                is_default  = bool(row.get("is_currently_default", False))
            else:
                sicr_detail = self._sicr_corporate(row)
                is_default  = bool(row.get("is_currently_default", False))

            # Stage 3 = défaut ACTUEL uniquement (is_currently_default=True)
            # dpd_worst_state = pire DPD historique → ne déclenche pas Stage 3
            # Un compte ayant eu DPD90 par le passé mais régularisé → Stage 1 ou 2
            stage = self.assign_stage(
                is_default      = is_default,
                sicr_triggered  = sicr_detail["sicr_triggered"],
                dpd_worst_state = 90 if is_default else 0,
            )
            rows.append({**sicr_detail, "stage": stage, "is_default": is_default})

        return pd.DataFrame(rows, index=X.index)

    def stage_distribution(self, X: pd.DataFrame) -> pd.DataFrame:
        """Résumé de la distribution des Stages sur le portefeuille."""
        stages = self.predict(X)
        total  = len(stages)
        dist   = []
        for s in [1, 2, 3]:
            n = int((stages == s).sum())
            dist.append({
                "stage":   s,
                "n":       n,
                "pct":     round(n / total * 100, 2),
                "label":   {1: "Sain", 2: "SICR", 3: "Défaut"}[s],
            })
        return pd.DataFrame(dist)

    def summary(self) -> dict:
        base = super().summary()
        base.update({"thresholds": self.thresholds_})
        return base
