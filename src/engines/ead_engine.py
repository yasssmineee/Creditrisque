"""
ead_engine.py — EADEngine : Exposure at Default
================================================

Calcul de l'EAD par formule mécanique déterministe.

Contrairement à PD et LGD, l'EAD n'est pas un modèle
statistique — c'est une formule contractuelle calculable
à partir des caractéristiques connues du crédit.

Ce choix est délibéré :
  L'EAD dépend de caractéristiques contractuelles connues
  (montant initial, durée, taux, âge du crédit). Un modèle
  statistique introduirait une incertitude artificielle là
  où l'information est disponible.

Formules :

  Crédits amortissables (CONSO, EQUIPEMENT, IMMOBILIER) :
    EAD(t) = Capital_initial × max(0, 1 - t / durée_totale)
    Approximation linéaire du capital restant dû.
    Un crédit arrivé à maturité (t ≥ durée) a EAD = 0.

  Lignes revolving / BFR :
    EAD = Montant_ligne × Taux_utilisation_courant
    Si taux d'utilisation non disponible :
      EAD = Montant_ligne × CCF  (Credit Conversion Factor = 0.75)
    CCF = 0.75 : cohérent avec les pratiques bancaires standard
    pour les lignes BFR PME/ETI (Bâle II Annexe III).

EAD = 0 pour les crédits arrivés à maturité :
  Comportement économiquement correct — le capital est
  entièrement remboursé. Ces comptes ne contribuent pas
  à l'ECL du portefeuille actif.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from engines.base_engine import BaseEngine


class EADEngine(BaseEngine):
    """Engine EAD — formule mécanique déterministe.

    Parameters
    ----------
    ccf_bfr : Credit Conversion Factor pour les lignes BFR
              (0.75 par défaut — standard Bâle II)
    """

    CCF_DEFAULT = 0.75

    def __init__(
        self,
        ccf_bfr:  float = 0.75,
        version:  str = "1.0",
        role:     str = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)
        self.ccf_bfr = ccf_bfr

    # ── Formules unitaires (statiques) ────────────────────────

    @staticmethod
    def ead_amortissable(
        capital_initial: float,
        age_mois: int,
        duree_totale_mois: int,
    ) -> float:
        """EAD pour un crédit amortissable.

        Returns 0.0 si le crédit est arrivé à maturité.
        """
        if duree_totale_mois <= 0 or age_mois >= duree_totale_mois:
            return 0.0
        proportion_restante = 1.0 - age_mois / duree_totale_mois
        return float(capital_initial * max(0.0, proportion_restante))

    def ead_bfr(
        self,
        montant_ligne: float,
        taux_utilisation: float | None = None,
    ) -> float:
        """EAD pour une ligne BFR (revolving).

        Si taux_utilisation fourni → EAD = ligne × utilisation
        Sinon → EAD = ligne × CCF
        """
        if taux_utilisation is not None and not np.isnan(taux_utilisation):
            return float(montant_ligne * np.clip(taux_utilisation, 0.0, 1.0))
        return float(montant_ligne * self.ccf_bfr)

    # ── Calcul sur une ligne ───────────────────────────────────

    def _ead_one_row(self, row: pd.Series) -> float:
        """Calcule l'EAD pour une ligne du Feature Store."""
        # Lignes BFR (Corporate)
        if row.get("is_bfr", 0) == 1:
            util = row.get("util_last", None)
            return self.ead_bfr(row["credit_amount_xof"], util)

        # Crédits amortissables
        age = row.get("snapshot_age", 0)
        # Corporate : snapshot_age est en trimestres → convertir en mois
        if "snapshot_quarter" in row.index:
            age = int(age) * 3

        return self.ead_amortissable(
            capital_initial=row["credit_amount_xof"],
            age_mois=int(age),
            duree_totale_mois=int(row["duration_months"]),
        )

    # ── Interface publique ─────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None, **kwargs) -> "EADEngine":
        """Pas d'entraînement statistique — valide seulement les colonnes requises."""
        required = ["credit_amount_xof", "duration_months", "snapshot_age"]
        missing  = [c for c in required if c not in X.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes pour EAD : {missing}")

        self._mark_fitted({
            "ccf_bfr":   self.ccf_bfr,
            "n_comptes": len(X),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Calcule l'EAD pour chaque ligne du Feature Store.

        Parameters
        ----------
        X : DataFrame du Feature Store (Retail ou Corporate)

        Returns
        -------
        np.ndarray d'EAD ≥ 0 (en XOF)
        """
        self._check_fitted()
        return X.apply(self._ead_one_row, axis=1).values.astype(float)

    def validate(self, X: pd.DataFrame) -> dict:
        """Validation des contraintes économiques sur l'EAD calculée."""
        ead = self.predict(X)

        return {
            "ead_positive":   bool((ead >= 0).all()),
            "ead_le_initial": bool((ead <= X["credit_amount_xof"].values * 1.01).all()),
            "n_ead_zero":     int((ead == 0).sum()),
            "pct_ead_zero":   float((ead == 0).mean()),
            "ead_mean_xof":   float(ead.mean()),
            "ead_total_xof":  float(ead.sum()),
        }

    def summary(self) -> dict:
        base = super().summary()
        base.update({"ccf_bfr": self.ccf_bfr})
        return base
