"""
calibration_module.py — CalibrationModule
==========================================

Module de calibration des probabilités PD.
Logique entièrement contenue dans la classe.

Problème résolu :
  Les modèles entraînés avec class_weight='balanced' ou
  scale_pos_weight produisent des PD brutes décalées vers 0.5
  (ex: PD brute=46% pour un taux de défaut réel de 1.34%).
  La calibration ramène les probabilités vers la distribution
  réelle sans dégrader l'AUC (le rang des scores est préservé).

Méthodes supportées :
  "platt"    → Platt Scaling (régression logistique sur les scores)
               Standard bancaire. Stable sur petits jeux de calibration.
               Extrapolation correcte hors de la plage d'entraînement.

  "isotonic" → Régression isotonique (fonction croissante non-paramétrique)
               Plus flexible mais peut overfitter sur petits jeux.
               Utilisée comme méthode de comparaison.

  "both"     → Entraîne les deux. compare() retourne la meilleure méthode
               selon le Brier Score sur le jeu de calibration.
"""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


class CalibrationModule:
    """Module de calibration des probabilités brutes → PD réalistes.

    Usage
    -----
    cal = CalibrationModule(method="both")
    cal.fit(raw_proba_calib, y_calib)
    pd_calibrated = cal.transform(raw_proba_test)          # méthode principale
    pd_isotonic   = cal.transform(raw_proba_test, "isotonic")
    report        = cal.compare(raw_proba_test, y_test)
    """

    METHODS = ("platt", "isotonic", "both")

    def __init__(self, method: str = "both"):
        if method not in self.METHODS:
            raise ValueError(f"method doit être dans {self.METHODS}, reçu: {method!r}")
        self.method     = method
        self.is_fitted_ = False
        self._platt     = None
        self._isotonic  = None
        self._default   = None   # méthode recommandée après compare()

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "CalibrationModule":
        """Entraîne le(s) calibrateur(s).

        Parameters
        ----------
        raw_proba : probabilités brutes du modèle, shape (n,)
        y_true    : labels réels 0/1, shape (n,)
        """
        raw = np.asarray(raw_proba, dtype=float).ravel()
        y   = np.asarray(y_true,   dtype=float).ravel()

        if self.method in ("platt", "both"):
            # Régression logistique sur les scores bruts → Platt scaling
            self._platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=500)
            self._platt.fit(raw.reshape(-1, 1), y)

        if self.method in ("isotonic", "both"):
            self._isotonic = IsotonicRegression(out_of_bounds="clip")
            self._isotonic.fit(raw, y)

        # Méthode par défaut : platt si disponible
        self._default = "platt" if self.method in ("platt", "both") else "isotonic"
        self.is_fitted_ = True
        return self

    def transform(
        self,
        raw_proba: np.ndarray,
        use_method: str | None = None,
    ) -> np.ndarray:
        """Calibre les probabilités brutes.

        Parameters
        ----------
        raw_proba  : probabilités brutes, shape (n,)
        use_method : "platt" | "isotonic" | None (→ méthode par défaut)

        Returns
        -------
        np.ndarray de PD calibrées ∈ [0, 1]
        """
        if not self.is_fitted_:
            raise RuntimeError("CalibrationModule non entraîné — appelez fit() d'abord.")

        method = use_method or self._default
        raw    = np.asarray(raw_proba, dtype=float).ravel()

        if method == "platt":
            if self._platt is None:
                raise RuntimeError("Calibrateur Platt non disponible (method != 'platt' ou 'both').")
            return self._platt.predict_proba(raw.reshape(-1, 1))[:, 1]

        if method == "isotonic":
            if self._isotonic is None:
                raise RuntimeError("Calibrateur isotonique non disponible.")
            return self._isotonic.transform(raw)

        raise ValueError(f"Méthode inconnue: {method!r}")

    def compare(
        self,
        raw_proba: np.ndarray,
        y_true: np.ndarray,
    ) -> dict:
        """Compare les deux méthodes sur un jeu de test.

        Disponible uniquement si method='both'.
        Met à jour self._default avec la méthode la plus précise (Brier).

        Returns
        -------
        dict avec Brier Score, PD moyenne et méthode recommandée
        """
        if self.method != "both":
            raise RuntimeError("compare() nécessite method='both'.")
        if not self.is_fitted_:
            raise RuntimeError("CalibrationModule non entraîné.")

        raw = np.asarray(raw_proba, dtype=float).ravel()
        y   = np.asarray(y_true,   dtype=float).ravel()

        pd_platt    = self.transform(raw, "platt")
        pd_isotonic = self.transform(raw, "isotonic")

        brier_raw      = float(brier_score_loss(y, np.clip(raw, 1e-7, 1-1e-7)))
        brier_platt    = float(brier_score_loss(y, pd_platt))
        brier_isotonic = float(brier_score_loss(y, pd_isotonic))

        # Mise à jour de la méthode par défaut
        self._default = "platt" if brier_platt <= brier_isotonic else "isotonic"

        return {
            "taux_reel":           float(y.mean()),
            "pd_brute_moy":        float(raw.mean()),
            "pd_platt_moy":        float(pd_platt.mean()),
            "pd_isotonic_moy":     float(pd_isotonic.mean()),
            "brier_brut":          brier_raw,
            "brier_platt":         brier_platt,
            "brier_isotonic":      brier_isotonic,
            "methode_recommandee": self._default,
        }

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted_ else "not fitted"
        return f"CalibrationModule(method={self.method!r}, default={self._default!r}, {status})"
