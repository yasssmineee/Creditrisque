"""
base_engine.py — BaseEngine : classe abstraite commune
=======================================================

Tous les engines héritent de cette classe.
Interface sklearn-compatible (BaseEstimator).

Responsabilités :
  - Définir le contrat commun (fit / predict)
  - Gérer les métadonnées (segment, version, rôle)
  - Sérialisation joblib
  - Vérification d'état (fitted / not fitted)
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


class BaseEngine(BaseEstimator, ABC):
    """Classe abstraite commune à tous les Credit Risk Engines.

    Paramètres
    ----------
    segment : "RETAIL" | "CORPORATE" | "ALL"
    version : version sémantique (ex: "1.0")
    role    : "champion" | "challenger" | "baseline" | "production"
    """

    def __init__(
        self,
        segment: str = "ALL",
        version: str = "1.0",
        role: str = "champion",
    ):
        self.segment    = segment
        self.version    = version
        self.role       = role

        # Attributs d'état — suffixe _ par convention sklearn
        self.is_fitted_  = False
        self.fitted_at_  = None
        self.metadata_   = {}

    # ── Contrat abstrait ───────────────────────────────────────

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "BaseEngine":
        """Entraîne l'engine. Doit retourner self."""
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Inférence principale. Retourne un array numpy."""
        ...

    # ── Utilitaires communs ────────────────────────────────────

    def _mark_fitted(self, metadata: dict | None = None) -> None:
        self.is_fitted_ = True
        self.fitted_at_ = datetime.now().isoformat()
        if metadata:
            self.metadata_.update(metadata)

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"{self.__class__.__name__} non entraîné — "
                "appelez fit() avant predict()."
            )

    # ── Sérialisation ──────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Sauvegarde l'engine complet (modèle + calibrateurs + état)."""
        self._check_fitted()
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "BaseEngine":
        """Charge un engine depuis un fichier joblib."""
        engine = joblib.load(Path(path))
        return engine

    # ── Résumé pour le Model Inventory ────────────────────────

    def summary(self) -> dict:
        return {
            "engine_class": self.__class__.__name__,
            "segment":      self.segment,
            "version":      self.version,
            "role":         self.role,
            "is_fitted":    self.is_fitted_,
            "fitted_at":    self.fitted_at_,
            **self.metadata_,
        }

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted_ else "not fitted"
        return (
            f"{self.__class__.__name__}("
            f"segment={self.segment!r}, "
            f"role={self.role!r}, "
            f"{status})"
        )
