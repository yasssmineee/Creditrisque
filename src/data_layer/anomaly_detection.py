"""
anomaly_detection.py — Anomaly Detection Engine
================================================

Deux niveaux de détection :
  Niveau 1 : Business Rules (rapide, déterministe)
  Niveau 2 : Isolation Forest + LOF (entraînés sur Feature Store Global)

Les modèles ML voient uniquement les features numériques,
jamais le document brut.

Entraînement sur le Feature Store synthétique (20 000+ clients)
→ représente la distribution "normale" du portefeuille.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

ROUTING_AUTO   = "AUTO"
ROUTING_REVIEW = "MANUAL_REVIEW"
SEVERITY_LOW   = "LOW"
SEVERITY_MED   = "MEDIUM"
SEVERITY_HIGH  = "HIGH"


@dataclass
class AnomalySignal:
    signal_type: str
    severity:    str
    description: str
    value:       float | str | None = None
    source:      str = "rules"


@dataclass
class AnomalyReport:
    client_id:      str
    signals:        list[AnomalySignal]
    risk_level:     str
    routing:        str
    ml_if_score:    float | None = None
    ml_lof_score:   float | None = None
    combined_score: float = 0.0
    timestamp:      str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


class BusinessRulesDetector:
    """Règles métier déterministes."""

    def check(
        self,
        features:       dict,
        history:        dict | None = None,
        ocr_confidence: float = 1.0,
    ) -> list[AnomalySignal]:
        signals = []
        hist    = history or {}

        # OCR faible
        if ocr_confidence < 0.70:
            signals.append(AnomalySignal(
                "OCR_LOW_CONFIDENCE",
                SEVERITY_HIGH if ocr_confidence < 0.50 else SEVERITY_MED,
                f"Confiance OCR={ocr_confidence:.1%} < seuil 70%",
                ocr_confidence, "rules",
            ))

        # Incohérence revenu
        new_rev  = features.get("revenu_mensuel_xof")
        hist_rev = hist.get("revenu_mensuel_xof")
        if new_rev and hist_rev and hist_rev > 0:
            ratio = new_rev / hist_rev
            if ratio > 3.0 or ratio < 0.33:
                signals.append(AnomalySignal(
                    "INCOME_INCONSISTENCY",
                    SEVERITY_HIGH if ratio > 5 or ratio < 0.2 else SEVERITY_MED,
                    f"Revenu extrait ({new_rev:,.0f}) vs historique ({hist_rev:,.0f}) — ×{ratio:.1f}",
                    ratio, "rules",
                ))

        # Valeurs aberrantes
        outlier_rules = {
            "revenu_mensuel_xof":   (30_000, 20_000_000),
            "dti":                  (0, 2.0),
            "chiffre_affaires_xof": (100_000, 1e12),
        }
        for feat, (lo, hi) in outlier_rules.items():
            val = features.get(feat)
            if val is not None and not (lo <= val <= hi):
                signals.append(AnomalySignal(
                    "OUTLIER_VALUE", SEVERITY_HIGH,
                    f"{feat}={val:,.2f} hors plage [{lo:,.0f}, {hi:,.0f}]",
                    val, "rules",
                ))

        return signals


class MLAnomalyDetector:
    """Isolation Forest + LOF sur features numériques du Feature Store."""

    RETAIL_FEATURES = [
        "credit_amount_xof", "duration_months", "annual_rate",
        "monthly_payment_xof", "dti", "ratio_couverture",
        "revenu_mensuel_xof", "dpd_worst_state", "pct_months_late",
    ]
    CORP_FEATURES = [
        "credit_amount_xof", "duration_months", "annual_rate",
        "ratio_couverture", "z_score", "wc_ta", "re_ta", "ebit_ta",
        "s_ta", "bve_tl",
    ]

    def __init__(self, segment: str = "RETAIL", contamination: float = 0.05):
        self.segment        = segment
        self.contamination  = contamination
        self._if            = None
        self._lof           = None
        self._scaler        = None
        self._features      = None
        self.is_fitted_     = False

    def fit(self, X: pd.DataFrame) -> "MLAnomalyDetector":
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.preprocessing import RobustScaler

        feats = self.RETAIL_FEATURES if self.segment == "RETAIL" else self.CORP_FEATURES
        feats = [f for f in feats if f in X.columns]
        self._features = feats

        X_arr = X[feats].fillna(X[feats].median()).values
        self._scaler = RobustScaler()
        X_s = self._scaler.fit_transform(X_arr)

        self._if  = IsolationForest(n_estimators=200, contamination=self.contamination, random_state=42, n_jobs=-1)
        self._if.fit(X_s)

        self._lof = LocalOutlierFactor(n_neighbors=20, contamination=self.contamination, novelty=True)
        self._lof.fit(X_s)

        self.is_fitted_ = True
        return self

    def score(self, features: dict) -> tuple[float, float]:
        if not self.is_fitted_:
            return 0.0, 0.0
        x = np.array([features.get(f, 0.0) for f in self._features]).reshape(1, -1)
        x = np.nan_to_num(x, nan=0.0)
        try:
            xs = self._scaler.transform(x)
            return float(self._if.score_samples(xs)[0]), float(self._lof.decision_function(xs)[0])
        except Exception:
            return 0.0, 0.0

    def detect(self, features: dict) -> list[AnomalySignal]:
        if not self.is_fitted_:
            return []
        if_s, lof_s = self.score(features)
        signals = []
        if if_s < -0.15:
            signals.append(AnomalySignal(
                "ML_ANOMALY_IF",
                SEVERITY_HIGH if if_s < -0.25 else SEVERITY_MED,
                f"Isolation Forest : score anormal ({if_s:.3f})",
                if_s, "isolation_forest",
            ))
        if lof_s < -0.10:
            signals.append(AnomalySignal(
                "ML_ANOMALY_LOF",
                SEVERITY_HIGH if lof_s < -0.25 else SEVERITY_MED,
                f"LOF : outlier détecté ({lof_s:.3f})",
                lof_s, "lof",
            ))
        return signals


class AnomalyDetectionEngine:
    """Orchestrateur : Business Rules + Isolation Forest + LOF."""

    def __init__(self, segment: str = "RETAIL"):
        self.segment     = segment
        self.rules       = BusinessRulesDetector()
        self.ml          = MLAnomalyDetector(segment=segment)
        self.is_fitted_  = False

    def fit(self, X: pd.DataFrame) -> "AnomalyDetectionEngine":
        self.ml.fit(X)
        self.is_fitted_ = True
        return self

    def detect(
        self,
        features:       dict,
        history:        dict | None = None,
        ocr_confidence: float = 1.0,
        client_id:      str = "",
    ) -> AnomalyReport:
        signals = []
        signals.extend(self.rules.check(features, history, ocr_confidence))

        if_s, lof_s = 0.0, 0.0
        if self.is_fitted_:
            signals.extend(self.ml.detect(features))
            if_s, lof_s = self.ml.score(features)

        n_high   = sum(1 for s in signals if s.severity == SEVERITY_HIGH)
        n_med    = sum(1 for s in signals if s.severity == SEVERITY_MED)
        combined = min(1.0, n_high * 0.4 + n_med * 0.15)
        risk     = SEVERITY_HIGH if n_high >= 1 or combined >= 0.7 else (
                   SEVERITY_MED  if n_med  >= 2 or combined >= 0.3 else SEVERITY_LOW)
        routing  = ROUTING_REVIEW if risk == SEVERITY_HIGH else ROUTING_AUTO

        return AnomalyReport(
            client_id      = client_id,
            signals        = signals,
            risk_level     = risk,
            routing        = routing,
            ml_if_score    = if_s if self.is_fitted_ else None,
            ml_lof_score   = lof_s if self.is_fitted_ else None,
            combined_score = combined,
        )

    def save(self, path: str | Path) -> None:
        import joblib; joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "AnomalyDetectionEngine":
        import joblib; return joblib.load(path)
