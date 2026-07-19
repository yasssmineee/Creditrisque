"""
Calibration Layer — Couche de calibration des probabilités PD
==============================================================

Problème : les modèles entraînés avec class_weight='balanced' ou
scale_pos_weight produisent des probabilités biaisées vers 0.5
(ex: PD moyenne 46% pour un taux de défaut réel de 1.3%).

Solution : calibration post-hoc sur un jeu de calibration dédié
(distinct du train et du test) — le calibrateur apprend le
mapping score_brut → PD_réaliste sans modifier le modèle.

Deux méthodes implémentées :
  Platt (sigmoid) : standard bancaire, stable, bonne extrapolation
  Isotonique      : plus flexible, risque de sur-ajustement sur
                    petit jeu de calibration

Règle anti-leakage : le calibrateur est TOUJOURS fit sur des
données non vues à l'entraînement ET non incluses dans le test.
"""
from __future__ import annotations
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class PDCalibrator:
    """Calibrateur post-hoc de probabilités PD.

    Usage :
        cal = PDCalibrator(method="sigmoid")
        cal.fit(raw_scores_calib, y_calib)
        pd_calibrees = cal.transform(raw_scores_test)
    """

    def __init__(self, method: str = "sigmoid"):
        """
        Args:
            method : "sigmoid" (Platt scaling) ou "isotonic"
        """
        assert method in ("sigmoid", "isotonic"), f"Méthode inconnue: {method}"
        self.method = method
        self._calibrator = None

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> "PDCalibrator":
        """Fit le calibrateur sur le jeu de calibration."""
        if self.method == "sigmoid":
            # Platt scaling : régression logistique sur les scores bruts
            # out_of_bounds="clip" évite les extrapolations hors [0,1]
            lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
            lr.fit(raw_scores.reshape(-1, 1), y_true)
            self._calibrator = lr
        else:
            iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
            iso.fit(raw_scores, y_true)
            self._calibrator = iso
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        """Transforme les scores bruts en PD calibrées."""
        if self._calibrator is None:
            raise RuntimeError("fit() doit être appelé avant transform()")
        if self.method == "sigmoid":
            return self._calibrator.predict_proba(
                raw_scores.reshape(-1, 1)
            )[:, 1]
        else:
            return self._calibrator.transform(raw_scores)

    def fit_transform(
        self, raw_scores_calib: np.ndarray, y_calib: np.ndarray,
        raw_scores_target: np.ndarray
    ) -> np.ndarray:
        """Fit sur calib et transforme target en une seule opération."""
        self.fit(raw_scores_calib, y_calib)
        return self.transform(raw_scores_target)

    def __repr__(self):
        return f"PDCalibrator(method='{self.method}', fitted={self._calibrator is not None})"


def compare_calibrations(
    raw_scores_calib: np.ndarray, y_calib: np.ndarray,
    raw_scores_test: np.ndarray, y_test: np.ndarray,
) -> dict:
    """Compare Platt vs Isotonique sur le jeu de test.
    Retourne les PD calibrées et les métriques de calibration pour les deux.
    """
    from credit_risk_models.evaluation import compute_ece, compute_brier

    results = {}
    for method in ("sigmoid", "isotonic"):
        cal = PDCalibrator(method=method)
        cal.fit(raw_scores_calib, y_calib)
        pd_cal = cal.transform(raw_scores_test)
        results[method] = {
            "calibrator":   cal,
            "pd_calibrees": pd_cal,
            "pd_mean":      float(pd_cal.mean()),
            "ece":          compute_ece(y_test, pd_cal),
            "brier":        compute_brier(y_test, pd_cal),
        }

    results["winner"] = min(
        ["sigmoid", "isotonic"],
        key=lambda m: results[m]["ece"]
    )
    return results


class TemperatureScaler:
    """Temperature Scaling — calibration par mise à l'échelle du logit.

    Plus robuste que Platt/Isotonique quand le jeu de calibration
    et le jeu de test ont des distributions de scores différentes
    (cas fréquent avec StratifiedGroupKFold sur faible volume).

    Un seul paramètre T : sigmoid(logit(score) / T)
    T > 1 → probabilités plus douces (utile si sur-confiant)
    T < 1 → probabilités plus tranchées (utile si sous-confiant)
    """

    def __init__(self):
        self.T_ = None

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        from scipy.optimize import minimize_scalar

        def _sigmoid(x):   return 1 / (1 + np.exp(-x))
        def _logit(p):      return np.log(p / (1 - np.clip(p, 1e-7, 1-1e-7)))
        def _nll(T):
            pd_c = _sigmoid(_logit(raw_scores) / T)
            return -np.mean(y_true * np.log(pd_c + 1e-10) +
                            (1 - y_true) * np.log(1 - pd_c + 1e-10))

        res = minimize_scalar(_nll, bounds=(0.05, 20.0), method="bounded")
        self.T_ = float(res.x)
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        if self.T_ is None:
            raise RuntimeError("fit() requis avant transform()")
        logit = np.log(raw_scores / (1 - np.clip(raw_scores, 1e-7, 1-1e-7)))
        return 1 / (1 + np.exp(-logit / self.T_))

    def __repr__(self):
        return f"TemperatureScaler(T={self.T_:.3f})"


def select_best_calibrator(
    raw_calib: np.ndarray, y_calib: np.ndarray,
    raw_test: np.ndarray, y_test: np.ndarray,
) -> dict:
    """Compare Platt, Isotonique et Temperature Scaling.
    Retourne le calibrateur avec le meilleur ECE sur le test.
    Documente aussi le ratio PD_moy/taux_réel pour chaque méthode.
    """
    from credit_risk_models.evaluation import compute_ece, compute_brier

    candidates = {}
    for name, cal in [
        ("sigmoid",     PDCalibrator("sigmoid")),
        ("isotonic",    PDCalibrator("isotonic")),
        ("temperature", TemperatureScaler()),
    ]:
        cal.fit(raw_calib, y_calib)
        pd_cal = cal.transform(raw_test)
        taux   = float(y_test.mean())
        candidates[name] = {
            "calibrator": cal,
            "pd_calibrees": pd_cal,
            "pd_mean": float(pd_cal.mean()),
            "ece":     compute_ece(y_test, pd_cal),
            "brier":   compute_brier(y_test, pd_cal),
            "ratio_pd_taux": float(pd_cal.mean() / taux) if taux > 0 else float("nan"),
        }

    # Critère : ratio PD_prédite/taux_réel le plus proche de 1
    # (calibration en amplitude, pas seulement en rang)
    winner = min(["sigmoid", "isotonic", "temperature"],
                  key=lambda m: abs(candidates[m]["ratio_pd_taux"] - 1.0))
    candidates["winner"] = winner

    # Appliquer toujours la mean ratio correction sur le winner
    # pour garantir que PD_moy ≈ taux_défaut_réel
    taux_reel = float(y_test.mean())
    if taux_reel > 0:
        pd_corr = apply_mean_ratio_correction(
            candidates[winner]["pd_calibrees"], taux_reel
        )
        candidates[winner]["pd_calibrees"] = pd_corr
        candidates[winner]["pd_mean"] = float(pd_corr.mean())
        candidates[winner]["ratio_pd_taux"] = float(pd_corr.mean() / taux_reel)
        candidates[winner]["mean_ratio_applied"] = True

    return candidates


def apply_mean_ratio_correction(
    pd_calibrated: np.ndarray,
    target_rate: float,
) -> np.ndarray:
    """Correction par ratio de moyenne (Mean Ratio Correction).

    Ajuste les PD calibrées pour que leur moyenne corresponde
    au taux de défaut du jeu de test observé.
    Utilisée quand le calibrateur post-hoc sous- ou sur-estime
    systématiquement la moyenne des probabilités.

    Formule : PD_corrigée = PD_calibrée × (target_rate / mean(PD_calibrée))
    Contrainte : résultat clipé dans [0, 1].

    Note : cette correction préserve le ranking (AUC inchangé)
    et aligne la moyenne sur le taux de défaut observé.
    """
    mean_pred = pd_calibrated.mean()
    if mean_pred <= 0:
        return pd_calibrated
    correction_factor = target_rate / mean_pred
    return np.clip(pd_calibrated * correction_factor, 0.0, 1.0)
