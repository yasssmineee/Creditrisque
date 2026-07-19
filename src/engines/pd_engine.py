"""
pd_engine.py — PDEngine : Probability of Default
=================================================

Entraînement, calibration et évaluation des modèles PD.
Toute la logique est dans la classe — aucun wrapper externe.

Architecture champion/challenger :
  Chaque algorithme est entraîné, calibré et évalué
  de façon identique. Le champion est sélectionné
  automatiquement par AUC sur le jeu de test.

Segment RETAIL   : LR (champion) + XGBoost (challenger)
  LightGBM exclu : AUC 0.49 avec Optuna sur split temporel
  → validation set overfitting documenté en Phase 3

Segment CORPORATE : XGBoost (champion) + LightGBM (challenger)
                    + LR (baseline)

Split :
  RETAIL    → temporel par maturité
              train = snapshots âge 6 + 12 mois
              test  = snapshot âge 24 mois
  CORPORATE → StratifiedGroupKFold (5 folds, groupe=account_id)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb
import lightgbm as lgb

from engines.base_engine import BaseEngine
from engines.calibration_module import CalibrationModule

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Métriques ─────────────────────────────────────────────────
def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2: return float("nan")
    return float(roc_auc_score(y, p))

def _gini(auc): return 2 * auc - 1 if not np.isnan(auc) else float("nan")

def _ks(y, p):
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2: return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))

def _brier(y, p):
    from sklearn.metrics import brier_score_loss
    return float(brier_score_loss(y, np.clip(p, 1e-7, 1-1e-7)))

def _ece(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (p >= lo) & (p < hi)
        if mask.sum() == 0: continue
        ece += (mask.sum() / len(y)) * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


class PDEngine(BaseEngine):
    """Engine PD complet — logique native dans la classe.

    Parameters
    ----------
    segment      : "RETAIL" | "CORPORATE"
    calib_method : "platt" | "isotonic" | "both"
    n_optuna     : trials Optuna pour XGBoost et LightGBM
    random_state : seed de reproductibilité
    """

    RETAIL_ALGOS    = ["lr", "xgb"]
    CORPORATE_ALGOS = ["lr", "xgb", "lgbm"]

    def __init__(
        self,
        segment:      str = "RETAIL",
        calib_method: str = "both",
        n_optuna:     int = 50,
        random_state: int = 42,
        version:      str = "1.0",
        role:         str = "champion",
    ):
        super().__init__(segment=segment, version=version, role=role)
        self.calib_method = calib_method
        self.n_optuna     = n_optuna
        self.random_state = random_state

        self.algos_ = (
            self.RETAIL_ALGOS if segment == "RETAIL"
            else self.CORPORATE_ALGOS
        )

        # Attributs définis après fit()
        self.models_      = {}   # {algo: modèle sklearn/xgb/lgb}
        self.scalers_     = {}   # {algo: StandardScaler ou None}
        self.calibrators_ = {}   # {algo: CalibrationModule}
        self.metrics_     = {}   # {algo: dict de métriques}
        self.champion_    = None
        self.feature_names_in_ = None

    # ── Méthodes privées d'entraînement ───────────────────────

    def _scale_pos_weight(self, y: np.ndarray) -> float:
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        return float(n_neg / max(n_pos, 1))

    def _train_lr(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple:
        """Logistic Regression avec standardisation."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=self.random_state,
            C=1.0,
            solver="lbfgs",
        )
        model.fit(X_scaled, y_train)
        return model, scaler

    def _train_xgb(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple:
        """XGBoost avec tuning Optuna."""
        spw = self._scale_pos_weight(y_train.values)

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators", 50, 300),
                "max_depth":        trial.suggest_int("max_depth", 2, 6),
                "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda":       trial.suggest_float("reg_lambda", 0.0, 2.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
                "scale_pos_weight": spw,
                "random_state":     self.random_state,
                "eval_metric":      "logloss",
                "n_jobs":           1,
            }
            # Validation croisée interne (3 folds rapides)
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            model = xgb.XGBClassifier(**params, verbosity=0)
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
            return scores.mean()

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study   = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_optuna, show_progress_bar=False)

        best_params = {
            **study.best_params,
            "scale_pos_weight": spw,
            "random_state":     self.random_state,
            "eval_metric":      "logloss",
            "n_jobs":           1,
        }
        model = xgb.XGBClassifier(**best_params, verbosity=0)
        model.fit(X_train, y_train)
        return model, None   # pas de scaler pour XGB

    def _train_lgbm(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple:
        """LightGBM avec tuning Optuna."""
        spw = self._scale_pos_weight(y_train.values)

        def objective(trial):
            params = {
                "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
                "max_depth":         trial.suggest_int("max_depth", 2, 6),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 8, 64),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda":        trial.suggest_float("reg_lambda", 0.0, 2.0),
                "scale_pos_weight":  spw,
                "random_state":      self.random_state,
                "n_jobs":            1,
                "verbose":           -1,
            }
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            model = lgb.LGBMClassifier(**params)
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
            return scores.mean()

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study   = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_optuna, show_progress_bar=False)

        best_params = {
            **study.best_params,
            "scale_pos_weight": spw,
            "random_state":     self.random_state,
            "n_jobs":           1,
            "verbose":          -1,
        }
        model = lgb.LGBMClassifier(**best_params)
        model.fit(X_train, y_train)
        return model, None

    def _predict_raw(self, algo: str, X: pd.DataFrame) -> np.ndarray:
        """Probabilités brutes d'un algorithme donné."""
        model  = self.models_[algo]
        scaler = self.scalers_.get(algo)
        X_in   = scaler.transform(X) if scaler is not None else X
        return model.predict_proba(X_in)[:, 1]

    def _compute_metrics(
        self,
        algo: str,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict:
        """Calcule toutes les métriques sur le jeu de test."""
        raw  = self._predict_raw(algo, X_test)
        cal  = self.calibrators_[algo].transform(raw)
        y    = y_test.values
        return {
            "auc":            _auc(y, cal),
            "gini":           _gini(_auc(y, cal)),
            "ks":             _ks(y, cal),
            "brier":          _brier(y, cal),
            "ece":            _ece(y, cal),
            "pd_moy_brut":    float(raw.mean()),
            "pd_moy_cal":     float(cal.mean()),
            "taux_reel":      float(y.mean()),
        }

    # ── Interface publique ─────────────────────────────────────

    def fit(
        self,
        X_train:   pd.DataFrame,
        y_train:   pd.Series,
        X_calib:   pd.DataFrame | None = None,
        y_calib:   pd.Series | None = None,
        X_test:    pd.DataFrame | None = None,
        y_test:    pd.Series | None = None,
    ) -> "PDEngine":
        """Entraîne tous les algorithmes, calibre, évalue, sélectionne le champion.

        Parameters
        ----------
        X_train, y_train : données d'entraînement
        X_calib, y_calib : données de calibration
                           (si None → 20% derniers de train)
        X_test,  y_test  : données de test pour les métriques
        """
        self.feature_names_in_ = list(X_train.columns)

        # Jeu de calibration par défaut
        if X_calib is None or y_calib is None:
            n = max(int(len(X_train) * 0.20), 50)
            X_calib = X_train.iloc[-n:]
            y_calib = y_train.iloc[-n:]

        X_train_c = X_train.fillna(0)
        X_calib_c = X_calib.fillna(0)
        X_test_c  = X_test.fillna(0) if X_test is not None else None

        for algo in self.algos_:
            print(f"  [{self.segment}] {algo.upper()} ...")

            # 1. Entraînement
            if algo == "lr":
                model, scaler = self._train_lr(X_train_c, y_train)
            elif algo == "xgb":
                model, scaler = self._train_xgb(X_train_c, y_train)
            elif algo == "lgbm":
                model, scaler = self._train_lgbm(X_train_c, y_train)
            else:
                raise ValueError(f"Algo inconnu: {algo!r}")

            self.models_[algo]  = model
            self.scalers_[algo] = scaler

            # 2. Calibration
            raw_calib = (
                model.predict_proba(
                    scaler.transform(X_calib_c) if scaler else X_calib_c
                )[:, 1]
            )
            cal = CalibrationModule(method=self.calib_method)
            cal.fit(raw_calib, y_calib.values)
            self.calibrators_[algo] = cal

            # 3. Métriques sur test
            if X_test_c is not None and y_test is not None:
                self.metrics_[algo] = self._compute_metrics(algo, X_test_c, y_test)
                m = self.metrics_[algo]
                print(
                    f"    AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  "
                    f"ECE={m['ece']:.4f}  PD_cal={m['pd_moy_cal']:.4f}  "
                    f"(réel={m['taux_reel']:.4f})"
                )

        # 4. Champion = meilleur AUC
        if self.metrics_:
            self.champion_ = max(self.metrics_, key=lambda a: self.metrics_[a]["auc"])
        else:
            self.champion_ = self.algos_[0]

        self._mark_fitted({
            "algos":         self.algos_,
            "champion":      self.champion_,
            "metrics":       self.metrics_,
            "calib_method":  self.calib_method,
        })
        return self

    def predict_proba(
        self,
        X: pd.DataFrame,
        algo: str | None = None,
        method: str | None = None,
    ) -> np.ndarray:
        """PD calibrée. Champion par défaut.

        Parameters
        ----------
        X      : features
        algo   : algorithme à utiliser (None = champion)
        method : "platt" | "isotonic" (None = méthode par défaut du calibrateur)
        """
        self._check_fitted()
        algo = algo or self.champion_
        raw  = self._predict_raw(algo, X.fillna(0))
        return self.calibrators_[algo].transform(raw, use_method=method)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Prédiction binaire (PD > threshold → 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def compare_algorithms(self) -> pd.DataFrame:
        """Tableau comparatif de tous les algorithmes."""
        self._check_fitted()
        rows = []
        for algo, m in self.metrics_.items():
            rows.append({
                "algorithme": algo,
                "role": "champion" if algo == self.champion_ else "challenger/baseline",
                **m,
            })
        return pd.DataFrame(rows).sort_values("auc", ascending=False)

    def feature_importance(self, algo: str | None = None) -> pd.DataFrame:
        """Importance des features pour un algorithme donné."""
        self._check_fitted()
        algo  = algo or self.champion_
        model = self.models_[algo]
        names = self.feature_names_in_

        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_[0])
        else:
            raise ValueError(f"Importance non disponible pour {algo!r}")

        return (
            pd.DataFrame({"feature": names, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "champion":      self.champion_,
            "algorithms":    self.algos_,
            "metrics":       self.metrics_,
        })
        return base
