"""
lgd_engine.py — LGDEngine : Loss Given Default
================================================

Modélisation de la LGD par deux approches complémentaires :

  Baseline  : Régression linéaire (référence interprétable)
  Champion  : Beta Regression (ajout actuariel — LGD ∈ [0,1])

Justification de la Beta Regression :
  La LGD est une variable bornée entre 0 et 1 représentant
  la proportion du capital perdue en cas de défaut. Une
  régression linéaire peut prédire des valeurs hors de [0,1].
  La distribution Beta est faite pour les proportions :
    LGD ~ Beta(α, β)  avec  α, β > 0
  Elle capture naturellement l'asymétrie et la concentration
  aux extrêmes (LGD ~ 0 pour les crédits bien garantis,
  LGD ~ 1 pour les crédits sans garantie).

  Sélection du champion : BIC (Bayesian Information Criterion)
  → pénalise la complexité, favorise la généralisation.

Entraînement :
  Uniquement sur les comptes ayant connu un défaut réel
  (fact_defaults_recovery.parquet — Phase 2a).
  La LGD ne peut être observée que pour les comptes en défaut.

Inférence :
  Sur tous les comptes du portefeuille (pour le calcul ECL).
  Le modèle prédit la LGD attendue à partir des caractéristiques
  connues à l'origination (garantie, ratio couverture, segment).
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from engines.base_engine import BaseEngine


# ── Beta Regression (MLE) ────────────────────────────────────

class _BetaRegression:
    """Beta Regression estimée par Maximum de Vraisemblance.

    Modèle : E[LGD] = σ(X @ β)  avec σ = sigmoïde
    Distribution : LGD ~ Beta(μ×φ, (1-μ)×φ)
    où μ = E[LGD] et φ = paramètre de précision.
    """

    def __init__(self, max_iter: int = 500, tol: float = 1e-6):
        self.max_iter = max_iter
        self.tol      = tol
        self.coef_    = None
        self.phi_     = None
        self.n_params_= None

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    @staticmethod
    def _beta_log_likelihood(
        mu: np.ndarray, phi: float, y: np.ndarray
    ) -> float:
        from scipy.special import gammaln, betaln
        a = mu * phi
        b = (1.0 - mu) * phi
        # Clip pour éviter les valeurs invalides
        y_c = np.clip(y, 1e-6, 1-1e-6)
        a_c = np.clip(a, 1e-6, None)
        b_c = np.clip(b, 1e-6, None)
        ll = (
            (a_c - 1) * np.log(y_c)
            + (b_c - 1) * np.log(1 - y_c)
            - betaln(a_c, b_c)
        )
        return float(ll.sum())

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BetaRegression":
        from scipy.optimize import minimize

        n, p = X.shape
        # Initialisation : régression logistique simple
        y_logit = np.log(np.clip(y, 1e-6, 1-1e-6) / (1 - np.clip(y, 1e-6, 1-1e-6)))
        beta0   = np.linalg.lstsq(X, y_logit, rcond=None)[0]
        phi0    = 10.0  # précision initiale
        params0 = np.append(beta0, np.log(phi0))
        self.n_params_ = len(params0)

        def neg_ll(params):
            beta, log_phi = params[:-1], params[-1]
            phi  = np.exp(log_phi)
            mu   = self._sigmoid(X @ beta)
            return -self._beta_log_likelihood(mu, phi, y)

        res = minimize(neg_ll, params0, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "ftol": self.tol})
        self.coef_ = res.x[:-1]
        self.phi_  = float(np.exp(res.x[-1]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.coef_)

    def bic(self, X: np.ndarray, y: np.ndarray) -> float:
        """Bayesian Information Criterion — plus bas = meilleur."""
        n = len(y)
        mu  = self.predict(X)
        ll  = self._beta_log_likelihood(mu, self.phi_, y)
        return float(-2 * ll + self.n_params_ * np.log(n))


# ── LGDEngine ─────────────────────────────────────────────────

class LGDEngine(BaseEngine):
    """Engine LGD avec sélection Beta Regression vs Régression linéaire.

    Parameters
    ----------
    segment      : "RETAIL" | "CORPORATE" | "ALL"
    select_by    : critère de sélection du champion ("bic" | "rmse")
    """

    # Features utilisées pour la modélisation LGD
    FEATURES = ["ratio_couverture"]
    CATEGORICAL = "type_garantie"

    def __init__(
        self,
        segment:   str = "ALL",
        select_by: str = "bic",
        version:   str = "1.0",
        role:      str = "production",
    ):
        super().__init__(segment=segment, version=version, role=role)
        self.select_by = select_by

        # Attributs après fit()
        self.linear_model_     = None
        self.beta_model_       = None
        self.champion_         = None   # "linear" ou "beta"
        self.feature_cols_     = None   # features après one-hot
        self.guarantee_cats_   = None   # catégories de garantie vues à l'entraînement
        self.metrics_          = {}
        self.reference_table_  = None   # LGD moyenne par (segment, garantie) fallback

    # ── Préparation des features ───────────────────────────────

    def _build_features(
        self, df: pd.DataFrame, fit: bool = False
    ) -> np.ndarray:
        """Construit la matrice de features avec one-hot encoding de la garantie."""
        X = df[self.FEATURES].copy()

        # One-hot encoding du type de garantie
        if fit:
            dummies = pd.get_dummies(df[self.CATEGORICAL], prefix="guar")
            self.guarantee_cats_ = dummies.columns.tolist()
            self.feature_cols_   = self.FEATURES + self.guarantee_cats_
        else:
            dummies = pd.get_dummies(df[self.CATEGORICAL], prefix="guar")
            # Aligner avec les catégories vues à l'entraînement
            for col in self.guarantee_cats_:
                if col not in dummies.columns:
                    dummies[col] = 0
            dummies = dummies[self.guarantee_cats_]

        X = pd.concat([X, dummies], axis=1)
        return X[self.feature_cols_].values.astype(float)

    # ── Métriques ──────────────────────────────────────────────

    def _evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray, model) -> dict:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2   = float(r2_score(y_true, y_pred))
        bic  = model.bic(X, y_true) if isinstance(model, _BetaRegression) else self._linear_bic(X, y_true, model)
        return {"rmse": rmse, "r2": r2, "bic": bic}

    @staticmethod
    def _linear_bic(X: np.ndarray, y: np.ndarray, model: LinearRegression) -> float:
        n, p = X.shape
        y_pred = model.predict(X)
        rss  = np.sum((y - y_pred) ** 2)
        sigma2 = rss / n
        ll   = -n / 2 * np.log(2 * np.pi * sigma2) - rss / (2 * sigma2)
        return float(-2 * ll + (p + 2) * np.log(n))  # +2 pour intercept et sigma

    # ── Interface publique ─────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "LGDEngine":
        """Entraîne régression linéaire + Beta Regression, sélectionne le champion.

        Parameters
        ----------
        X : DataFrame contenant 'ratio_couverture' et 'type_garantie'
        y : Series de LGD observées ∈ [0, 1]
        """
        y_arr = np.clip(y.values.astype(float), 1e-4, 1-1e-4)
        X_arr = self._build_features(X, fit=True)

        # Table de référence (fallback pour les garanties non vues)
        self.reference_table_ = (
            X.assign(lgd=y)
            .groupby([self.CATEGORICAL])["lgd"]
            .agg(["mean", "std", "count"])
            .rename(columns={"mean": "lgd_moy", "std": "lgd_std", "count": "n"})
        )

        # 1. Régression linéaire (baseline)
        print("  [LGD] Régression linéaire ...")
        self.linear_model_ = LinearRegression()
        self.linear_model_.fit(X_arr, y_arr)
        y_pred_linear = np.clip(self.linear_model_.predict(X_arr), 0.0, 1.0)
        self.metrics_["linear"] = self._evaluate(y_arr, y_pred_linear, X_arr, self.linear_model_)

        # 2. Beta Regression (champion potentiel)
        print("  [LGD] Beta Regression (MLE) ...")
        try:
            self.beta_model_ = _BetaRegression()
            self.beta_model_.fit(X_arr, y_arr)
            y_pred_beta = self.beta_model_.predict(X_arr)
            self.metrics_["beta"] = self._evaluate(y_arr, y_pred_beta, X_arr, self.beta_model_)
            beta_ok = True
        except Exception as e:
            print(f"    Beta Regression échouée ({e}) → régression linéaire retenue")
            beta_ok = False

        # 3. Sélection du champion par BIC (ou RMSE)
        if beta_ok:
            if self.select_by == "bic":
                self.champion_ = (
                    "beta" if self.metrics_["beta"]["bic"] < self.metrics_["linear"]["bic"]
                    else "linear"
                )
            else:
                self.champion_ = (
                    "beta" if self.metrics_["beta"]["rmse"] < self.metrics_["linear"]["rmse"]
                    else "linear"
                )
        else:
            self.champion_ = "linear"

        print(f"  [LGD] Champion : {self.champion_.upper()} "
              f"(BIC linear={self.metrics_['linear']['bic']:.1f}"
              + (f", BIC beta={self.metrics_['beta']['bic']:.1f}" if beta_ok else "")
              + ")")

        self._mark_fitted({
            "champion":   self.champion_,
            "metrics":    self.metrics_,
            "select_by":  self.select_by,
            "n_defauts":  len(y_arr),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Prédit la LGD avec le modèle champion.

        Parameters
        ----------
        X : DataFrame contenant 'ratio_couverture' et 'type_garantie'

        Returns
        -------
        np.ndarray de LGD prédites ∈ [0, 1]
        """
        self._check_fitted()
        X_arr = self._build_features(X, fit=False)

        if self.champion_ == "beta" and self.beta_model_ is not None:
            pred = self.beta_model_.predict(X_arr)
        else:
            pred = self.linear_model_.predict(X_arr)

        return np.clip(pred, 0.0, 1.0)

    def predict_with_uncertainty(self, X: pd.DataFrame) -> pd.DataFrame:
        """Prédit LGD + intervalle de confiance (Beta uniquement).

        Returns
        -------
        DataFrame avec colonnes lgd_pred, lgd_lower, lgd_upper
        """
        self._check_fitted()
        X_arr = self._build_features(X, fit=False)

        lgd_pred = self.predict(X)

        if self.champion_ == "beta" and self.beta_model_ is not None:
            phi = self.beta_model_.phi_
            mu  = lgd_pred
            # Variance de la distribution Beta
            variance = mu * (1 - mu) / (phi + 1)
            std = np.sqrt(np.maximum(variance, 0))
            # IC à 95% approximatif (normal approximation)
            z = 1.96
            lower = np.clip(mu - z * std, 0.0, 1.0)
            upper = np.clip(mu + z * std, 0.0, 1.0)
        else:
            # Régression linéaire : pas d'incertitude explicite
            lower = np.maximum(lgd_pred - 0.10, 0.0)
            upper = np.minimum(lgd_pred + 0.10, 1.0)

        return pd.DataFrame({
            "lgd_pred":  lgd_pred,
            "lgd_lower": lower,
            "lgd_upper": upper,
        })

    def compare_models(self) -> pd.DataFrame:
        """Tableau comparatif régression linéaire vs Beta Regression."""
        self._check_fitted()
        rows = []
        for name, m in self.metrics_.items():
            rows.append({
                "modele": name,
                "role": "champion" if name == self.champion_ else "baseline",
                **m,
            })
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "champion": self.champion_,
            "metrics":  self.metrics_,
        })
        return base
