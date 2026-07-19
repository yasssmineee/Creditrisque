"""
survival_engine.py — SurvivalEngine : Lifetime PD pour IFRS 9
=============================================================

Implémente la double couche PD décidée en Phase 3 :

  Couche 1 : PD 12 mois (PDEngine Phase 3)
             → Decision Engine, Octroi, Pricing (Phase 8-9)

  Couche 2 : Lifetime PD via Survival Analysis (ce module)
             → IFRS 9 uniquement (ECL Stage 2 et Stage 3)

Méthodes :
  Kaplan-Meier : estimateur non-paramétrique de la fonction de survie
                 S(t) = P(T > t)
                 Utilisé comme référence descriptive et pour la
                 validation des hypothèses du modèle Cox.

  Cox Proportional Hazards : modèle semi-paramétrique
    h(t|X) = h₀(t) × exp(X @ β)
    où h₀(t) est le hazard de base non-paramétrique.
    Permet d'intégrer les features client pour personnaliser
    la Lifetime PD par compte.

Formule ECL IFRS 9 (intégration du hazard) :
  Lifetime PD = 1 - S(T_résiduelle | X_client)
  où T_résiduelle = durée_totale - âge_actuel

Construction des données de survie :
  À partir du panel mensuel (Phase 2a), on construit :
  - duration : mois jusqu'au défaut ou jusqu'à la fin d'observation
  - event    : 1 si défaut observé, 0 si censuré (pas encore défauté)
  La censure à droite est gérée nativement par lifelines.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from engines.base_engine import BaseEngine


class SurvivalEngine(BaseEngine):
    """Engine Survival Analysis — Kaplan-Meier + Cox PH.

    Parameters
    ----------
    duration_col : colonne de durée (mois jusqu'à défaut ou censure)
    event_col    : colonne d'événement (1=défaut, 0=censuré)
    penalizer    : pénalisation Ridge pour Cox (stabilité numérique)
    """

    # Features Cox par segment
    RETAIL_COVARIATES = [
        "dti", "n_restructurations", "max_dpd_previous",
        "ratio_couverture", "garantie_score", "stabilite_score",
        "annual_rate", "credit_amount_xof",
    ]
    CORPORATE_COVARIATES = [
        "z_score", "ratio_couverture", "annual_rate",
        "credit_amount_xof", "rating_initial_score",
        "wc_ta", "re_ta", "ebit_ta",
    ]

    def __init__(
        self,
        segment:      str = "RETAIL",
        penalizer:    float = 0.1,
        version:      str = "1.0",
        role:         str = "production",
    ):
        super().__init__(segment=segment, version=version, role=role)
        self.penalizer = penalizer

        self.km_fitter_  = None   # KaplanMeierFitter global
        self.cox_fitter_ = None   # CoxPHFitter avec covariables
        self.covariates_ = None   # Features utilisées dans Cox
        self.median_survival_ = None
        self.survival_table_  = None   # S(t) global par mois

    # ── Construction des données de survie ────────────────────

    @staticmethod
    def build_survival_data(
        panel_df:    pd.DataFrame,
        accounts_df: pd.DataFrame,
        segment:     str = "RETAIL",
    ) -> pd.DataFrame:
        """Construit le jeu de données de survie à partir du panel.

        Pour chaque compte :
          duration = mois (ou trimestre) jusqu'au 1er défaut
                     ou jusqu'à la dernière observation (censure)
          event    = 1 si défaut observé, 0 sinon

        Parameters
        ----------
        panel_df    : panel mensuel (retail) ou trimestriel (corporate)
        accounts_df : caractéristiques des comptes à l'origination
        segment     : "RETAIL" | "CORPORATE"

        Returns
        -------
        DataFrame avec colonnes : account_id, duration, event, + covariables
        """
        time_col = "month" if segment == "RETAIL" else "quarter"

        # Pour chaque compte : durée et événement
        survival_rows = []
        for acc_id, grp in panel_df.groupby("account_id"):
            grp_sorted = grp.sort_values(time_col)

            # Durée = premier mois où is_default = True
            defaults = grp_sorted[grp_sorted["is_default"] == True]
            if len(defaults) > 0:
                duration = int(defaults[time_col].iloc[0])
                event    = 1
            else:
                duration = int(grp_sorted[time_col].iloc[-1])
                event    = 0   # censuré

            survival_rows.append({
                "account_id": acc_id,
                "duration":   max(duration, 1),  # minimum 1 mois
                "event":      event,
            })

        survival_df = pd.DataFrame(survival_rows)

        # Joindre les covariables des comptes
        survival_df = survival_df.merge(accounts_df, on="account_id", how="left")

        return survival_df

    # ── Interface publique ─────────────────────────────────────

    def fit(
        self,
        X:            pd.DataFrame,
        y:            pd.Series | None = None,
        duration_col: str = "duration",
        event_col:    str = "event",
        **kwargs,
    ) -> "SurvivalEngine":
        """Entraîne Kaplan-Meier + Cox PH.

        Parameters
        ----------
        X            : DataFrame avec duration, event et covariables
        duration_col : colonne de durée
        event_col    : colonne d'événement (1=défaut)
        """
        durations = X[duration_col].values
        events    = X[event_col].values

        # 1. Kaplan-Meier global
        print(f"  [{self.segment}] Kaplan-Meier ...")
        self.km_fitter_ = KaplanMeierFitter()
        self.km_fitter_.fit(durations, event_observed=events,
                            label=f"KM_{self.segment}")

        self.median_survival_ = float(self.km_fitter_.median_survival_time_)
        self.survival_table_  = self.km_fitter_.survival_function_.copy()

        print(f"    Médiane de survie : {self.median_survival_:.0f} mois")
        print(f"    Taux d'événement  : {events.mean():.2%}")

        # 2. Cox PH avec covariables
        print(f"  [{self.segment}] Cox Proportional Hazards ...")
        covariates = (
            self.RETAIL_COVARIATES if self.segment == "RETAIL"
            else self.CORPORATE_COVARIATES
        )
        # Ne garder que les covariables présentes dans X
        covariates = [c for c in covariates if c in X.columns]
        self.covariates_ = covariates

        cox_df = X[[duration_col, event_col] + covariates].copy()
        cox_df = cox_df.fillna(cox_df.median(numeric_only=True))

        self.cox_fitter_ = CoxPHFitter(penalizer=self.penalizer)
        self.cox_fitter_.fit(
            cox_df,
            duration_col=duration_col,
            event_col=event_col,
            show_progress=False,
        )

        # Concordance index (C-index) = AUC du modèle de survie
        c_index = float(self.cox_fitter_.concordance_index_)
        print(f"    C-index Cox : {c_index:.4f}")
        print(f"    Top 5 covariables :")
        coef_df = self.cox_fitter_.params_.sort_values(key=abs, ascending=False)
        for feat, coef in coef_df.head(5).items():
            print(f"      {feat:<30} coef={coef:+.4f}")

        self._mark_fitted({
            "segment":          self.segment,
            "n_accounts":       len(X),
            "n_events":         int(events.sum()),
            "event_rate":       float(events.mean()),
            "median_survival":  self.median_survival_,
            "c_index":          c_index,
            "covariates":       covariates,
            "penalizer":        self.penalizer,
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Prédit la Lifetime PD pour chaque compte.

        Lifetime PD = 1 - S(T_résiduelle | X_client)
        où T_résiduelle est la durée résiduelle du crédit.

        Parameters
        ----------
        X : DataFrame avec les covariables + duration_residuelle

        Returns
        -------
        np.ndarray de Lifetime PD ∈ [0, 1]
        """
        self._check_fitted()
        return self.predict_lifetime_pd(X)

    def predict_lifetime_pd(
        self,
        X:                   pd.DataFrame,
        duration_residuelle: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lifetime PD personnalisée par compte via Cox PH — vectorisé.

        Utilise les log-hazard ratios Cox pour ajuster la survie baseline
        S_0(t) de façon vectorisée : S(t|X) = S_0(t)^exp(X@beta)
        Beaucoup plus rapide que predict_survival_function() compte par compte.
        """
        self._check_fitted()

        cov_df = X[self.covariates_].copy().fillna(
            X[self.covariates_].median(numeric_only=True)
        )

        if duration_residuelle is None:
            horizon = 60
            duration_residuelle = np.full(len(cov_df), horizon)

        duration_residuelle = np.asarray(duration_residuelle, dtype=float)

        # Log-hazard ratio pour chaque compte : X @ beta
        beta      = self.cox_fitter_.params_.values
        X_arr     = cov_df.values
        log_hr    = X_arr @ beta   # shape (n,)
        hr        = np.exp(log_hr) # shape (n,)

        # Survie baseline S_0(t) pour chaque horizon
        baseline_sf = self.cox_fitter_.baseline_survival_
        t_values    = baseline_sf.index.values

        lifetime_pd = np.zeros(len(cov_df))
        for i, (t_res, hr_i) in enumerate(zip(duration_residuelle, hr)):
            # Trouver S_0(t_res) par interpolation
            idx    = np.searchsorted(t_values, t_res)
            idx    = min(idx, len(t_values) - 1)
            s0_t   = float(baseline_sf.iloc[idx, 0])
            s_t    = s0_t ** hr_i   # S(t|X) = S_0(t)^HR
            lifetime_pd[i] = 1.0 - s_t

        return np.clip(lifetime_pd, 0.0, 1.0)

    def predict_survival_curve(
        self,
        X_one: pd.DataFrame,
        times: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Courbe de survie S(t) pour un compte individuel.

        Parameters
        ----------
        X_one : DataFrame d'une ligne (covariables du compte)
        times : horizons temporels en mois (si None → 1 à 60)

        Returns
        -------
        DataFrame avec colonnes : time, survival_proba, default_proba
        """
        self._check_fitted()
        if times is None:
            times = np.arange(1, 61)

        cov = X_one[self.covariates_].fillna(0)
        sf  = self.cox_fitter_.predict_survival_function(cov, times=times)

        result = pd.DataFrame({
            "time":           times,
            "survival_proba": sf.values.flatten(),
            "default_proba":  1.0 - sf.values.flatten(),
        })
        return result

    def get_km_curve(self) -> pd.DataFrame:
        """Retourne la courbe Kaplan-Meier globale."""
        self._check_fitted()
        km_df = self.km_fitter_.survival_function_.reset_index()
        km_df.columns = ["time", "survival_proba"]
        km_df["default_proba"] = 1.0 - km_df["survival_proba"]
        return km_df

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "median_survival": self.median_survival_,
            "c_index":         self.metadata_.get("c_index"),
            "covariates":      self.covariates_,
        })
        return base
