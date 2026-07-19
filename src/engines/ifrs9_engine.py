"""
ifrs9_engine.py — IFRS9Engine : ECL Calculator
===============================================

Calcule l'Expected Credit Loss (ECL) selon IFRS 9
pour chaque compte du portefeuille, en intégrant :

  - Le stage IFRS 9 (SICREngine)
  - La PD adaptée au stage (PDEngine + SurvivalEngine)
  - La LGD du compte (LGDEngine — Beta Regression)
  - L'EAD du compte (EADEngine)

Formules :

  Stage 1 (sain) :
    ECL = PD_12M × LGD × EAD
    PD_12M = probabilité de défaut sur 12 mois (PDEngine)

  Stage 2 (SICR) :
    ECL = PD_Lifetime × LGD × EAD
    PD_Lifetime = 1 - S(T_résiduelle | X) via Cox (SurvivalEngine)

  Stage 3 (défaut) :
    ECL = PD=1.0 × LGD × EAD
    Note : LGD reste le modèle Beta Regression (pas 100% forfaitaire)
           conformément à la décision Phase 5 — la LGD estimée
           reflète les récupérations attendues même en cas de défaut.

ECL = somme des ECL individuels sur le portefeuille.

Matrice de migration (optionnelle) :
  Proportion de comptes migrant entre stages d'une période à l'autre.
  Indicateur de dégradation progressive du portefeuille.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from engines.base_engine import BaseEngine
from engines.pd_engine import PDEngine
from engines.lgd_engine import LGDEngine
from engines.ead_engine import EADEngine
from engines.sicr_engine import SICREngine
from engines.survival_engine import SurvivalEngine


class IFRS9Engine(BaseEngine):
    """Engine IFRS 9 — ECL Stage 1/2/3 par compte.

    Parameters
    ----------
    pd_engine        : PDEngine entraîné (PD 12 mois)
    lgd_engine       : LGDEngine entraîné (Beta Regression)
    ead_engine       : EADEngine (formule mécanique)
    sicr_retail      : SICREngine Retail
    sicr_corporate   : SICREngine Corporate
    survival_retail  : SurvivalEngine Retail (Lifetime PD)
    survival_corp    : SurvivalEngine Corporate (Lifetime PD)
    """

    def __init__(
        self,
        pd_retail:       PDEngine | None = None,
        pd_corporate:    PDEngine | None = None,
        lgd_engine:      LGDEngine | None = None,
        ead_engine:      EADEngine | None = None,
        sicr_retail:     SICREngine | None = None,
        sicr_corporate:  SICREngine | None = None,
        survival_retail: SurvivalEngine | None = None,
        survival_corp:   SurvivalEngine | None = None,
        version:         str = "1.0",
        role:            str = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)

        self.pd_retail       = pd_retail
        self.pd_corporate    = pd_corporate
        self.lgd_engine      = lgd_engine
        self.ead_engine      = ead_engine
        self.sicr_retail     = sicr_retail
        self.sicr_corporate  = sicr_corporate
        self.survival_retail = survival_retail
        self.survival_corp   = survival_corp

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None, **kwargs) -> "IFRS9Engine":
        """Valide que tous les engines nécessaires sont disponibles."""
        required = {
            "pd_retail":    self.pd_retail,
            "pd_corporate": self.pd_corporate,
            "lgd_engine":   self.lgd_engine,
            "ead_engine":   self.ead_engine,
            "sicr_retail":  self.sicr_retail,
            "sicr_corporate": self.sicr_corporate,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"Engines manquants pour IFRS9Engine : {missing}")

        self._mark_fitted({"engines_loaded": list(required.keys())})
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne l'ECL pour chaque compte (array 1D en XOF)."""
        self._check_fitted()
        result = self.compute_ecl(X)
        return result["ecl_xof"].values

    # ── Calcul ECL ─────────────────────────────────────────────

    def compute_ecl(
        self,
        fs_retail:    pd.DataFrame,
        fs_corporate: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Calcule l'ECL pour tout le portefeuille.

        Parameters
        ----------
        fs_retail    : Feature Store Retail (snapshot actuel)
        fs_corporate : Feature Store Corporate (snapshot actuel)

        Returns
        -------
        DataFrame avec : account_id, segment, stage, pd_used,
                         lgd, ead_xof, ecl_xof, pd_type
        """
        self._check_fitted()
        results = []

        # ── Retail ────────────────────────────────────────────
        if len(fs_retail) > 0:
            retail_ecl = self._compute_ecl_segment(
                fs=fs_retail, segment="RETAIL"
            )
            results.append(retail_ecl)

        # ── Corporate ─────────────────────────────────────────
        if fs_corporate is not None and len(fs_corporate) > 0:
            corp_ecl = self._compute_ecl_segment(
                fs=fs_corporate, segment="CORPORATE"
            )
            results.append(corp_ecl)

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    def _compute_ecl_segment(
        self,
        fs:      pd.DataFrame,
        segment: str,
    ) -> pd.DataFrame:
        """Calcule l'ECL pour un segment (Retail ou Corporate) — vectorisé."""
        from credit_risk_models.data_split import (
            RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        )

        feature_cols = RETAIL_FEATURE_COLS if segment == "RETAIL" else CORPORATE_FEATURE_COLS
        X_feat = fs[feature_cols].fillna(0)

        pd_engine   = self.pd_retail    if segment == "RETAIL" else self.pd_corporate
        sicr_engine = self.sicr_retail  if segment == "RETAIL" else self.sicr_corporate
        survival    = self.survival_retail if segment == "RETAIL" else self.survival_corp

        # 1. Stage IFRS 9
        sicr_engine.fit(fs)
        staging = sicr_engine.predict_detailed(fs)
        stages  = staging["stage"].values

        # 2. PD 12 mois (Stage 1)
        pd_12m = pd_engine.predict_proba(X_feat)

        # 3. Lifetime PD via Cox — vectorisé sur sous-ensemble Stage 2/3
        pd_lifetime = np.minimum(pd_12m * 3.0, 1.0)  # fallback par défaut
        if survival is not None and survival.is_fitted_:
            cov_cols = [c for c in survival.covariates_ if c in fs.columns]
            X_cov = fs[cov_cols].fillna(0)
            if "duration_months" in fs.columns and "snapshot_age" in fs.columns:
                dur_res = np.maximum(
                    fs["duration_months"].values - fs["snapshot_age"].values, 1
                )
            else:
                dur_res = np.full(len(fs), 36)
            # Calcul vectorisé : on calcule pour tous, c'est plus rapide
            try:
                pd_lifetime = survival.predict_lifetime_pd(X_cov, dur_res)
            except Exception:
                pass  # garde le fallback

        # 4. PD utilisée selon le stage
        pd_used  = np.where(stages == 1, pd_12m,
                   np.where(stages == 2, pd_lifetime, 1.0))
        pd_type  = np.where(stages == 1, "pd_12m",
                   np.where(stages == 2, "pd_lifetime", "pd_stage3"))

        # 5. LGD
        lgd_df = pd.DataFrame({
            "ratio_couverture": fs.get("ratio_couverture", pd.Series(0.5, index=fs.index)),
            "type_garantie":    fs.get("type_garantie", pd.Series("caution", index=fs.index)),
        })
        lgd = self.lgd_engine.predict(lgd_df)

        # 6. EAD
        if not self.ead_engine.is_fitted_:
            self.ead_engine.fit(fs)
        ead = self.ead_engine.predict(fs)

        # 7. ECL = PD × LGD × EAD
        ecl = pd_used * lgd * ead

        result = pd.DataFrame({
            "account_id": fs.get("account_id", pd.Series(range(len(fs)), index=fs.index)),
            "segment":    segment,
            "stage":      stages,
            "pd_12m":     pd_12m,
            "pd_lifetime": pd_lifetime,
            "pd_used":    pd_used,
            "pd_type":    pd_type,
            "lgd":        lgd,
            "ead_xof":    ead,
            "ecl_xof":    ecl,
        })

        return result

    # ── Résumé portefeuille ─────────────────────────────────────

    def portfolio_summary(self, ecl_df: pd.DataFrame) -> dict:
        """Résumé ECL du portefeuille par stage."""
        summary = {
            "ecl_total_xof":       float(ecl_df["ecl_xof"].sum()),
            "ead_total_xof":       float(ecl_df["ead_xof"].sum()),
            "coverage_ratio":      float(ecl_df["ecl_xof"].sum() / max(ecl_df["ead_xof"].sum(), 1)),
            "n_accounts":          len(ecl_df),
        }

        for stage in [1, 2, 3]:
            sub = ecl_df[ecl_df["stage"] == stage]
            summary[f"stage{stage}_n"]       = len(sub)
            summary[f"stage{stage}_pct"]     = round(len(sub) / max(len(ecl_df), 1) * 100, 2)
            summary[f"stage{stage}_ecl_xof"] = float(sub["ecl_xof"].sum())
            summary[f"stage{stage}_ead_xof"] = float(sub["ead_xof"].sum())

        return summary

    def migration_matrix(
        self,
        ecl_df_t0: pd.DataFrame,
        ecl_df_t1: pd.DataFrame,
    ) -> pd.DataFrame:
        """Matrice de migration entre stages de t0 à t1.

        Parameters
        ----------
        ecl_df_t0 : ECL à la période t0
        ecl_df_t1 : ECL à la période t1

        Returns
        -------
        DataFrame 3×3 : proportion de migration entre stages
        """
        merged = ecl_df_t0[["account_id", "stage"]].merge(
            ecl_df_t1[["account_id", "stage"]],
            on="account_id", suffixes=("_t0", "_t1"),
        )

        matrix = pd.crosstab(
            merged["stage_t0"], merged["stage_t1"],
            normalize="index",
        ).round(4)

        matrix.index.name   = "Stage t0 →"
        matrix.columns.name = "Stage t1"
        return matrix

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "engines": {
                "pd_retail":    self.pd_retail is not None,
                "pd_corporate": self.pd_corporate is not None,
                "lgd":          self.lgd_engine is not None,
                "ead":          self.ead_engine is not None,
                "sicr_retail":  self.sicr_retail is not None,
                "sicr_corporate": self.sicr_corporate is not None,
                "survival_retail": self.survival_retail is not None,
                "survival_corp":   self.survival_corp is not None,
            }
        })
        return base
