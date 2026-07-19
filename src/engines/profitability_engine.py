"""
profitability_engine.py — ProfitabilityEngine : RAROC / EVA / Pricing
======================================================================

Calcule la rentabilité ajustée au risque pour chaque compte
et pour le portefeuille global.

Formules :

  Risk-based Pricing (taux suggéré minimum) :
    Taux = BCEAO + Spread_financement + PD × LGD + OpEx
    où :
      BCEAO            = 5.5%  (taux directeur BCEAO — hypothèse)
      Spread_financement = 1.5%  (coût de refinancement banque)
      PD × LGD         = coût du risque attendu
      OpEx             = 2.0%  (frais opérationnels / EAD)

    Ce taux représente le taux minimum en-dessous duquel le crédit
    détruit de la valeur. Tout taux au-dessus génère une EVA positive.

  Revenu net :
    Revenu_brut = EAD × taux_appliqué
    Revenu_net  = Revenu_brut - Coût_financement
    Coût_financement = EAD × (BCEAO + Spread)

  RAROC (Return on Risk-Adjusted Capital) :
    RAROC = (Revenu_net - EL - OpEx) / Capital_économique
    EL    = PD × LGD × EAD  (Expected Loss — coût du risque)
    OpEx  = EAD × taux_opex
    Capital_économique = EAD × ratio_capital (8% Bâle II)

  EVA (Economic Value Added) :
    EVA = (RAROC - Hurdle_rate) × Capital_économique
    EVA > 0 → création de valeur pour les actionnaires
    EVA < 0 → destruction de valeur

Hurdle rate par segment (configurable) :
  Retail    : 13%  (coût estimé des fonds propres — marché UEMOA)
  Corporate : 15%  (risque de concentration plus élevé)
  Source : hypothèse de travail cohérente avec les pratiques bancaires
           de la zone UEMOA. Le hurdle rate BCEAO officiel n'est pas
           publié — cette valeur est un proxy raisonnable.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from engines.base_engine import BaseEngine


# ── Paramètres macroéconomiques UEMOA ────────────────────────
BCEAO_RATE       = 0.055   # Taux directeur BCEAO (hypothèse)
SPREAD_FINANCING = 0.015   # Spread de refinancement
OPEX_RATE        = 0.020   # Frais opérationnels / EAD
CAPITAL_RATIO    = 0.080   # Ratio de capital Bâle II

HURDLE_RATES = {
    "RETAIL":    0.13,
    "CORPORATE": 0.15,
    "DEFAULT":   0.13,
}


class ProfitabilityEngine(BaseEngine):
    """Engine de rentabilité — RAROC / EVA / Risk-based Pricing.

    Parameters
    ----------
    hurdle_retail    : hurdle rate Retail (défaut 13%)
    hurdle_corporate : hurdle rate Corporate (défaut 15%)
    bceao_rate       : taux directeur BCEAO
    spread_financing : spread de refinancement
    opex_rate        : frais opérationnels / EAD
    capital_ratio    : ratio de capital Bâle II
    """

    def __init__(
        self,
        hurdle_retail:    float = HURDLE_RATES["RETAIL"],
        hurdle_corporate: float = HURDLE_RATES["CORPORATE"],
        bceao_rate:       float = BCEAO_RATE,
        spread_financing: float = SPREAD_FINANCING,
        opex_rate:        float = OPEX_RATE,
        capital_ratio:    float = CAPITAL_RATIO,
        version:          str   = "1.0",
        role:             str   = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)
        self.hurdle_retail    = hurdle_retail
        self.hurdle_corporate = hurdle_corporate
        self.bceao_rate       = bceao_rate
        self.spread_financing = spread_financing
        self.opex_rate        = opex_rate
        self.capital_ratio    = capital_ratio

        # Résultats après fit()
        self.results_df_     = None
        self.portfolio_kpis_ = {}

    # ── Formules unitaires ────────────────────────────────────

    def compute_pricing(self, pd: float, lgd: float) -> float:
        """Taux suggéré minimum (risk-based pricing)."""
        return (
            self.bceao_rate
            + self.spread_financing
            + pd * lgd
            + self.opex_rate
        )

    def compute_raroc(
        self,
        ead:          float,
        annual_rate:  float,
        pd:           float,
        lgd:          float,
    ) -> float:
        """RAROC = (Revenu_net - EL - OpEx) / Capital_éco."""
        revenu_brut  = ead * annual_rate
        cout_fin     = ead * (self.bceao_rate + self.spread_financing)
        revenu_net   = revenu_brut - cout_fin
        el           = pd * lgd * ead
        opex         = ead * self.opex_rate
        capital_eco  = ead * self.capital_ratio

        if capital_eco <= 0:
            return 0.0
        return (revenu_net - el - opex) / capital_eco

    def compute_eva(
        self,
        raroc:       float,
        ead:         float,
        segment:     str,
    ) -> float:
        """EVA = (RAROC - hurdle) × Capital_éco."""
        hurdle      = self.hurdle_retail if segment == "RETAIL" else self.hurdle_corporate
        capital_eco = ead * self.capital_ratio
        return (raroc - hurdle) * capital_eco

    def get_hurdle(self, segment: str) -> float:
        """Retourne le hurdle rate pour un segment."""
        return (
            self.hurdle_retail if segment == "RETAIL"
            else self.hurdle_corporate
        )

    # ── Interface publique ─────────────────────────────────────

    def fit(
        self,
        ecl_df:        pd.DataFrame,
        y:             pd.Series | None = None,
        annual_rate_col: str = "annual_rate",
        **kwargs,
    ) -> "ProfitabilityEngine":
        """Calcule RAROC, EVA et pricing pour tout le portefeuille.

        Parameters
        ----------
        ecl_df         : DataFrame IFRS9Engine (pd_used, lgd, ead_xof, ecl_xof, segment)
        annual_rate_col: colonne du taux appliqué (si disponible)
        """
        df = ecl_df.copy()

        # Taux appliqué : utiliser la colonne si disponible, sinon hypothèse
        if annual_rate_col in df.columns:
            df["annual_rate"] = df[annual_rate_col]
        else:
            # Taux moyen hypothèse UEMOA par segment
            df["annual_rate"] = np.where(
                df["segment"] == "RETAIL", 0.155, 0.130
            )

        # ── Calcul vectorisé ──────────────────────────────────

        # Risk-based pricing
        df["taux_suggere"] = (
            self.bceao_rate
            + self.spread_financing
            + df["pd_used"] * df["lgd"]
            + self.opex_rate
        )

        # Composantes de rentabilité
        df["revenu_brut_xof"]  = df["ead_xof"] * df["annual_rate"]
        df["cout_fin_xof"]     = df["ead_xof"] * (self.bceao_rate + self.spread_financing)
        df["revenu_net_xof"]   = df["revenu_brut_xof"] - df["cout_fin_xof"]
        df["el_xof"]           = df["pd_used"] * df["lgd"] * df["ead_xof"]
        df["opex_xof"]         = df["ead_xof"] * self.opex_rate
        df["capital_eco_xof"]  = df["ead_xof"] * self.capital_ratio

        # RAROC
        numerateur = df["revenu_net_xof"] - df["el_xof"] - df["opex_xof"]
        df["raroc"] = numerateur / df["capital_eco_xof"].replace(0, np.nan)
        df["raroc"] = df["raroc"].fillna(0)

        # Hurdle rate par segment
        df["hurdle_rate"] = np.where(
            df["segment"] == "RETAIL",
            self.hurdle_retail,
            self.hurdle_corporate,
        )

        # EVA
        df["eva_xof"] = (df["raroc"] - df["hurdle_rate"]) * df["capital_eco_xof"]

        # Décision rentabilité
        df["above_hurdle"]       = df["raroc"] >= df["hurdle_rate"]
        df["taux_sous_prix"]     = df["annual_rate"] < df["taux_suggere"]
        df["marge_nette_pct"]    = (df["annual_rate"] - df["taux_suggere"]) * 100

        self.results_df_ = df

        # KPIs portefeuille
        self.portfolio_kpis_ = self._compute_portfolio_kpis(df)

        self._mark_fitted({
            "n_accounts":     len(df),
            "hurdle_retail":  self.hurdle_retail,
            "hurdle_corp":    self.hurdle_corporate,
            "bceao_rate":     self.bceao_rate,
            "portfolio_kpis": self.portfolio_kpis_,
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne le RAROC pour chaque compte."""
        self._check_fitted()
        return self.results_df_["raroc"].values

    def _compute_portfolio_kpis(self, df: pd.DataFrame) -> dict:
        """Calcule les KPIs au niveau portefeuille."""
        total_revenu     = float(df["revenu_net_xof"].sum())
        total_el         = float(df["el_xof"].sum())
        total_opex       = float(df["opex_xof"].sum())
        total_capital    = float(df["capital_eco_xof"].sum())
        total_ead        = float(df["ead_xof"].sum())
        total_eva        = float(df["eva_xof"].sum())

        raroc_portfolio  = (total_revenu - total_el - total_opex) / max(total_capital, 1)

        kpis = {
            "raroc_portfolio":       round(raroc_portfolio, 4),
            "raroc_portfolio_pct":   round(raroc_portfolio * 100, 2),
            "eva_total_mxof":        round(total_eva / 1e6, 2),
            "revenu_net_mxof":       round(total_revenu / 1e6, 2),
            "el_total_mxof":         round(total_el / 1e6, 2),
            "opex_total_mxof":       round(total_opex / 1e6, 2),
            "capital_eco_mxof":      round(total_capital / 1e6, 2),
            "ead_total_mxof":        round(total_ead / 1e6, 2),
            "n_above_hurdle":        int(df["above_hurdle"].sum()),
            "pct_above_hurdle":      round(df["above_hurdle"].mean() * 100, 2),
            "n_sous_prix":           int(df["taux_sous_prix"].sum()),
            "pct_sous_prix":         round(df["taux_sous_prix"].mean() * 100, 2),
        }

        # KPIs par segment
        for seg in ["RETAIL", "CORPORATE"]:
            sub = df[df["segment"] == seg]
            if len(sub) == 0:
                continue
            hurdle = self.hurdle_retail if seg == "RETAIL" else self.hurdle_corporate
            r_num  = sub["revenu_net_xof"].sum() - sub["el_xof"].sum() - sub["opex_xof"].sum()
            r_den  = sub["capital_eco_xof"].sum()
            raroc_seg = r_num / max(r_den, 1)

            kpis[f"raroc_{seg.lower()}_pct"]    = round(raroc_seg * 100, 2)
            kpis[f"eva_{seg.lower()}_mxof"]     = round(sub["eva_xof"].sum() / 1e6, 2)
            kpis[f"hurdle_{seg.lower()}_pct"]   = round(hurdle * 100, 2)
            kpis[f"n_above_hurdle_{seg.lower()}"] = int((sub["raroc"] >= hurdle).sum())

        return kpis

    # ── Analyses complémentaires ──────────────────────────────

    def top_accounts_by_eva(self, n: int = 10, ascending: bool = False) -> pd.DataFrame:
        """Retourne les N comptes avec le plus/moins d'EVA."""
        self._check_fitted()
        cols = ["account_id","segment","stage","pd_used","lgd",
                "ead_xof","annual_rate","taux_suggere",
                "raroc","hurdle_rate","eva_xof","above_hurdle"]
        available = [c for c in cols if c in self.results_df_.columns]
        return (
            self.results_df_[available]
            .sort_values("eva_xof", ascending=ascending)
            .head(n)
        )

    def segment_summary(self) -> pd.DataFrame:
        """Résumé RAROC / EVA par segment."""
        self._check_fitted()
        rows = []
        for seg in self.results_df_["segment"].unique():
            sub    = self.results_df_[self.results_df_["segment"] == seg]
            hurdle = self.hurdle_retail if seg == "RETAIL" else self.hurdle_corporate
            r_num  = (sub["revenu_net_xof"] - sub["el_xof"] - sub["opex_xof"]).sum()
            r_den  = sub["capital_eco_xof"].sum()
            raroc  = r_num / max(r_den, 1)
            rows.append({
                "segment":        seg,
                "n_comptes":      len(sub),
                "ead_mxof":       round(sub["ead_xof"].sum() / 1e6, 2),
                "raroc_pct":      round(raroc * 100, 2),
                "hurdle_pct":     round(hurdle * 100, 2),
                "eva_mxof":       round(sub["eva_xof"].sum() / 1e6, 2),
                "pct_above_hurdle": round((sub["raroc"] >= hurdle).mean() * 100, 2),
                "taux_moyen_pct": round(sub["annual_rate"].mean() * 100, 2),
                "taux_suggere_moy_pct": round(sub["taux_suggere"].mean() * 100, 2),
            })
        return pd.DataFrame(rows)

    def print_report(self) -> None:
        """Affiche le rapport de rentabilité portefeuille."""
        self._check_fitted()
        k = self.portfolio_kpis_
        print(f"\n  RAROC portefeuille     : {k['raroc_portfolio_pct']:>8.2f}%")
        print(f"  EVA totale             : {k['eva_total_mxof']:>8.2f} M XOF")
        print(f"  Revenu net             : {k['revenu_net_mxof']:>8.2f} M XOF")
        print(f"  Expected Loss (EL)     : {k['el_total_mxof']:>8.2f} M XOF")
        print(f"  Capital économique     : {k['capital_eco_mxof']:>8.2f} M XOF")
        print(f"  Comptes au-dessus hurdle : {k['pct_above_hurdle']:.1f}%")
        print(f"  Comptes sous-tarifés   : {k['pct_sous_prix']:.1f}%")
        print()
        print(self.segment_summary().to_string(index=False))

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "hurdle_retail":    self.hurdle_retail,
            "hurdle_corporate": self.hurdle_corporate,
            "portfolio_kpis":   self.portfolio_kpis_,
        })
        return base
