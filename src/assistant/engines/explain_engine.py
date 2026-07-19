"""
engines/explain_engine.py — Explain Engine
===========================================

Traduit les résultats techniques des modèles en langage métier.
Ne recalcule rien — agrège ce qui existe déjà.

Sources :
  - SHAP Phase 4 (feature importance)
  - DecisionRecord Phase 8
  - AnomalyReport Phase 9
  - VerificationReport Phase 9
  - Feature provenance Phase 9

Exemples :
  "Pourquoi PD = 18% ?" → explication SHAP en langage naturel
  "Quels facteurs augmentent le risque ?" → top features positives
  "Pourquoi RAROC négatif ?" → analyse profitabilité
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(ROOT / "src"))

from data_engineering import (
    managed_connection, read_fact_shap_global, read_fact_profitability,
    read_fact_ifrs9_ecl, NoSuccessfulRunError,
)

# Dictionnaire de traduction feature → description métier
FEATURE_DESCRIPTIONS = {
    # Comportementales
    "dpd_worst_state":      "historique de retard de paiement (jours de retard maximum)",
    "pct_months_late":      "proportion de mois avec retard de paiement",
    "max_consecutive_90":   "nombre de mois consécutifs en retard grave (>90 jours)",
    "n_dpd90_events":       "nombre d'incidents de retard grave",
    "dpd_trend":            "tendance des retards de paiement",
    "n_restructurations":   "nombre de restructurations de crédit passées",
    # Financières
    "dti":                  "ratio endettement / revenu (Debt-to-Income)",
    "ratio_couverture":     "ratio de couverture par les garanties",
    "revenu_mensuel_xof":   "revenu mensuel déclaré (XOF)",
    "credit_amount_xof":    "montant du crédit demandé (XOF)",
    "annual_rate":          "taux d'intérêt annuel appliqué",
    "monthly_payment_xof":  "mensualité de remboursement (XOF)",
    # Corporate
    "z_score":              "score de solidité financière Altman Z-Score",
    "ebit_ta":              "rentabilité d'exploitation (EBIT / Total Actif)",
    "s_ta":                 "rotation des actifs (CA / Total Actif)",
    "bve_tl":               "levier financier (Capitaux Propres / Dettes)",
    "wc_ta":                "liquidité (Fonds de Roulement / Total Actif)",
    "re_ta":                "réserves accumulées (Résultat Reporté / Total Actif)",
    # Macro
    "macro_inflation":      "taux d'inflation UEMOA",
    "macro_croissance":     "croissance du PIB UEMOA",
    "macro_taux_directeur": "taux directeur BCEAO",
    # Stabilité
    "stabilite_profil":     "stabilité du profil client (ancienneté, emploi)",
    "garantie_type_score":  "qualité des garanties fournies",
}


class ExplainEngine:
    """Traduit les résultats techniques en explication métier."""

    def __init__(self, llm_provider):
        self.llm   = llm_provider
        self._shap_retail = None
        self._shap_corp   = None

    def _load_shap(self) -> None:
        if self._shap_retail is None or self._shap_corp is None:
            try:
                with managed_connection() as conn:
                    if self._shap_retail is None:
                        self._shap_retail = read_fact_shap_global(conn, segment="RETAIL")
                    if self._shap_corp is None:
                        self._shap_corp = read_fact_shap_global(conn, segment="CORPORATE")
            except NoSuccessfulRunError:
                pass

    def run(self, question: str, conversation_history: str = "") -> Dict:
        """Répond à une question d'explication technique."""
        self._load_shap()
        q = question.lower()

        # Router vers le bon type d'explication
        if any(w in q for w in ["pd", "probabilité", "default", "risque"]):
            context = self._explain_pd()
        elif any(w in q for w in ["raroc", "profitab", "rentab"]):
            context = self._explain_raroc()
        elif any(w in q for w in ["ecl", "provision", "stage"]):
            context = self._explain_ecl()
        elif any(w in q for w in ["shap", "feature", "facteur", "variable", "importance"]):
            context = self._explain_shap_global()
        elif any(w in q for w in ["lgd", "perte", "recouvrement"]):
            context = self._explain_lgd()
        else:
            context = self._explain_shap_global()

        prompt = (
            f"Tu es un expert en modélisation du risque de crédit bancaire UEMOA.\n"
            f"Explique en langage clair et accessible (pour un analyste non-quant) "
            f"les résultats techniques suivants.\n"
            f"Utilise des exemples concrets et des analogies simples.\n\n"
            f"RÉSULTATS TECHNIQUES :\n{context}\n\n"
            f"QUESTION : {question}\n\n"
            f"Explication métier :"
        )
        response = self.llm.generate(prompt)

        return {
            "answer":  response.content,
            "context": context,
            "sources": [{"source": "SHAP Phase 4 + Engines Phase 1-9", "page": "global"}],
            "engine":  "explain",
        }

    def _explain_shap_global(self) -> str:
        lines = ["=== IMPORTANCE DES FEATURES (SHAP Global) ===\n"]

        if self._shap_retail is not None:
            lines.append("RETAIL — Top 10 facteurs de risque :")
            shap = self._shap_retail
            col  = "shap_mean_abs" if "shap_mean_abs" in shap.columns else shap.columns[-1]
            top10 = shap.nlargest(10, col) if col in shap.columns else shap.head(10)
            for _, row in top10.iterrows():
                feat  = row.get("feature", "?")
                val   = float(row.get(col, 0))
                desc  = FEATURE_DESCRIPTIONS.get(feat, feat)
                lines.append(f"  {feat} (SHAP={val:.4f}) → {desc}")
            lines.append("")

        if self._shap_corp is not None:
            lines.append("CORPORATE — Top 10 facteurs de risque :")
            shap = self._shap_corp
            col  = "shap_mean_abs" if "shap_mean_abs" in shap.columns else shap.columns[-1]
            top10 = shap.nlargest(10, col) if col in shap.columns else shap.head(10)
            for _, row in top10.iterrows():
                feat  = row.get("feature", "?")
                val   = float(row.get(col, 0))
                desc  = FEATURE_DESCRIPTIONS.get(feat, feat)
                lines.append(f"  {feat} (SHAP={val:.4f}) → {desc}")

        return "\n".join(lines)

    def _explain_pd(self) -> str:
        lines = ["=== MODÈLE PD — EXPLICATION ===\n"]
        lines.append("Le modèle PD (Probabilité de Défaut) prédit la probabilité")
        lines.append("qu'un client ne rembourse pas son crédit dans les 12 prochains mois.\n")
        lines.append("Modèles utilisés :")
        lines.append("  - Retail : Logistic Regression (champion, AUC=0.594)")
        lines.append("  - Corporate : LightGBM (champion, AUC=0.851)\n")
        lines.append("Facteurs qui AUGMENTENT le PD :")
        lines.append("  + dpd_worst_state élevé → plus de jours de retard = plus risqué")
        lines.append("  + pct_months_late élevé → historique de retards fréquents")
        lines.append("  + dti élevé → revenu trop faible par rapport à la dette")
        lines.append("  + z_score faible → entreprise fragile financièrement\n")
        lines.append("Facteurs qui RÉDUISENT le PD :")
        lines.append("  - ratio_couverture élevé → bonnes garanties")
        lines.append("  - stabilite_profil élevée → emploi stable")
        lines.append("  - revenu_mensuel_xof élevé → capacité de remboursement")
        return "\n".join(lines)

    def _explain_raroc(self) -> str:
        lines = ["=== RAROC — EXPLICATION ===\n"]
        lines.append("RAROC = (Revenus nets - Coûts - Pertes attendues) / Capital économique\n")
        lines.append("Interprétation :")
        lines.append("  RAROC > hurdle rate (13% Retail / 15% Corporate) → crédit rentable")
        lines.append("  RAROC < 0 → crédit génère une perte économique\n")
        lines.append("Résultats actuels du portefeuille :")
        try:
            with managed_connection() as conn:
                prof = read_fact_profitability(conn)
            if "raroc" in prof.columns:
                lines.append(f"  RAROC moyen global : {prof['raroc'].mean():.2%}")
                if "segment" in prof.columns:
                    by_seg = prof.groupby("segment")["raroc"].mean()
                    for seg, val in by_seg.items():
                        lines.append(f"  RAROC {seg} : {val:.2%}")
        except NoSuccessfulRunError:
            pass
        lines.append("\nCauses d'un RAROC négatif :")
        lines.append("  - PD trop élevée (pertes attendues > revenus)")
        lines.append("  - Taux d'intérêt insuffisant (sous-pricing)")
        lines.append("  - Capital réglementaire trop lourd (Corporate)")
        return "\n".join(lines)

    def _explain_ecl(self) -> str:
        lines = ["=== ECL IFRS 9 — EXPLICATION ===\n"]
        lines.append("ECL = PD × LGD × EAD\n")
        lines.append("  PD  = Probabilité de Défaut (modèle ML)")
        lines.append("  LGD = Loss Given Default (perte en cas de défaut, modèle Beta Regression)")
        lines.append("  EAD = Exposure At Default (encours estimé au moment du défaut)\n")
        try:
            with managed_connection() as conn:
                ecl = read_fact_ifrs9_ecl(conn)
            lines.append("Résultats actuels :")
            lines.append(f"  ECL total : {ecl['ecl_xof'].sum()/1e9:.3f} Mds XOF")
            if "stage" in ecl.columns:
                for stage, grp in ecl.groupby("stage"):
                    pct = len(grp) / len(ecl)
                    lines.append(f"  Stage {stage} : {pct:.1%} des comptes ({grp['ecl_xof'].sum()/1e6:.1f}M XOF)")
        except NoSuccessfulRunError:
            pass
        return "\n".join(lines)

    def _explain_lgd(self) -> str:
        lines = ["=== LGD — EXPLICATION ===\n"]
        lines.append("LGD = Loss Given Default = % du montant perdu en cas de défaut\n")
        lines.append("Modèle : Beta Regression (adapté pour valeurs entre 0 et 1)\n")
        lines.append("Facteurs qui réduisent le LGD (= meilleur recouvrement) :")
        lines.append("  - ratio_couverture élevé → garanties importantes")
        lines.append("  - type_garantie = hypothèque → sûreté réelle")
        lines.append("  - caution bancaire → garantie fiable\n")
        lines.append("LGD typique en contexte UEMOA :")
        lines.append("  Hypothèque : LGD ≈ 25-35%")
        lines.append("  Nantissement : LGD ≈ 35-45%")
        lines.append("  Caution : LGD ≈ 45-55%")
        lines.append("  Sans garantie : LGD ≈ 65-75%")
        return "\n".join(lines)
