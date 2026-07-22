"""
engines/data_engine.py — Data Engine (Portfolio Intelligence)
==============================================================

Répond aux questions quantitatives sur le portefeuille.
Lit directement PostgreSQL (risk.*/features.*, Phases 1-9) — source
officielle du pipeline — épinglé sur le dernier run réussi de chaque
phase productrice via `latest_run_id()`, jamais `MAX(run_id)`.

Traduit la question en requête analytique → résultat chiffré.
Pas d'hallucination possible : les chiffres viennent directement des données.
"""
from __future__ import annotations
import re
import sys
from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(ROOT / "src"))

from data_engineering import (
    managed_connection, read_fact_ifrs9_ecl, read_fact_decisions,
    read_fact_profitability, read_fact_phase9_batch_scores,
    read_fact_shap_global, read_feature_retail_snapshots, read_feature_corporate_snapshots,
    NoSuccessfulRunError,
)

# Mapping clé Data Engine → reader PostgreSQL (chacun s'épingle sur
# latest_run_id() de sa phase productrice — voir src/data_engineering/readers.py)
_READERS = {
    "ecl":           lambda conn: read_fact_ifrs9_ecl(conn),
    "decisions":     lambda conn: read_fact_decisions(conn),
    "profitability": lambda conn: read_fact_profitability(conn),
    "batch":         lambda conn: read_fact_phase9_batch_scores(conn),
    "shap_retail":   lambda conn: read_fact_shap_global(conn, segment="RETAIL"),
    "shap_corp":     lambda conn: read_fact_shap_global(conn, segment="CORPORATE"),
    "retail_fs":     lambda conn: read_feature_retail_snapshots(conn),
    "corp_fs":       lambda conn: read_feature_corporate_snapshots(conn),
}


class DataEngine:
    """Répond aux questions quantitatives sur le portefeuille.

    Utilise des patterns de questions pour router vers les bonnes
    requêtes analytiques sur PostgreSQL (Phases 1-9).
    """

    def __init__(self, llm_provider):
        self.llm   = llm_provider
        self._cache: Dict[str, pd.DataFrame] = {}

    def _load(self, key: str) -> pd.DataFrame | None:
        if key in self._cache:
            return self._cache[key]
        reader = _READERS.get(key)
        if reader is None:
            return None
        try:
            with managed_connection() as conn:
                df = reader(conn)
        except NoSuccessfulRunError:
            return None
        self._cache[key] = df
        return df

    def run(self, question: str, conversation_history: str = "") -> Dict:
        """Répond à une question quantitative sur le portefeuille."""
        q = question.lower()

        # Router vers la bonne requête analytique
        data_result = self._route_query(q)
        context     = self._format_context(data_result)

        # LLM pour formuler la réponse en langage naturel
        prompt = (
            f"Tu es un analyste risque bancaire UEMOA. "
            f"Réponds à la question en utilisant UNIQUEMENT les données suivantes.\n\n"
            f"DONNÉES DU PORTEFEUILLE :\n{context}\n\n"
            f"QUESTION : {question}\n\n"
            f"Réponse (concise, chiffrée, en XOF) :"
        )
        response = self.llm.generate(prompt)

        return {
            "answer":      response.content,
            "data":        data_result,
            "context":     context,
            "sources":     [{"source": k, "page": "postgresql"} for k in data_result.keys()],
            "engine":      "data",
        }

    def _route_query(self, q: str) -> Dict:
        """Route la question vers les bonnes requêtes analytiques."""
        result = {}

        # ECL / Provisions
        if any(w in q for w in ["ecl", "provision", "perte", "loss"]):
            ecl = self._load("ecl")
            if ecl is not None and "ecl_xof" in ecl.columns:
                result["ecl_total_xof"]    = float(ecl["ecl_xof"].sum())
                result["ecl_moyen_xof"]    = float(ecl["ecl_xof"].mean())
                result["ead_total_xof"]    = float(ecl["ead_xof"].sum()) if "ead_xof" in ecl.columns else None
                result["coverage_ratio"]   = (result["ecl_total_xof"] / result["ead_total_xof"]
                                               if result.get("ead_total_xof") else None)
                if "stage" in ecl.columns:
                    dist = ecl.groupby("stage")["ecl_xof"].sum()
                    result["ecl_by_stage"] = dist.to_dict()
                if "segment" in ecl.columns:
                    result["ecl_by_segment"] = ecl.groupby("segment")["ecl_xof"].sum().to_dict()

        # Stage / IFRS 9 staging
        if any(w in q for w in ["stage", "staging", "sicr", "ifrs"]):
            ecl = self._load("ecl")
            if ecl is not None and "stage" in ecl.columns:
                counts = ecl["stage"].value_counts()
                total  = len(ecl)
                result["stage_distribution"] = {
                    f"Stage_{s}": {"n": int(n), "pct": round(n/total*100, 1)}
                    for s, n in counts.items()
                }

        # PD / Probabilité de défaut
        if any(w in q for w in ["pd", "probabilité", "default", "défaut"]):
            batch = self._load("batch")
            if batch is not None and "pd_cal" in batch.columns:
                result["pd_moyen"]         = round(float(batch["pd_cal"].mean()), 4)
                result["pd_median"]        = round(float(batch["pd_cal"].median()), 4)
                result["pd_p95"]           = round(float(batch["pd_cal"].quantile(0.95)), 4)
                result["n_pd_high"]        = int((batch["pd_cal"] > 0.10).sum())
                if "segment" in batch.columns:
                    result["pd_by_segment"] = batch.groupby("segment")["pd_cal"].mean().round(4).to_dict()

        # RAROC / Profitabilité
        if any(w in q for w in ["raroc", "profitab", "rentabilité", "eva", "rendement"]):
            prof = self._load("profitability")
            if prof is not None:
                if "raroc" in prof.columns:
                    # RAROC global = pondéré par le capital économique (ou EAD si dispo)
                    # Pas la moyenne arithmétique simple qui peut être biaisée
                    if "capital_eco_xof" in prof.columns and prof["capital_eco_xof"].sum() > 0:
                        weights = prof["capital_eco_xof"]
                        raroc_global = float((prof["raroc"] * weights).sum() / weights.sum())
                    elif "ead_xof" in prof.columns and prof["ead_xof"].sum() > 0:
                        weights = prof["ead_xof"]
                        raroc_global = float((prof["raroc"] * weights).sum() / weights.sum())
                    else:
                        raroc_global = float(prof["raroc"].mean())

                    result["raroc_global_pondere"] = round(raroc_global, 4)
                    result["raroc_median"]         = round(float(prof["raroc"].median()), 4)
                    result["pct_raroc_pos"]        = round(float((prof["raroc"] > 0).mean()), 4)
                    result["pct_above_hurdle_13"]  = round(float((prof["raroc"] > 0.13).mean()), 4)

                if "eva_xof" in prof.columns:
                    result["eva_total_xof"] = float(prof["eva_xof"].sum())

                if "segment" in prof.columns and "raroc" in prof.columns:
                    if "capital_eco_xof" in prof.columns:
                        # RAROC par segment pondéré
                        raroc_seg = {}
                        for seg, grp in prof.groupby("segment"):
                            w = grp["capital_eco_xof"]
                            if w.sum() > 0:
                                raroc_seg[seg] = round(float((grp["raroc"] * w).sum() / w.sum()), 4)
                            else:
                                raroc_seg[seg] = round(float(grp["raroc"].mean()), 4)
                        result["raroc_by_segment"] = raroc_seg
                    else:
                        result["raroc_by_segment"] = prof.groupby("segment")["raroc"].mean().round(4).to_dict()

        # Décisions crédit
        if any(w in q for w in ["decision", "décision", "approv", "reject", "rejet"]):
            dec = self._load("decisions")
            if dec is not None and "decision" in dec.columns:
                counts = dec["decision"].value_counts()
                total  = len(dec)
                result["decision_distribution"] = {
                    d: {"n": int(n), "pct": round(n/total*100, 1)}
                    for d, n in counts.items()
                }
                result["n_total_decisions"] = total

        # SHAP / Feature importance
        if any(w in q for w in ["shap", "feature", "importance", "facteur", "variable"]):
            shap = self._load("shap_retail")
            if shap is not None and "feature" in shap.columns:
                top5 = shap.nlargest(5, "shap_mean_abs") if "shap_mean_abs" in shap.columns else shap.head(5)
                result["top_risk_features_retail"] = top5[["feature", "shap_mean_abs"]].to_dict("records")
            shap_c = self._load("shap_corp")
            if shap_c is not None and "feature" in shap_c.columns:
                top5c = shap_c.nlargest(5, "shap_mean_abs") if "shap_mean_abs" in shap_c.columns else shap_c.head(5)
                result["top_risk_features_corporate"] = top5c[["feature", "shap_mean_abs"]].to_dict("records")

        # Portefeuille global
        if any(w in q for w in ["portefeuille", "portfolio", "total", "global", "ensemble"]):
            batch = self._load("batch")
            if batch is not None:
                result["n_comptes_total"]  = len(batch)
                result["ead_total_xof"]    = float(batch["ead_xof"].sum()) if "ead_xof" in batch.columns else None
                result["ecl_total_xof"]    = float(batch["ecl_xof"].sum()) if "ecl_xof" in batch.columns else None
                if "segment" in batch.columns:
                    result["n_by_segment"] = batch["segment"].value_counts().to_dict()

        if not result:
            result["message"] = "Aucune donnée trouvée pour cette question."

        return result

    @staticmethod
    def _format_context(data: Dict) -> str:
        """Formate les données en texte structuré pour le LLM."""
        lines = []
        for key, val in data.items():
            if isinstance(val, dict):
                lines.append(f"{key}:")
                for k2, v2 in val.items():
                    lines.append(f"  {k2}: {v2}")
            elif isinstance(val, list):
                lines.append(f"{key}:")
                for item in val[:10]:
                    lines.append(f"  {item}")
            elif isinstance(val, float):
                if "xof" in key.lower():
                    lines.append(f"{key}: {val/1e6:.2f} M XOF ({val:,.0f} XOF)")
                elif "ratio" in key.lower() or "pct" in key.lower() or "moyen" in key.lower():
                    lines.append(f"{key}: {val:.2%}" if val < 1 else f"{key}: {val:.4f}")
                else:
                    lines.append(f"{key}: {val}")
            else:
                lines.append(f"{key}: {val}")
        return "\n".join(lines)