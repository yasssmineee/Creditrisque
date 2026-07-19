"""
engines/case_engine.py — Case Engine (Dossier Client)
======================================================

Répond aux questions sur un dossier client individuel.

"Pourquoi CLI001234 a été rejeté ?"
"Explique-moi le dossier de ce client."

Sources consultées (PostgreSQL, épinglées sur le dernier run réussi de
chaque phase productrice via latest_run_id()) :
  - risk.fact_client_snapshots (Phase 9)
  - risk.fact_decisions (Phase 8)
  - risk.fact_shap_decisions (Phase 4, format long)
  - features.feature_retail/corporate_snapshots (Phase 2c)
  - risk.fact_ifrs9_ecl (Phase 5)

Les revues humaines HITL restent lues depuis logs/human_reviews.jsonl —
c'est un journal d'audit (comme AuditTrail), volontairement hors périmètre
de la migration PostgreSQL.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from typing import Dict, List
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent.parent
LOGS = ROOT / "logs"
sys.path.append(str(ROOT / "src"))

from data_engineering import (
    managed_connection, read_fact_decisions, read_fact_ifrs9_ecl,
    read_fact_shap_decisions, read_feature_retail_snapshots, read_feature_corporate_snapshots,
    read_client_snapshots, NoSuccessfulRunError,
)


def _extract_client_id(question: str) -> str | None:
    """Extrait un client_id depuis la question."""
    patterns = [
        r'\b(R\d{7})\b',           # R0000001
        r'\b(C\d{7})\b',           # C0000001
        r'\b(CLI\d+)\b',           # CLI001234
        r'\b(CORP\w+)\b',          # CORP000234
        r'client[_\s#]?(\w+)',     # client X
        r'compte[_\s#]?(\w+)',     # compte X
        r'id[_:\s]+(\w+)',         # id: X
    ]
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


class CaseEngine:
    """Analyse un dossier client complet en agrégeant toutes les sources."""

    def __init__(self, llm_provider):
        self.llm = llm_provider

    def run(self, question: str, conversation_history: str = "") -> Dict:
        """Analyse le dossier d'un client spécifique."""
        client_id = _extract_client_id(question)

        if not client_id:
            # Essayer depuis l'historique de conversation
            if conversation_history:
                client_id = _extract_client_id(conversation_history)

        if not client_id:
            return {
                "answer":  "Veuillez préciser un identifiant client (ex: R0000001, CLI001234).",
                "sources": [],
                "engine":  "case",
            }

        # Collecter toutes les sources disponibles
        dossier = self._build_dossier(client_id)

        if not dossier:
            return {
                "answer":  f"Aucune donnée trouvée pour le client {client_id}.",
                "sources": [],
                "engine":  "case",
            }

        context = self._format_dossier(dossier, client_id)

        prompt = (
            f"Tu es un analyste crédit bancaire UEMOA.\n"
            f"Analyse le dossier du client {client_id} et réponds à la question.\n"
            f"Utilise UNIQUEMENT les informations du dossier ci-dessous.\n"
            f"Structure ta réponse : Décision → Raisons principales → Facteurs de risque → Recommandations.\n\n"
            f"DOSSIER CLIENT {client_id} :\n{context}\n\n"
            f"QUESTION : {question}\n\n"
            f"Analyse :"
        )
        response = self.llm.generate(prompt)

        return {
            "answer":    response.content,
            "client_id": client_id,
            "dossier":   dossier,
            "sources":   [{"source": k, "page": "interne"} for k in dossier.keys()],
            "engine":    "case",
        }

    def _build_dossier(self, client_id: str) -> Dict:
        """Agrège toutes les sources PostgreSQL disponibles pour un client."""
        dossier = {}

        with managed_connection() as conn:
            # 1. Decision Record (Phase 8)
            try:
                client_dec = read_fact_decisions(conn, account_id=client_id)
            except NoSuccessfulRunError:
                client_dec = pd.DataFrame()
            if not client_dec.empty:
                row = client_dec.iloc[-1]
                dossier["decision"] = {
                    "decision":     row.get("decision", "N/A"),
                    "decision_label": row.get("decision_label", "N/A"),
                    "pd_used":      round(float(row.get("pd_used") or 0), 4),
                    "raroc":        round(float(row.get("raroc") or 0), 4),
                    "ecl_xof":      float(row.get("ecl_xof") or 0),
                    "rule":         row.get("rule_triggered", "") or "",
                    "conditions":   row.get("conditions") or [],
                }

            # 2. ECL / IFRS 9 Stage (Phase 5)
            try:
                client_ecl = read_fact_ifrs9_ecl(conn, account_id=client_id)
            except NoSuccessfulRunError:
                client_ecl = pd.DataFrame()
            if not client_ecl.empty:
                row = client_ecl.iloc[-1]
                dossier["ifrs9"] = {
                    "stage":    int(row.get("stage") or 1),
                    "ecl_xof":  float(row.get("ecl_xof") or 0),
                    "pd_cal":   round(float(row.get("pd_used") or 0), 4),
                    "lgd":      round(float(row.get("lgd") or 0), 4),
                    "ead_xof":  float(row.get("ead_xof") or 0),
                }

            # 3. SHAP par compte, format long (Phase 4)
            try:
                client_shap = read_fact_shap_decisions(conn, account_id=client_id)
            except NoSuccessfulRunError:
                client_shap = pd.DataFrame()
            if not client_shap.empty:
                top5 = client_shap.head(5)
                dossier["shap"] = {
                    "top_factors": [
                        {"feature": r["feature_name"], "shap": round(float(r["shap_value"]), 4)}
                        for _, r in top5.iterrows()
                    ]
                }

            # 4. Snapshots de scoring (Phase 9)
            try:
                snaps = read_client_snapshots(conn, client_id)
            except NoSuccessfulRunError:
                snaps = pd.DataFrame()
            if not snaps.empty:
                latest = snaps.iloc[-1]
                dossier["snapshot"] = {
                    "snapshot_id":     str(latest.get("snapshot_id", ""))[:8],
                    "snapshot_date":   str(latest.get("created_at", ""))[:10],
                    "feature_version": latest.get("feature_version", "") or "",
                    "n_snapshots":     len(snaps),
                    "overall_confidence": float(latest.get("overall_confidence") or 1.0),
                    "source_documents": latest.get("source_documents") or [],
                }

            # 5. Feature Store (données comportementales, Phase 2c)
            for reader, segment in [(read_feature_retail_snapshots, "RETAIL"),
                                     (read_feature_corporate_snapshots, "CORPORATE")]:
                try:
                    fs_df = reader(conn)
                except NoSuccessfulRunError:
                    continue
                client_fs = fs_df[fs_df["account_id"] == client_id]
                if not client_fs.empty:
                    row = client_fs.sort_values("snapshot_age", ascending=False).iloc[0]
                    dossier["features"] = {
                        "segment":          segment,
                        "dti":              round(float(row.get("dti", 0)), 3),
                        "dpd_worst_state":  int(row.get("dpd_worst_state", 0)) if segment == "RETAIL" else 0,
                        "pct_months_late":  round(float(row.get("pct_months_late", 0) or 0), 3),
                        "ratio_couverture": round(float(row.get("ratio_couverture", 0)), 3),
                        "revenu_mensuel_xof": float(row.get("revenu_mensuel_xof", 0) or 0),
                        "credit_amount_xof":  float(row.get("credit_amount_xof", 0)),
                    }
                    break

        # 6. HITL reviews (JSONL — journal d'audit, hors périmètre Postgres)
        review_path = LOGS / "human_reviews.jsonl"
        if review_path.exists():
            reviews = []
            with open(review_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        if d.get("client_id") == client_id:
                            reviews.append({
                                "action":    d.get("action", ""),
                                "reviewer":  d.get("reviewer", d.get("analyst", "")),
                                "timestamp": d.get("timestamp", "")[:19],
                                "reason":    d.get("reason", ""),
                            })
                    except Exception:
                        pass
            if reviews:
                dossier["hitl_reviews"] = reviews

        return dossier

    @staticmethod
    def _format_dossier(dossier: Dict, client_id: str) -> str:
        """Formate le dossier en texte structuré."""
        lines = [f"=== DOSSIER CLIENT {client_id} ===\n"]

        if "decision" in dossier:
            d = dossier["decision"]
            lines.append(f"DÉCISION CRÉDIT : {d.get('decision_label', d.get('decision', 'N/A'))}")
            lines.append(f"  PD : {d.get('pd_used', 0):.2%}")
            lines.append(f"  RAROC : {d.get('raroc', 0):.2%}")
            lines.append(f"  ECL : {d.get('ecl_xof', 0)/1e3:.1f}k XOF")
            if d.get("conditions"):
                lines.append(f"  Conditions : {', '.join(d['conditions'])}")
            lines.append("")

        if "ifrs9" in dossier:
            i = dossier["ifrs9"]
            lines.append(f"IFRS 9 : Stage {i.get('stage', '?')}")
            lines.append(f"  ECL : {i.get('ecl_xof', 0)/1e3:.1f}k XOF")
            lines.append(f"  LGD : {i.get('lgd', 0):.1%}")
            lines.append("")

        if "features" in dossier:
            f = dossier["features"]
            lines.append(f"PROFIL RISQUE ({f.get('segment', '')}) :")
            lines.append(f"  DTI : {f.get('dti', 0):.1%}")
            lines.append(f"  DPD worst : {f.get('dpd_worst_state', 0)} jours")
            lines.append(f"  % mois en retard : {f.get('pct_months_late', 0):.1%}")
            lines.append(f"  Ratio couverture : {f.get('ratio_couverture', 0):.2f}")
            rev = f.get("revenu_mensuel_xof", 0)
            if rev:
                lines.append(f"  Revenu mensuel : {rev/1e3:.0f}k XOF")
            lines.append("")

        if "shap" in dossier:
            lines.append("FACTEURS SHAP (contribution au risque) :")
            for factor in dossier["shap"].get("top_factors", []):
                sign = "▲" if factor["shap"] > 0 else "▼"
                lines.append(f"  {sign} {factor['feature']} : {factor['shap']:+.4f}")
            lines.append("")

        if "snapshot" in dossier:
            s = dossier["snapshot"]
            lines.append(f"SNAPSHOTS : {s.get('n_snapshots', 0)} version(s)")
            lines.append(f"  Dernière mise à jour : {s.get('snapshot_date', 'N/A')}")
            lines.append(f"  Confiance données : {s.get('overall_confidence', 1.0):.0%}")
            lines.append("")

        if "hitl_reviews" in dossier:
            lines.append("REVUES HUMAINES :")
            for r in dossier["hitl_reviews"]:
                lines.append(f"  [{r.get('timestamp', '')}] {r.get('reviewer', '')} → {r.get('action', '')}")
                lines.append(f"  Raison : {r.get('reason', '')}")
            lines.append("")

        return "\n".join(lines)
