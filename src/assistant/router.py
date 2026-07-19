"""
router.py — Intelligent Query Router
=====================================

Router hybride en deux couches :
  Couche 1 : Keywords rapides (50ms) pour les cas évidents
  Couche 2 : Similarité sémantique (embeddings) pour les cas ambigus

Types de questions :
  REGULATORY → RAGEngine (IFRS 9, BCEAO, normes, définitions)
  PORTFOLIO  → DataEngine (ECL, PD, RAROC, Stage, portefeuille)
  CASE       → CaseEngine (dossier client individuel)
  EXPLAIN    → ExplainEngine (pourquoi ce score, SHAP, interprétation)
  HYBRID     → RAG + Data
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class QueryRoute:
    category:   str    # REGULATORY | PORTFOLIO | CASE | EXPLAIN | HYBRID
    confidence: float  # 0.0 à 1.0
    reasoning:  str    # justification du routing


# ── Exemples d'ancrage pour la similarité sémantique ─────────
CATEGORY_EXAMPLES = {
    "REGULATORY": [
        "Quelle est la définition du Stage 2 selon IFRS 9 ?",
        "Quelles sont les exigences de provisionnement BCEAO ?",
        "Comment calculer l'ECL selon la norme IFRS 9 ?",
        "Qu'est-ce que le SICR en IFRS 9 ?",
        "Quelles sont les règles de classification des créances BCEAO ?",
        "Définition du risque de crédit selon IFRS 9",
    ],
    "PORTFOLIO": [
        "Quel est l'ECL total du portefeuille ?",
        "Combien de clients sont en Stage 2 ?",
        "Quel est le RAROC global ?",
        "Quelle est la distribution des décisions crédit ?",
        "Quel segment a la PD la plus élevée ?",
        "Donnez-moi les statistiques du portefeuille",
    ],
    "CASE": [
        "Pourquoi ce client a été rejeté ?",
        "Explique-moi le dossier de R0000001",
        "Quelle est la décision pour CLI001234 ?",
        "Analyse le profil de risque de ce client",
        "Montre-moi l'historique du client C0000025",
    ],
    "EXPLAIN": [
        "Pourquoi ce client a un PD de 18% ?",
        "Quels facteurs augmentent le risque de défaut ?",
        "Comment fonctionne le modèle SHAP ?",
        "Explique-moi pourquoi le RAROC est négatif",
        "Qu'est-ce qui influence le plus la probabilité de défaut ?",
        "Comment interpréter le Z-Score Altman ?",
    ],
    "HYBRID": [
        "Nos provisions IFRS 9 respectent-elles les normes BCEAO ?",
        "Notre portefeuille est-il conforme aux exigences réglementaires ?",
        "Le Stage 2 de ce client est-il justifié selon IFRS 9 ?",
    ],
}

# ── Keywords rapides par catégorie ────────────────────────────
KEYWORDS = {
    "REGULATORY": [
        "ifrs", "bceao", "norme", "réglementation", "circulaire",
        "définition", "paragraphe", "§", "directive", "prudentiel",
        "uemoa", "instruction", "classification réglementaire",
    ],
    "PORTFOLIO": [
        "portefeuille", "portfolio", "ecl total", "stage distribution",
        "combien de clients", "statistiques", "quel est le raroc global",
        "distribution", "performance", "kpi", "indicateur",
    ],
    "CASE": [
        r"\br\d{7}\b", r"\bc\d{7}\b", r"\bcli\d+\b",  # patterns client_id
        "ce client", "ce dossier", "cet emprunteur",
        "pourquoi rejeté", "pourquoi approuvé", "profil de risque de",
        "dossier de", "historique de", "analyse de",
    ],
    "EXPLAIN": [
        "pourquoi pd", "pourquoi raroc", "comment fonctionne",
        "qu'est-ce qui influence", "expliquer", "interpréter",
        "facteurs de risque", "shap", "importance des features",
        "pourquoi ce score", "comment calculer le pd",
    ],
}


class QueryRouter:
    """Router hybride keywords + similarité sémantique."""

    CONFIDENCE_KEYWORD_THRESHOLD = 0.70  # au-dessus → routing direct
    DEFAULT_CATEGORY = "PORTFOLIO"

    def __init__(self, vector_store=None):
        """
        Parameters
        ----------
        vector_store : VectorStore optionnel pour enrichissement sémantique.
                       Si None, utilise uniquement les keywords.
        """
        self.vs             = vector_store
        self._example_embs  = None  # chargé lazily

    def route(self, question: str) -> QueryRoute:
        """Classifie la question et retourne un QueryRoute."""
        # Couche 1 : keywords rapides
        kw_result = self._keyword_route(question)
        if kw_result.confidence >= self.CONFIDENCE_KEYWORD_THRESHOLD:
            return kw_result

        # Couche 2 : similarité sémantique si disponible
        if self.vs is not None and self.vs._fitted:
            sem_result = self._semantic_route(question)
            if sem_result.confidence > kw_result.confidence:
                return sem_result

        # Garder le résultat keywords même si confiance faible
        if kw_result.confidence > 0.3:
            return kw_result

        return QueryRoute(
            category   = self.DEFAULT_CATEGORY,
            confidence = 0.40,
            reasoning  = "Aucun signal clair — défaut vers PORTFOLIO",
        )

    def _keyword_route(self, question: str) -> QueryRoute:
        """Détection par keywords — rapide et déterministe."""
        q      = question.lower()
        scores = {cat: 0.0 for cat in KEYWORDS}

        for category, patterns in KEYWORDS.items():
            for pattern in patterns:
                try:
                    if re.search(pattern, q):
                        scores[category] += 1
                except re.error:
                    if pattern in q:
                        scores[category] += 1

        # Normaliser
        total = sum(scores.values())
        if total == 0:
            return QueryRoute("PORTFOLIO", 0.30, "Aucun keyword détecté")

        best_cat   = max(scores, key=lambda k: scores[k])
        best_score = scores[best_cat]

        # Détecter HYBRID (deux catégories > 0)
        active = [c for c, s in scores.items() if s > 0]
        if len(active) >= 2 and "REGULATORY" in active and "PORTFOLIO" in active:
            return QueryRoute(
                "HYBRID",
                0.75,
                f"Signaux mixtes REGULATORY + PORTFOLIO : {active}",
            )

        confidence = min(0.95, 0.50 + best_score * 0.15)
        return QueryRoute(
            category   = best_cat,
            confidence = confidence,
            reasoning  = f"Keyword match : {best_score:.0f} signal(s) pour {best_cat}",
        )

    def _semantic_route(self, question: str) -> QueryRoute:
        """Routing par similarité sémantique avec les exemples d'ancrage."""
        try:
            import numpy as np
            from sklearn.metrics.pairwise import cosine_similarity

            # Encoder la question
            q_emb = self.vs._encode([question]).astype("float32")

            best_cat  = self.DEFAULT_CATEGORY
            best_sim  = 0.0
            all_sims  = {}

            for category, examples in CATEGORY_EXAMPLES.items():
                ex_embs = self.vs._encode(examples).astype("float32")
                sims    = cosine_similarity(q_emb, ex_embs)[0]
                max_sim = float(np.max(sims))
                all_sims[category] = max_sim
                if max_sim > best_sim:
                    best_sim = max_sim
                    best_cat = category

            return QueryRoute(
                category   = best_cat,
                confidence = round(best_sim, 3),
                reasoning  = f"Similarité sémantique : {best_cat}={best_sim:.3f}",
            )
        except Exception as e:
            return QueryRoute(self.DEFAULT_CATEGORY, 0.30, f"Semantic routing échoué : {e}")
