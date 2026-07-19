"""
evaluation/llm_judge.py — Evaluation Layer
============================================

Deux niveaux d'évaluation :

1. Métriques automatiques (sans LLM, depuis le projet RAG existant) :
   - Semantic fidelity (cosinus answer vs context)
   - Coverage score (answer ancrée dans le contexte ?)
   - Hierarchical similarity (phrase par phrase)

2. LLM-as-a-Judge :
   - Correctness (réponse correcte ?)
   - Faithfulness (basée sur les sources ?)
   - Hallucination (invente-t-elle des infos ?)
   - Business relevance (pertinente pour un analyste risque ?)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict

ROOT = Path(__file__).resolve().parent.parent.parent.parent
LOGS = ROOT / "logs"


@dataclass
class AutoMetrics:
    """Métriques automatiques (depuis evaluation.py du projet RAG)."""
    fidelity_score:     float
    coverage_score:     float
    hierarchical_score: float


@dataclass
class JudgeMetrics:
    """Scores LLM-as-a-Judge."""
    correctness:        float   # 0-1
    faithfulness:       float   # 0-1
    hallucination:      float   # 0-1 (plus bas = mieux)
    business_relevance: float   # 0-1
    reasoning:          str     # justification du juge


@dataclass
class EvaluationResult:
    """Résultat complet d'évaluation."""
    question:     str
    answer:       str
    route:        str
    auto_metrics: AutoMetrics
    judge_metrics: JudgeMetrics | None
    timestamp:    str = field(default_factory=lambda: datetime.now().isoformat())

    def overall_score(self) -> float:
        """Score global combiné."""
        base = (self.auto_metrics.fidelity_score
                + self.auto_metrics.coverage_score
                + self.auto_metrics.hierarchical_score) / 3
        if self.judge_metrics:
            judge = (self.judge_metrics.correctness
                     + self.judge_metrics.faithfulness
                     + self.judge_metrics.business_relevance
                     - self.judge_metrics.hallucination) / 3
            return round((base + judge) / 2, 3)
        return round(base, 3)

    def to_dict(self) -> dict:
        return asdict(self)


class AutoEvaluator:
    """Métriques automatiques — adapté de evaluation.py du projet RAG."""

    def __init__(self, vector_store=None):
        self.vs = vector_store

    def evaluate(self, question: str, context: str, answer: str) -> AutoMetrics:
        """Calcule les 3 métriques automatiques."""
        fidelity      = self._cosine_sim(answer, context)
        coverage      = self._semantic_coverage(context, answer)
        hierarchical  = self._hierarchical_sim(context, answer)
        return AutoMetrics(
            fidelity_score     = round(fidelity, 3),
            coverage_score     = round(coverage, 3),
            hierarchical_score = round(hierarchical, 3),
        )

    def _encode(self, texts: List[str]):
        if self.vs is not None:
            return self.vs._encode(texts)
        # Fallback sans embeddings : overlap lexical
        return None

    def _cosine_sim(self, text1: str, text2: str) -> float:
        embs = self._encode([text1, text2])
        if embs is None:
            return self._lexical_overlap(text1, text2)
        from sklearn.metrics.pairwise import cosine_similarity
        return float(cosine_similarity(embs[:1], embs[1:])[0][0])

    def _semantic_coverage(self, context: str, answer: str) -> float:
        embs = self._encode([context[:3000], answer])
        if embs is None:
            return self._lexical_overlap(context, answer)
        from sklearn.metrics.pairwise import cosine_similarity
        return float(cosine_similarity(embs[:1], embs[1:])[0][0])

    def _hierarchical_sim(self, context: str, answer: str) -> float:
        """Similarité phrase par phrase (depuis evaluation.py RAG)."""
        try:
            import re
            import numpy as np
            from sklearn.metrics.pairwise import cosine_similarity

            ctx_sents = [s.strip() for s in re.split(r'[.!?]', context) if len(s.strip()) > 20]
            ans_sents = [s.strip() for s in re.split(r'[.!?]', answer)  if len(s.strip()) > 20]
            if not ctx_sents or not ans_sents:
                return 0.0

            ctx_embs = self._encode(ctx_sents[:20])
            ans_embs = self._encode(ans_sents[:10])
            if ctx_embs is None or ans_embs is None:
                return self._lexical_overlap(context, answer)

            sim_matrix = cosine_similarity(ans_embs, ctx_embs)
            return round(float(np.mean(np.max(sim_matrix, axis=1))), 3)
        except Exception:
            return 0.0

    @staticmethod
    def _lexical_overlap(text1: str, text2: str) -> float:
        w1 = set(text1.lower().split())
        w2 = set(text2.lower().split())
        if not w2:
            return 0.0
        return len(w1 & w2) / len(w2)


class LLMJudge:
    """LLM-as-a-Judge — évalue la qualité des réponses."""

    JUDGE_PROMPT = """Tu es un expert en risque de crédit bancaire.
Évalue la réponse suivante selon 4 critères (score de 0 à 1) :

1. Correctness (0-1) : La réponse est-elle correcte et précise ?
2. Faithfulness (0-1) : La réponse est-elle basée sur les sources fournies ?
3. Hallucination (0-1) : La réponse contient-elle des informations inventées ? (0=pas d'hallucination, 1=beaucoup)
4. Business_relevance (0-1) : La réponse est-elle utile pour un analyste risque bancaire ?

QUESTION : {question}

CONTEXTE/SOURCES : {context}

RÉPONSE À ÉVALUER : {answer}

Réponds UNIQUEMENT en JSON valide :
{{"correctness": 0.X, "faithfulness": 0.X, "hallucination": 0.X, "business_relevance": 0.X, "reasoning": "..."}}"""

    def __init__(self, llm_provider):
        self.llm = llm_provider

    def judge(self, question: str, context: str, answer: str) -> JudgeMetrics:
        """Évalue une réponse avec le LLM."""
        prompt   = self.JUDGE_PROMPT.format(
            question = question[:500],
            context  = context[:2000],
            answer   = answer[:1000],
        )
        response = self.llm.generate(prompt, temperature=0.0)

        try:
            import re
            # Extraire le JSON de la réponse
            match = re.search(r'\{[^{}]+\}', response.content, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return JudgeMetrics(
                    correctness        = float(data.get("correctness", 0.5)),
                    faithfulness       = float(data.get("faithfulness", 0.5)),
                    hallucination      = float(data.get("hallucination", 0.5)),
                    business_relevance = float(data.get("business_relevance", 0.5)),
                    reasoning          = data.get("reasoning", ""),
                )
        except Exception:
            pass

        # Fallback si JSON invalide
        return JudgeMetrics(0.5, 0.5, 0.5, 0.5, "Parsing JSON échoué")


class AssistantEvaluator:
    """Orchestrateur d'évaluation — Auto + LLM Judge."""

    def __init__(self, vector_store=None, llm_provider=None, use_llm_judge: bool = True):
        self.auto_eval  = AutoEvaluator(vector_store)
        self.llm_judge  = LLMJudge(llm_provider) if (use_llm_judge and llm_provider) else None
        self._log_path  = LOGS / "evaluation_results.jsonl"
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        question: str,
        context:  str,
        answer:   str,
        route:    str = "",
    ) -> EvaluationResult:
        """Évalue une réponse complète."""
        auto   = self.auto_eval.evaluate(question, context, answer)
        judge  = self.llm_judge.judge(question, context, answer) if self.llm_judge else None

        result = EvaluationResult(
            question     = question,
            answer       = answer,
            route        = route,
            auto_metrics = auto,
            judge_metrics= judge,
        )
        # Logger
        with open(self._log_path, "a") as f:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False, default=str) + "\n")
        return result

    def batch_evaluate(self, test_questions: List[Dict]) -> List[EvaluationResult]:
        """Évalue un ensemble de questions de test."""
        results = []
        for item in test_questions:
            q   = item.get("question", "")
            ctx = item.get("context", "")
            ans = item.get("expected_answer", "")
            r   = self.evaluate(q, ctx, ans, route=item.get("category", ""))
            results.append(r)
        return results

    def summary(self, results: List[EvaluationResult]) -> Dict:
        """Résumé des métriques sur un ensemble d'évaluations."""
        if not results:
            return {}
        import numpy as np
        return {
            "n_evaluated":          len(results),
            "avg_overall_score":    round(float(np.mean([r.overall_score() for r in results])), 3),
            "avg_fidelity":         round(float(np.mean([r.auto_metrics.fidelity_score for r in results])), 3),
            "avg_coverage":         round(float(np.mean([r.auto_metrics.coverage_score for r in results])), 3),
            "avg_hierarchical":     round(float(np.mean([r.auto_metrics.hierarchical_score for r in results])), 3),
            "avg_hallucination":    round(float(np.mean([r.judge_metrics.hallucination
                                                          for r in results if r.judge_metrics])), 3)
                                    if any(r.judge_metrics for r in results) else None,
        }
