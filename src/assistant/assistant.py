"""
assistant.py — AI Risk Assistant (Orchestrateur principal)
===========================================================

Point d'entrée unique pour toutes les questions.

Flux :
  Question
      ↓
  ConversationMemory.enrich()   ← résolution des références
      ↓
  QueryRouter.route()           ← classification
      ↓
  Engine sélectionné            ← RAG / Data / Case / Explain / Hybrid
      ↓
  AssistantEvaluator            ← auto-évaluation de la réponse
      ↓
  AuditTrail                    ← log de l'interaction
      ↓
  AssistantResponse
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
LOGS = ROOT / "logs"


@dataclass
class AssistantResponse:
    """Réponse complète avec sources, confiance et audit."""
    question:      str
    answer:        str
    route:         str
    route_confidence: float
    sources:       List[Dict]
    engine_used:   str
    coverage_score: float
    overall_score: float
    data:          dict = field(default_factory=dict)
    timestamp:     str  = field(default_factory=lambda: datetime.now().isoformat())
    session_id:    str  = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AssistantAudit:
    """Audit trail de chaque interaction."""
    user_question: str
    route:         str
    sources_used:  List[str]
    models_used:   List[str]
    answer:        str
    timestamp:     str
    confidence:    float
    session_id:    str


class AIRiskAssistant:
    """Assistant bancaire IA — outil d'aide à la décision.

    Usage :
        assistant = AIRiskAssistant.build()
        response  = assistant.ask("Quel est l'ECL total du portefeuille ?")
        print(response.answer)

    Note :
        L'assistant est un outil d'aide à la décision.
        Il ne prend JAMAIS de décision de crédit.
        Le Decision Engine Phase 8 reste l'unique autorité décisionnelle.
    """

    DISCLAIMER = (
        "⚠️  Cet assistant est un outil d'aide à la décision. "
        "Il ne remplace pas le Decision Engine Phase 8 "
        "ni le jugement de l'analyste crédit."
    )

    def __init__(
        self,
        rag_engine,
        data_engine,
        case_engine,
        explain_engine,
        router,
        memory,
        evaluator,
        llm_provider,
    ):
        self.rag     = rag_engine
        self.data    = data_engine
        self.case    = case_engine
        self.explain = explain_engine
        self.router  = router
        self.memory  = memory
        self.eval    = evaluator
        self.llm     = llm_provider
        self._audit_path = LOGS / "assistant_audit.jsonl"
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def build(
        cls,
        knowledge_dir: str | Path | None = None,
        groq_api_key: str | None = None,
        anthropic_api_key: str | None = None,
    ) -> "AIRiskAssistant":
        """Factory method — construit l'assistant complet.

        Charge ou construit la Knowledge Base, initialise tous les engines.
        """
        import os
        from assistant.llm.api_provider import get_best_provider
        from assistant.knowledge.loader import load_all_documents
        from assistant.knowledge.vector_store import VectorStore
        from assistant.engines.rag_engine import RAGEngine
        from assistant.engines.data_engine import DataEngine
        from assistant.engines.case_engine import CaseEngine
        from assistant.engines.explain_engine import ExplainEngine
        from assistant.router import QueryRouter
        from assistant.memory.conversation_memory import ConversationMemory
        from assistant.evaluation.llm_judge import AssistantEvaluator

        # LLM Provider
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        llm = get_best_provider()
        print(f"  LLM Provider : {llm.name}")

        # Knowledge Base
        vs = VectorStore()
        if not vs.load():
            kd   = Path(knowledge_dir) if knowledge_dir else ROOT / "data" / "knowledge"
            docs = load_all_documents(kd)
            if docs:
                vs.build(docs)
                vs.save()
            else:
                print("  ⚠️  Knowledge Base vide — RAG en mode dégradé")

        # Engines
        rag     = RAGEngine(vs, llm)
        data    = DataEngine(llm)
        case    = CaseEngine(llm)
        explain = ExplainEngine(llm)
        router  = QueryRouter(vs)
        memory  = ConversationMemory(max_turns=5)
        evaluator = AssistantEvaluator(vs, llm, use_llm_judge=True)

        return cls(rag, data, case, explain, router, memory, evaluator, llm)

    def ask(self, question: str) -> AssistantResponse:
        """Pose une question à l'assistant.

        Flux complet : Router → Engine → Evaluation → Audit → Réponse.
        """
        # Enrichir la question avec le contexte de la conversation
        enriched_q = self._enrich_question(question)

        # Router — si question courte et ambigue, heriter de la categorie precedente
        route = self.router.route(enriched_q)
        if len(question.split()) <= 6 and route.confidence < 0.70:
            last_cat = self.memory.get_last_category()
            if last_cat and last_cat in ("PORTFOLIO", "CASE", "EXPLAIN"):
                from assistant.router import QueryRoute
                route = QueryRoute(
                    category   = last_cat,
                    confidence = 0.75,
                    reasoning  = f"Question courte — heritage categorie {last_cat}",
                )
        history_text = self.memory.get_history_text()

        # Dispatcher vers le bon engine
        engine_result = self._dispatch(enriched_q, route.category, history_text)
        answer   = engine_result.get("answer", "")
        context  = engine_result.get("context", "")
        sources  = engine_result.get("sources", [])

        # Évaluation automatique
        eval_result = self.eval.evaluate(
            question = question,
            context  = context,
            answer   = answer,
            route    = route.category,
        )

        # Mémoire
        self.memory.add(question, answer, route.category)

        # Audit
        self._audit(question, route, sources, answer, eval_result.overall_score())

        return AssistantResponse(
            question         = question,
            answer           = answer,
            route            = route.category,
            route_confidence = route.confidence,
            sources          = sources,
            engine_used      = engine_result.get("engine", "unknown"),
            coverage_score   = eval_result.auto_metrics.coverage_score,
            overall_score    = eval_result.overall_score(),
            data             = engine_result.get("data", {}),
            session_id       = self.memory.session_id,
        )

    def _enrich_question(self, question: str) -> str:
        """Résout les références pronominales grâce à la mémoire."""
        q = question.lower()
        vague_refs = ["ce client", "cet emprunteur", "ce dossier", "son raroc", "sa pd",
                      "il ", "elle ", "son ", "sa ", "ses "]
        has_vague  = any(ref in q for ref in vague_refs)

        if has_vague:
            last_id = self.memory.get_last_client_id()
            if last_id:
                return f"{question} (client {last_id})"

        return question

    def _dispatch(self, question: str, category: str, history: str) -> Dict:
        """Dispatche vers le bon engine selon la catégorie."""
        if category == "REGULATORY":
            return self.rag.run(question, history)

        elif category == "PORTFOLIO":
            return self.data.run(question, history)

        elif category == "CASE":
            return self.case.run(question, history)

        elif category == "EXPLAIN":
            return self.explain.run(question, history)

        elif category == "HYBRID":
            # Combiner RAG + Data
            rag_res  = self.rag.run(question, history)
            data_res = self.data.run(question, history)
            combined = (
                f"=== Réglementation ===\n{rag_res['answer']}\n\n"
                f"=== Données portefeuille ===\n{data_res['answer']}"
            )
            prompt = (
                f"Tu es un expert bancaire UEMOA. Synthétise ces deux sources "
                f"pour répondre à la question de manière cohérente.\n\n"
                f"RÉGLEMENTAIRE :\n{rag_res['answer'][:1500]}\n\n"
                f"DONNÉES PORTEFEUILLE :\n{data_res['answer'][:1500]}\n\n"
                f"QUESTION : {question}\n\nSynthèse :"
            )
            synthesis = self.llm.generate(prompt)
            return {
                "answer":  synthesis.content,
                "context": combined,
                "sources": rag_res.get("sources", []) + data_res.get("sources", []),
                "engine":  "hybrid",
            }

        # Fallback
        return self.data.run(question, history)

    def _audit(
        self, question: str, route, sources: List[Dict],
        answer: str, confidence: float
    ) -> None:
        """Enregistre l'interaction dans l'audit trail."""
        record = {
            "user_question": question,
            "route":         route.category,
            "route_confidence": route.confidence,
            "sources_used":  [s.get("source", "") for s in sources],
            "models_used":   [self.llm.name],
            "answer":        answer[:500],
            "timestamp":     datetime.now().isoformat(),
            "confidence":    confidence,
            "session_id":    self.memory.session_id,
        }
        with open(self._audit_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        # AuditTrail central Phase 1-9
        try:
            import sys
            sys.path.insert(0, str(ROOT / "src"))
            from governance import AuditTrail, EventType
            audit = AuditTrail(LOGS / "audit_trail.jsonl")
            audit.log(
                "user:analyst", EventType.DATA_ACCESS,
                "assistant.assistant",
                {"question": question[:200], "route": route.category,
                 "confidence": confidence}
            )
        except Exception:
            pass