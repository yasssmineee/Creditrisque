import os
import time
from typing import List, Dict, Optional
from .retrieval import retrieve_contexts, build_bm25
from .evaluation import semantic_coverage, evaluate_rag_single
from langchain_core.prompts import PromptTemplate
from groq import Client
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()

class AgentController:
    """
    Agent léger itératif.
    Usage:
        ctrl = AgentController(embed_model, index, docs, bm25=bm25, groq_client=client)
        result = ctrl.run(question, session_id="default")
    """

    def __init__(
        self,
        embed_model,
        index,
        docs: List[Dict],
        bm25=None,
        groq_client: Optional[Client] = None,
        model_name: str = None,
        max_iterations: int = None,
        coverage_threshold: float = None,
    ):
        self.embed_model = embed_model
        self.index = index
        self.docs = docs
        self.bm25 = bm25
        self.groq = groq_client

        # Lire depuis .env si paramètre None
        self.model_name = model_name or os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
        self.max_iterations = max_iterations or int(os.getenv("AGENT_MAX_ITERATIONS", 2))
        self.coverage_threshold = coverage_threshold or float(os.getenv("AGENT_COVERAGE_THRESHOLD", 0.35))

        # Simple prompt templates utilisés par le controller
        self.answer_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "Tu es un Spécialiste en normes comptables IFRS.\n"
                "Réponds uniquement à partir du CONTEXTE fourni. Si l'information manque, écris explicitement "
                "'Information non disponible dans les rapports disponibles.'\n\n"
                "CONTEXTE :\n{context}\n\nQUESTION : {question}\n\nRéponse :"
            )
        )

        self.intent_prompt = PromptTemplate(
            input_variables=["question"],
            template=(
                "Classifie la question selon une intention :\n"
                "- financial_analysis\n"
                "- extraction_valeur\n"
                "- résumé\n"
                "- comparaison\n"
                "- recherche_document\n"
                "- question_non_financière\n\n"
                "Question : {question}\nDonne uniquement l'étiquette (ex: financial_analysis)."
            )
        )

    def detect_intent(self, question: str) -> str:
        """
        Minimal intent detection: simple heuristics.
        """
        q = question.lower()
        if any(w in q for w in ["ratio", "percentage", "%", "growth", "increase", "decrease", "trend", "compare"]):
            return "financial_analysis"
        if any(w in q for w in ["how much", "value", "amount", "$", "€", "rm", "rbn", "value of", "vaule"]):
            return "extraction_valeur"
        if any(w in q for w in ["summar", "résumé", "summary", "synthèse", "résumer"]):
            return "résumé"
        if any(w in q for w in ["compare", "versus", "vs", "difference between"]):
            return "comparaison"
        if any(w in q for w in ["where is", "which document", "find", "show me", "which report", "page"]):
            return "recherche_document"
        return "question_non_financière"

    def _call_llm(self, assembled_context: str, question: str) -> str:
        """
        Call Groq client (if provided) using the answer_prompt.
        """
        if not self.groq:
            return "LLM client non configuré."

        try:
            prompt = self.answer_prompt.format(context=assembled_context, question=question)
            response = self.groq.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "Tu es un assistant RAG fiable pour l'analyse financière."},
                    {"role": "user", "content": prompt},
                ],
                temperature=float(os.getenv("LLM_TEMPERATURE", 0.2)),
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Erreur LLM: {e}"

    def run(self, question: str, session_id: str = "default", top_k: int = None) -> Dict:
        """
        Iterative loop with retrieval and LLM call.
        """
        current_top_k = top_k or int(os.getenv("RETRIEVAL_TOP_K", 5))
        assembled_context = ""
        diagnostics = {"intent": self.detect_intent(question), "iterations": 0, "steps": []}

        for it in range(1, self.max_iterations + 1):
            diagnostics["iterations"] = it
            step_info = {"iteration": it, "retrieved_count": 0, "coverage": None}

            contexts = retrieve_contexts(
                question,
                self.embed_model,
                self.index,
                self.docs,
                bm25=self.bm25,
                top_k=current_top_k,
                faiss_top_n=int(os.getenv("FAISS_TOP_N", 50)),
                bm25_top_n=int(os.getenv("BM25_TOP_N", 50)),
            )

            step_info["retrieved_count"] = len(contexts)
            assembled_context = "\n\n".join(contexts)

            answer = self._call_llm(assembled_context, question)

            try:
                cov = semantic_coverage(assembled_context, answer)
            except Exception:
                cov = 0.0
            step_info["coverage"] = cov
            step_info["answer_preview"] = answer[:300]

            diagnostics["steps"].append(step_info)

            if "Information non disponible" in answer or cov < self.coverage_threshold:
                if it == self.max_iterations:
                    return {"answer": answer, "contexts": assembled_context, "diagnostics": diagnostics}
                current_top_k = min(current_top_k * 2, 50)
                continue
            else:
                return {"answer": answer, "contexts": assembled_context, "diagnostics": diagnostics}

        return {"answer": "Aucune réponse satisfaisante après itérations.",
                "contexts": assembled_context,
                "diagnostics": diagnostics}
