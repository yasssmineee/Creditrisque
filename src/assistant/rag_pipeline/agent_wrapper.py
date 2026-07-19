import os
from groq import Client
from dotenv import load_dotenv
from .retrieval import build_bm25
from .agent_controller import AgentController

class AgentPipeline:
    """
    Thin wrapper that keeps the same external API (run(question))
    but delegates to AgentController (iterative retrieval + LLM calls).
    """

    def __init__(self, embed_model, index, docs):
        load_dotenv()  # Charger les variables d'environnement

        self.embed_model = embed_model
        self.index = index
        self.docs = docs

        # Build BM25 once (non-invasive)
        try:
            self.bm25, _ = build_bm25(docs)
        except Exception:
            self.bm25 = None

        # Groq client from env
        groq_key = os.getenv("GROQ_API_KEY", None)
        self.groq_client = Client(api_key=groq_key)

        # Lire paramètres depuis .env avec fallback par défaut
        model_name = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
        max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", 2))
        coverage_threshold = float(os.getenv("AGENT_COVERAGE_THRESHOLD", 0.35))
        top_k = int(os.getenv("RETRIEVAL_TOP_K", 5))

        # Instantiate controller with groq client
        self.controller = AgentController(
            embed_model=self.embed_model,
            index=self.index,
            docs=self.docs,
            bm25=self.bm25,
            groq_client=self.groq_client,
            model_name=model_name,
            max_iterations=max_iterations,
            coverage_threshold=coverage_threshold
        )

        # Sauvegarder top_k par défaut pour run()
        self.top_k = top_k

    def run(self, question: str):
        """
        Backwards-compatible: returns dict {answer, contexts}
        Controller returns diagnostics too; we keep the same keys.
        """
        result = self.controller.run(question, session_id="default", top_k=self.top_k)
        # result has keys answer, contexts, diagnostics
        return {
            "answer": result.get("answer", ""),
            "contexts": result.get("contexts", ""),
            "diagnostics": result.get("diagnostics", {})
        }
