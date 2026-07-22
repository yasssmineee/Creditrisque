"""
engines/rag_engine.py — RAG Engine (adapté du projet RAG existant)
===================================================================

Conserve le cœur agentique du projet RAG :
  - Boucle itérative avec coverage threshold
  - Retrieval hybride FAISS + BM25
  - Score de couverture sémantique auto-évaluatif

Adaptations pour Phase 10 :
  - Groq Client → LLMProvider abstraction
  - Prompt IFRS générique → prompt bancaire UEMOA
  - Sources citées dans chaque réponse
"""
from __future__ import annotations
import os
from typing import List, Dict
from langchain_core.prompts import PromptTemplate

ROOT_PROMPT = """Tu es un expert en risque de crédit bancaire spécialisé dans les normes IFRS 9 et la réglementation BCEAO/UEMOA.

Réponds UNIQUEMENT à partir du CONTEXTE fourni ci-dessous.
Si l'information n'est pas dans le contexte, écris explicitement :
"Information non disponible dans la base documentaire."

Ne jamais inventer ou extrapoler au-delà du contexte.
Cite toujours la source entre crochets [source - page].

CONTEXTE :
{context}

QUESTION : {question}

Réponse (avec sources) :"""


class RAGEngine:
    """Agent RAG itératif — adapté du AgentController du projet RAG.

    Reproduit la logique :
      1. Retrieve top_k chunks
      2. Générer une réponse
      3. Calculer le coverage score
      4. Si coverage < seuil → élargir top_k et relancer
      5. Max iterations
    """

    MAX_ITERATIONS      = int(os.getenv("AGENT_MAX_ITERATIONS", 2))
    COVERAGE_THRESHOLD  = float(os.getenv("AGENT_COVERAGE_THRESHOLD", 0.35))
    TOP_K_INIT          = int(os.getenv("RETRIEVAL_TOP_K", 5))

    def __init__(self, vector_store, llm_provider):
        self.vs   = vector_store
        self.llm  = llm_provider
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=ROOT_PROMPT,
        )

    # Termes de traduction FR→EN pour améliorer le retrieval sur PDFs anglais
    _FR_EN_TERMS = {
        "stage 2":          "stage 2 significant increase credit risk",
        "stage 1":          "stage 1 12-month expected credit loss",
        "stage 3":          "stage 3 credit-impaired",
        "sicr":             "significant increase in credit risk SICR",
        "perte attendue":   "expected credit loss ECL",
        "provisionnement":  "impairment loss allowance provision",
        "défaut":           "default credit-impaired",
        "durée de vie":     "lifetime expected credit loss",
        "dépréciation":     "impairment ECL allowance",
        "ifrs 9":           "IFRS 9 financial instruments impairment",
    }

    def _enrich_query(self, question: str) -> str:
        """Enrichit la requête avec termes anglais pour le retrieval multilingue."""
        q_lower = question.lower()
        extras  = []
        for fr_term, en_term in self._FR_EN_TERMS.items():
            if fr_term in q_lower:
                extras.append(en_term)
        if extras:
            return f"{question} {' '.join(extras)}"
        return question

    def run(self, question: str, conversation_history: str = "") -> Dict:
        """Lance la boucle RAG itérative avec auto-évaluation."""
        top_k         = self.TOP_K_INIT
        context       = ""
        answer        = ""
        iterations    = []
        retrieval_query = self._enrich_query(question)

        for it in range(1, self.MAX_ITERATIONS + 1):
            # 1. Retrieve — utilise la requête enrichie pour le retrieval
            contexts = self.vs.retrieve(retrieval_query, top_k=top_k)
            context  = "\n\n".join(contexts)

            # Enrichir avec l'historique de conversation si présent
            full_question = question
            if conversation_history:
                full_question = f"[Historique: {conversation_history[-500:]}]\n\nQuestion: {question}"

            # 2. Generate
            prompt_text = self.prompt.format(context=context, question=full_question)
            response    = self.llm.generate(prompt_text)
            answer      = response.content

            # 3. Coverage score (depuis evaluation.py du projet RAG)
            coverage = self._compute_coverage(context, answer)

            iterations.append({
                "iteration":   it,
                "top_k":       top_k,
                "n_chunks":    len(contexts),
                "coverage":    round(coverage, 3),
                "answer_preview": answer[:200],
            })

            # 4. Décision : continuer ou arrêter
            if "Information non disponible" in answer or coverage < self.COVERAGE_THRESHOLD:
                if it < self.MAX_ITERATIONS:
                    top_k = min(top_k * 2, 30)
                    continue
            break

        # Extraire les sources citées
        sources = self._extract_sources(context)

        return {
            "answer":     answer,
            "sources":    sources,
            "context":    context,
            "coverage":   iterations[-1]["coverage"] if iterations else 0.0,
            "iterations": iterations,
            "engine":     "rag",
        }

    def _compute_coverage(self, context: str, answer: str) -> float:
        """Score de couverture sémantique — reproduit semantic_coverage() du projet RAG."""
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            model = self.vs._get_model()
            ctx_emb = model.encode([context[:3000]], convert_to_numpy=True)
            ans_emb = model.encode([answer],         convert_to_numpy=True)
            return float(cosine_similarity(ctx_emb, ans_emb)[0][0])
        except Exception:
            # Fallback : overlap lexical simple
            ctx_words = set(context.lower().split())
            ans_words = set(answer.lower().split())
            if not ans_words:
                return 0.0
            return len(ctx_words & ans_words) / len(ans_words)

    @staticmethod
    def _extract_sources(context: str) -> List[Dict]:
        """Extrait les sources citées depuis le contexte formaté."""
        import re
        pattern = r"\[([^\]]+?) - page ([^\]]+?)\]"
        matches = re.findall(pattern, context)
        seen    = set()
        sources = []
        for src, page in matches:
            key = f"{src}:{page}"
            if key not in seen:
                seen.add(key)
                sources.append({"source": src.strip(), "page": page.strip()})
        return sources