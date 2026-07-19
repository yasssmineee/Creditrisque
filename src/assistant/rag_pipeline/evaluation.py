import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
import os
from dotenv import load_dotenv

load_dotenv()
# --- Modèle d'embedding pour évaluation ---
from sentence_transformers import SentenceTransformer

# Charger le modèle depuis .env
model_name = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
EVAL_EMBED_MODEL = SentenceTransformer(model_name)


#  FIDÉLITÉ SÉMANTIQUE : Cosine Similarity globale

def cosine_sim_score(text1: str, text2: str) -> float:
    """Calcule la similarité cosinus globale entre deux textes."""
    emb1 = EVAL_EMBED_MODEL.encode([text1])
    emb2 = EVAL_EMBED_MODEL.encode([text2])
    return float(cosine_similarity(emb1, emb2)[0][0])


#  COUVERTURE SÉMANTIQUE : maintenant basée sur embeddings (plus robuste)

def extract_keywords(text: str, top_n: int = 20):
    """
    Extrait des mots-clés simples (>3 lettres ou chiffres).
    (conserve la fonction si besoin, mais semantic_coverage utilise embeddings)
    """
    words = re.findall(r'\b\w{4,}\b', text.lower())
    nums = re.findall(r'\b\d+(?:\.\d+)?\b', text)
    all_tokens = list(set(words + nums))
    return all_tokens[:top_n]


def semantic_coverage(context_text: str, answer_text: str) -> float:
    """
    VERSION EMBEDDING:
    Mesure la similarité cosinus entre le contexte (tout) et la réponse.
    Valeur entre -1 et 1 ; on renvoie un float (0..1 typiquement).
    """
    try:
        ctx_emb = EVAL_EMBED_MODEL.encode([context_text])
        ans_emb = EVAL_EMBED_MODEL.encode([answer_text])
        sim = cosine_similarity(ctx_emb, ans_emb)[0][0]
        return float(sim)
    except Exception:
        return 0.0


#  HIÉRARCHICAL SIMILARITY : Similarité phrase-par-phrase

def hierarchical_similarity(context_text: str, answer_text: str) -> float:
    """
    Compare la similarité moyenne entre chaque phrase de la réponse
    et la phrase la plus proche dans le contexte.
    Approche fine, utile pour voir si chaque partie de la réponse
    est soutenue par une partie du contexte.
    """
    context_sents = sent_tokenize(context_text)
    answer_sents = sent_tokenize(answer_text)
    if not context_sents or not answer_sents:
        return 0.0

    ctx_emb = EVAL_EMBED_MODEL.encode(context_sents)
    ans_emb = EVAL_EMBED_MODEL.encode(answer_sents)

    sim_matrix = cosine_similarity(ans_emb, ctx_emb)
    # On prend, pour chaque phrase de la réponse, la similarité max avec une phrase du contexte
    max_sim_per_sentence = np.max(sim_matrix, axis=1)
    return round(float(np.mean(max_sim_per_sentence)), 3)


#  ÉVALUATION COMPLÈTE D’UN ÉCHANTILLON RAG

def evaluate_rag_single(question: str, context_text: str, answer: str):
    """
    Évalue une réponse RAG selon trois axes :
    - fidelity_score : similarité sémantique globale
    - coverage_score : couverture sémantique (embedding)
    - hierarchical_score : alignement phrase-par-phrase
    """
    fidelity_score = cosine_sim_score(answer, context_text)
    coverage_score = semantic_coverage(context_text, answer)
    hierarchical_score = hierarchical_similarity(context_text, answer)

    return {
        "fidelity_score": round(fidelity_score, 3),
        "coverage_score": round(coverage_score, 3) if isinstance(coverage_score, float) else coverage_score,
        "hierarchical_score": hierarchical_score
    }