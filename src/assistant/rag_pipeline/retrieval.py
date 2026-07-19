import os
import torch
import numpy as np
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()

# -------------------------
# construire BM25
# -------------------------
def build_bm25(docs: List[Dict]):
    """
    docs : liste de dicts avec 'content'
    renvoie un objet BM25 et la "corpus_tokens" (liste de token lists)
    """
    corpus_tokens = [d["content"].split() for d in docs]
    bm25 = BM25Okapi(corpus_tokens)
    return bm25, corpus_tokens


# -------------------------
# Retrieval : dual + rerank
# -------------------------
def retrieve_contexts(
    query: str,
    embed_model,
    index,
    docs: List[Dict],
    bm25: Optional[BM25Okapi] = None,
    top_k: int = None,
    faiss_top_n: int = None,
    bm25_top_n: int = None,
) -> List[str]:
    """
    Dual-retriever :
      - récupère faiss_top_n via FAISS
      - récupère bm25_top_n via BM25 (si fourni)
      - fusionne les ids, récupère les textes candidats
      - rerank par similarité cosinus entre query emb et candidats
      - retourne top_k contextes formatés
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    top_k = top_k or int(os.getenv("RETRIEVAL_TOP_K", 5))
    faiss_top_n = faiss_top_n or int(os.getenv("FAISS_TOP_N", 20))
    bm25_top_n = bm25_top_n or int(os.getenv("BM25_TOP_N", 20))

    # 1) Encodage requête
    try:
        q_emb = embed_model.encode([query], convert_to_numpy=True, device=device).astype("float32")
    except TypeError:
        q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")

    candidate_ids = set()

    # 2) FAISS retrieval 
    try:
        D, I = index.search(q_emb, faiss_top_n)
        for idx in I[0]:
            if 0 <= idx < len(docs):
                candidate_ids.add(int(idx))
    except Exception:
        pass

    # 3) BM25 retrieval (si disponible)
    if bm25 is not None:
        try:
            q_tokens = query.split()
            scores = bm25.get_scores(q_tokens)
            if len(scores) > 0:
                top_bm_idx = np.argsort(scores)[-bm25_top_n:][::-1]
                for i in top_bm_idx:
                    if 0 <= i < len(docs):
                        candidate_ids.add(int(i))
        except Exception:
            pass

    # fallback si aucun candidat
    if not candidate_ids:
        fallback_n = min(top_k, len(docs))
        candidate_ids = set(range(fallback_n))

    # 4) Préparer candidats et contenus
    candidate_ids = list(candidate_ids)
    candidate_texts = []
    id_map = []
    for cid in candidate_ids:
        if 0 <= cid < len(docs):
            id_map.append(cid)
            candidate_texts.append(docs[cid].get("content", "")[:2000])

    # 5) Rerank par similarité cosinus
    try:
        cand_embs = embed_model.encode(candidate_texts, convert_to_numpy=True, device=device).astype("float32")
    except TypeError:
        cand_embs = embed_model.encode(candidate_texts, convert_to_numpy=True).astype("float32")

    if cand_embs.shape[0] == 0:
        return []

    sims = cosine_similarity(q_emb, cand_embs)[0]
    order = np.argsort(sims)[::-1]

    # 6) Sélection finale top_k
    final_ids = []
    for idx in order[:top_k]:
        final_ids.append(id_map[int(idx)])

    # 7) Formatage contextes
    contexts = []
    for idx in final_ids:
        if 0 <= idx < len(docs):
            doc = docs[idx]
            content = doc.get("content", "")
            src = doc.get("source", "unknown")
            page = doc.get("page", "unknown")
            contexts.append(f"[{src} - page {page}]\n{content[:1200]}")

    return contexts
