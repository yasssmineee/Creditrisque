"""
knowledge/vector_store.py — Vector Store (FAISS + BM25)
=========================================================

Adapté directement du projet RAG existant (yasssmineee/RAG).
Pipeline identique : all-MiniLM-L6-v2 + FAISS IndexFlatIP + BM25 + reranking cosinus.
"""
from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Dict
import numpy as np

ROOT       = Path(__file__).resolve().parent.parent.parent.parent
INDEX_PATH = ROOT / "data" / "knowledge" / ".faiss_index"
META_PATH  = ROOT / "data" / "knowledge" / ".metadata.pkl"


class VectorStore:
    """FAISS + BM25 — reproduit retrieve_contexts() du projet RAG existant."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._embed     = None
        self.index      = None
        self.docs: List[Dict] = []
        self.bm25       = None
        self._fitted    = False

    def _get_model(self):
        if self._embed is None:
            from sentence_transformers import SentenceTransformer
            import torch
            device      = "cuda" if torch.cuda.is_available() else "cpu"
            self._embed = SentenceTransformer(self.model_name, device=device)
        return self._embed

    def _encode(self, texts: List[str]) -> np.ndarray:
        model = self._get_model()
        try:
            embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        except TypeError:
            embs = model.encode(texts, convert_to_numpy=True)
        return embs.astype("float32")

    def build(self, docs: List[Dict]) -> None:
        if not docs:
            return
        import faiss
        from rank_bm25 import BM25Okapi

        print(f"  Encodage de {len(docs)} chunks avec {self.model_name} ...")
        texts     = [d["content"] for d in docs]
        embs      = self._encode(texts)
        norms     = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        embs_norm = embs / norms

        dim        = embs_norm.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embs_norm)
        self.docs  = docs
        self.bm25  = BM25Okapi([d["content"].split() for d in docs])
        self._fitted = True
        print(f"  FAISS ({dim}d) + BM25 : {len(docs)} chunks indexés ✅")

    def retrieve(self, query: str, top_k: int = 5, faiss_n: int = 50, bm25_n: int = 50) -> List[str]:
        if not self._fitted:
            return ["Knowledge Base non initialisée."]

        from sklearn.metrics.pairwise import cosine_similarity

        q_emb  = self._encode([query])
        q_norm = np.linalg.norm(q_emb)
        if q_norm > 0:
            q_emb = q_emb / q_norm

        candidate_ids: set = set()

        try:
            _, I = self.index.search(q_emb, min(faiss_n, len(self.docs)))
            for idx in I[0]:
                if 0 <= idx < len(self.docs):
                    candidate_ids.add(int(idx))
        except Exception:
            pass

        if self.bm25:
            try:
                scores = self.bm25.get_scores(query.split())
                for i in np.argsort(scores)[-bm25_n:][::-1]:
                    if 0 <= i < len(self.docs):
                        candidate_ids.add(int(i))
            except Exception:
                pass

        if not candidate_ids:
            candidate_ids = set(range(min(top_k, len(self.docs))))

        cids   = list(candidate_ids)
        texts  = [self.docs[i]["content"][:2000] for i in cids]
        c_embs = self._encode(texts).astype("float32")
        sims   = cosine_similarity(q_emb, c_embs)[0]
        order  = np.argsort(sims)[::-1][:top_k]

        contexts = []
        for idx in order:
            doc = self.docs[cids[int(idx)]]
            contexts.append(f"[{doc.get('source','?')} - page {doc.get('page','?')}]\n{doc['content'][:1200]}")
        return contexts

    def save(self) -> None:
        import faiss
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_PATH))
        with open(META_PATH, "wb") as f:
            pickle.dump({"docs": self.docs, "bm25": self.bm25}, f)

    def load(self) -> bool:
        if not INDEX_PATH.exists() or not META_PATH.exists():
            return False
        try:
            import faiss
            self.index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH, "rb") as f:
                meta = pickle.load(f)
            self.docs    = meta["docs"]
            self.bm25    = meta.get("bm25")
            self._fitted = True
            print(f"  Index chargé : {len(self.docs)} chunks")
            return True
        except Exception as e:
            print(f"  Erreur chargement : {e}")
            return False
