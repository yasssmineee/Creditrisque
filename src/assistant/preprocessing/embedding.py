import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from .config import EMBED_MODEL_NAME, EMBED_BATCH, DEVICE

def build_embeddings_and_faiss(docs: List[Dict]):
    """
    Construit les embeddings pour la liste de docs et crée un index FAISS à partir de ces embeddings.

    Retour:
      index, docs, embeddings
    """
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)
    texts = [d["content"] for d in docs]
    n = len(texts)
    embeddings_parts = []

    for start in range(0, n, EMBED_BATCH):
        end = min(n, start + EMBED_BATCH)
        batch_texts = texts[start:end]
        try:
            emb = embed_model.encode(batch_texts, convert_to_numpy=True, device=DEVICE)
        except TypeError:
            # fallback si la version locale de SentenceTransformer n'accepte pas device keyword
            emb = embed_model.encode(batch_texts, convert_to_numpy=True)
        embeddings_parts.append(emb)

    if embeddings_parts:
        embeddings = np.vstack(embeddings_parts).astype("float32")
    else:
        embeddings = np.zeros((0, embed_model.get_sentence_embedding_dimension()), dtype="float32")

    if embeddings.shape[0] == 0:
        # Index vide
        dim = embed_model.get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(dim)
    else:
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

    print("FAISS index créé :", index.ntotal, "vecteurs.")
    return index, docs, embeddings