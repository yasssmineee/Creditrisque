import os
import faiss
import pickle
from .config import FAISS_INDEX_PATH, METADATA_PATH

def save_faiss_and_metadata(index, docs, embeddings):
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump({"docs": docs, "embeddings_shape": embeddings.shape}, f)
    print("Index FAISS et metadata sauvegardés.")