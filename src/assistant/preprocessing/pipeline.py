from .pdf_loader import load_pdfs
from .text_cleaning import remove_repeated_lines
from .chunking import chunk_documents
from .embedding import build_embeddings_and_faiss
from .storage import save_faiss_and_metadata
from .config import PDF_DIR, EMBED_MODEL_NAME, DEVICE, FAISS_INDEX_PATH, METADATA_PATH
from sentence_transformers import SentenceTransformer
import torch
from .hash_storage import detect_new_or_changed_files
import os 
import faiss
import pickle 

def prepare_pipeline_first_run():
    """Pipeline complet : PDF → Nettoyage → Chunking → Embeddings → FAISS."""
    # 1) Liste de tous les fichiers PDF/images
    all_files = sorted([os.path.join(PDF_DIR, f) 
                        for f in os.listdir(PDF_DIR) 
                        if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg"))])

    # 2) Détection des fichiers nouveaux ou modifiés
    files_to_process = detect_new_or_changed_files(all_files)

    if not files_to_process:
        print("Aucun fichier nouveau ou modifié détecté, chargement des docs existants...")
        # Charger FAISS et docs existants
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(METADATA_PATH, "rb") as f:
            meta = pickle.load(f)
        docs = meta["docs"]
        return index, docs, SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)

    # 3) Sinon, pipeline complet pour ces fichiers seulement
    pdf_docs = load_pdfs(PDF_DIR)
    pdf_docs = remove_repeated_lines(pdf_docs)
    split_docs = chunk_documents(pdf_docs)
    index, split_docs, embeddings = build_embeddings_and_faiss(split_docs)
    save_faiss_and_metadata(index, split_docs, embeddings)

    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)
    return index, split_docs, embed_model