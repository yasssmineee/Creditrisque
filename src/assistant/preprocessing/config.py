import torch
import os
from dotenv import load_dotenv
load_dotenv()
# === Configuration générale ===
PDF_DIR = os.getenv("PDF_DIR").strip().strip('r').strip('"').strip("'")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH").strip().strip('r').strip('"').strip("'")
METADATA_PATH = os.getenv("METADATA_PATH").strip().strip('r').strip('"').strip("'")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP"))
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME")
EMBED_BATCH = int(os.getenv("EMBED_BATCH"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"