"""
knowledge/loader.py — Knowledge Base Loader
=============================================

Charge et indexe les documents de la Knowledge Base dans FAISS.
Adapté du pipeline preprocessing/ du projet RAG existant.

Documents supportés :
  - Markdown (.md) — documentation synthétisée
  - PDF (.pdf) — normes officielles (via pdfplumber)
  - TXT (.txt) — glossaires et règles métier

Ingestion incrémentale : skip si le fichier est déjà indexé (hash check).
"""
from __future__ import annotations
import os
import hashlib
import pickle
import json
from pathlib import Path
from typing import List, Dict

ROOT       = Path(__file__).resolve().parent.parent.parent.parent
KNOW_DIR   = ROOT / "data" / "knowledge"
INDEX_PATH = ROOT / "data" / "knowledge" / ".faiss_index"
META_PATH  = ROOT / "data" / "knowledge" / ".metadata.pkl"
HASH_PATH  = ROOT / "data" / "knowledge" / ".file_hashes.json"

CHUNK_SIZE    = 400    # mots par chunk
CHUNK_OVERLAP = 50     # overlap entre chunks


def _file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _load_hashes() -> dict:
    if HASH_PATH.exists():
        return json.loads(HASH_PATH.read_text())
    return {}


def _save_hashes(hashes: dict) -> None:
    HASH_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASH_PATH.write_text(json.dumps(hashes, indent=2))


def _chunk_text(text: str, source: str, page: int = 0) -> List[Dict]:
    """Découpe le texte en chunks avec overlap."""
    words  = text.split()
    chunks = []
    step   = CHUNK_SIZE - CHUNK_OVERLAP
    for i in range(0, len(words), step):
        chunk_words = words[i:i + CHUNK_SIZE]
        if len(chunk_words) < 20:
            continue
        chunks.append({
            "content": " ".join(chunk_words),
            "source":  source,
            "page":    page,
            "chunk_id":f"{source}_{i}",
        })
    return chunks


def load_markdown(path: Path) -> List[Dict]:
    """Charge un fichier Markdown en chunks."""
    text = path.read_text(encoding="utf-8")
    # Séparer par sections (##)
    import re
    sections = re.split(r'\n#{1,3} ', text)
    docs     = []
    for i, section in enumerate(sections):
        if len(section.strip()) < 50:
            continue
        docs.extend(_chunk_text(section, path.name, page=i))
    return docs


def load_text(path: Path) -> List[Dict]:
    """Charge un fichier texte en chunks."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return _chunk_text(text, path.name)


def load_pdf(path: Path) -> List[Dict]:
    """Charge un PDF en chunks via pdfplumber."""
    try:
        import pdfplumber
        docs = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if len(text.strip()) > 50:
                    docs.extend(_chunk_text(text, path.name, page=i+1))
        return docs
    except Exception as e:
        print(f"  ⚠️  PDF {path.name} : {e} — skippé")
        return []


def load_all_documents(knowledge_dir: Path = KNOW_DIR) -> List[Dict]:
    """Charge tous les documents de la Knowledge Base."""
    knowledge_dir = Path(knowledge_dir)
    knowledge_dir.mkdir(parents=True, exist_ok=True)

    docs       = []
    hashes     = _load_hashes()
    new_hashes = dict(hashes)
    loaders    = {".md": load_markdown, ".txt": load_text, ".pdf": load_pdf}

    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.suffix not in loaders:
            continue
        if path.name.startswith("."):
            continue

        fhash = _file_hash(path)
        if hashes.get(str(path)) == fhash:
            continue  # déjà indexé

        print(f"  Indexation : {path.relative_to(knowledge_dir)}")
        loader   = loaders[path.suffix]
        new_docs = loader(path)
        docs.extend(new_docs)
        new_hashes[str(path)] = fhash

    _save_hashes(new_hashes)
    return docs