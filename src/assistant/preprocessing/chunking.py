from typing import List, Dict
from .config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    lines = text.split('\n')
    chunks = []
    current_chunk = ""

    for line in lines:
        if len(current_chunk) + len(line) + 1 <= chunk_size:
            current_chunk += line + "\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = line + "\n"

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    if overlap > 0 and len(chunks) > 1:
        overlapped_chunks = []
        for i in range(len(chunks)):
            chunk = chunks[i]
            if i > 0:
                chunk = chunks[i-1][-overlap:] + chunk
            overlapped_chunks.append(chunk)
        chunks = overlapped_chunks

    return chunks

def chunk_documents(docs: List[Dict]) -> List[Dict]:
    split_docs = []
    for doc in docs:
        chunks = chunk_text(doc["content"])
        for idx, chunk in enumerate(chunks):
            split_docs.append({
                "content": chunk,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": idx
            })
    print(f"{len(split_docs)} chunks créés.")
    return split_docs