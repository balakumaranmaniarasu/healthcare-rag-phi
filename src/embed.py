"""Stage 3: chunk masked documents, embed with sentence-transformers (all-MiniLM-L6-v2), store in Chroma.

Only MASKED text is embedded and stored. Metadata kept per chunk: doc_id, doc_type,
title, document_date (already shifted), source_file, load_timestamp, chunk_index.

Run:  python -m src.embed
"""
import sys

from src.common import (CHROMA_DIR, CHUNKS_FILE, COLLECTION_NAME, EMBED_MODEL, MASKED_FILE,
                        get_logger, read_jsonl, rel, write_jsonl)

log = get_logger("embed")

_model = None


def get_model():
    """Load the embedding model once. First run downloads it from Hugging Face (needs internet)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def chunk_words(text: str, size: int = 220, overlap: int = 40):
    """Split text into chunks of about 'size' words with 'overlap' words of overlap.
    Target range is 200 to 400 words; the starter notes are short, so most become one chunk."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def build_chunks(docs, size: int = 220, overlap: int = 40):
    rows = []
    for d in docs:
        for i, c in enumerate(chunk_words(d["text"], size, overlap)):
            rows.append({
                "chunk_id": f"{d['doc_id']}::chunk{i}",
                "text": c,
                "metadata": {
                    "doc_id": d["doc_id"],
                    "doc_type": d["doc_type"],
                    "title": d.get("title") or "",
                    "document_date": d.get("document_date") or "",
                    "source_file": d["source_file"],
                    "load_timestamp": d["load_timestamp"],
                    "chunk_index": i,
                },
            })
    return rows


def get_collection(reset: bool = False):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def embed_and_store(in_file=MASKED_FILE, chunks_file=CHUNKS_FILE):
    docs = read_jsonl(in_file)
    chunks = build_chunks(docs)
    write_jsonl(chunks_file, chunks)
    log.info("chunk: documents=%d chunks=%d -> %s", len(docs), len(chunks), rel(chunks_file))
    model = get_model()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    col = get_collection(reset=True)
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=[v.tolist() for v in vectors],
        metadatas=[c["metadata"] for c in chunks],
    )
    log.info("store: collection=%s vectors=%d dim=%d -> %s", COLLECTION_NAME, col.count(), len(vectors[0]), rel(CHROMA_DIR))
    return {"documents": len(docs), "chunks": len(chunks), "stored": col.count()}


if __name__ == "__main__":
    embed_and_store()
    sys.exit(0)
