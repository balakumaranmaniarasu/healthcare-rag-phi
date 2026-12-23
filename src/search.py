"""Stage 4: semantic search. Returns the top-k masked chunks with their source metadata.

Run:  python -m src.search "which patient had a meniscus tear" --k 3
"""
import argparse

from src.embed import get_collection, get_model


def search(query: str, k: int = 3):
    col = get_collection()
    qvec = get_model().encode([query], normalize_embeddings=True)[0].tolist()
    res = col.query(query_embeddings=[qvec], n_results=min(k, max(col.count(), 1)))
    hits = []
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        hits.append({
            "rank": rank,
            "chunk_id": cid,
            "doc_id": meta.get("doc_id"),
            "doc_type": meta.get("doc_type"),
            "title": meta.get("title"),
            "document_date": meta.get("document_date"),
            "source_file": meta.get("source_file"),
            "score": round(1 - dist, 4),  # cosine similarity
            "text": doc,
        })
    return hits


def format_hits(hits) -> str:
    lines = []
    for h in hits:
        lines.append(f"[{h['rank']}] {h['doc_id']} | {h['doc_type']} | {h['title']} | "
                     f"date {h['document_date']} | score {h['score']} | source {h['source_file']}")
        lines.append("    " + h["text"].replace("\n", " ")[:400])
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Search the masked healthcare documents")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    print(format_hits(search(a.query, a.k)))
