"""Stage 5: retrieval evaluation. Hit rate at k = share of questions where at least one
expected doc_id appears among the top-k retrieved chunks.

Run:  python -m src.evaluate --k 3
"""
import argparse
import json

from src.common import EVAL_DIR, get_logger, rel
from src.search import search

log = get_logger("evaluate")


def evaluate(k: int = 3, questions_file=EVAL_DIR / "questions.json", results_file=EVAL_DIR / "results.json"):
    questions = json.loads(questions_file.read_text(encoding="utf-8"))
    rows, hits = [], 0
    for q in questions:
        retrieved = [h["doc_id"] for h in search(q["question"], k)]
        hit = any(d in retrieved for d in q["expected_doc_ids"])
        hits += hit
        rows.append({"id": q["id"], "question": q["question"], "expected_doc_ids": q["expected_doc_ids"],
                     "retrieved_doc_ids": retrieved, "hit": hit})
    rate = hits / len(questions) if questions else 0.0
    result = {"k": k, "questions": len(questions), "hits": hits, "hit_rate_at_k": round(rate, 4), "details": rows}
    results_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for r in rows:
        if not r["hit"]:
            log.info("miss %s: expected %s, got %s | %s", r["id"], r["expected_doc_ids"], r["retrieved_doc_ids"], r["question"])
    log.info("evaluate: questions=%d hits=%d hit_rate@%d=%.4f -> %s", len(questions), hits, k, rate, rel(results_file))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    res = evaluate(a.k)
    print(f"hit_rate@{a.k} = {res['hit_rate_at_k']} ({res['hits']}/{res['questions']})")
