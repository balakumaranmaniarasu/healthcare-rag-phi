"""End-to-end pipeline: ingest -> mask -> quality checks -> chunk/embed/store -> evaluate.

Logs record counts at each stage and writes eval/pipeline_run.json with the stage counts.
Exits with a non-zero code if a quality check fails.

Run:  python -m src.pipeline [--k 3]
"""
import argparse
import json
import sys

from src.common import EVAL_DIR, INGESTED_FILE, get_logger, read_jsonl, rel, utc_now
from src.embed import embed_and_store
from src.evaluate import evaluate
from src.ingest import ingest
from src.mask import find_phi, mask

log = get_logger("pipeline")


def quality_checks(masked_docs, ingested_docs):
    """Checks: no empty text, unique doc ids, no leftover PHI patterns or original identifier values,
    and original (unshifted) dates no longer present."""
    problems = []
    ids = [d["doc_id"] for d in masked_docs]
    if len(ids) != len(set(ids)):
        problems.append("duplicate doc_id in masked output")
    known = set()
    original_dates = {}
    for d in ingested_docs:
        p = d.get("patient") or {}
        vals = list(p.get("names") or []) + [p.get("mrn"), p.get("phone"), p.get("email"), p.get("address")]
        known.update(v for v in vals if v)
        if d.get("document_date"):
            original_dates.setdefault(d["doc_id"], d["document_date"])
    for d in masked_docs:
        if not d.get("text", "").strip():
            problems.append(f"{d['doc_id']}: empty text")
        hits = find_phi(d["text"] + " " + (d.get("document_date") or ""), known)
        if hits:
            problems.append(f"{d['doc_id']}: leftover PHI {hits}")
        od = original_dates.get(d["doc_id"])
        if od and d.get("document_date") == od:
            problems.append(f"{d['doc_id']}: document_date was not shifted")
    return problems


def run(k: int = 3):
    started = utc_now()
    counts = {}
    ingested, stats = ingest()
    counts["ingest"] = stats
    masked = mask()
    counts["mask"] = {"masked": len(masked)}

    problems = quality_checks(masked, read_jsonl(INGESTED_FILE))
    counts["quality_checks"] = {"checked": len(masked), "problems": len(problems)}
    if problems:
        for p in problems:
            log.error("quality check failed: %s", p)
        raise SystemExit(1)
    log.info("quality checks passed: %d documents, no empty text, no leftover PHI patterns", len(masked))

    counts["embed_store"] = embed_and_store()
    ev = evaluate(k)
    counts["evaluate"] = {"k": k, "questions": ev["questions"], "hits": ev["hits"], "hit_rate_at_k": ev["hit_rate_at_k"]}

    summary = {"started_utc": started, "finished_utc": utc_now(), "stage_counts": counts}
    (EVAL_DIR / "pipeline_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("pipeline complete: %s -> %s", json.dumps(counts), rel(EVAL_DIR / "pipeline_run.json"))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    run(ap.parse_args().k)
    sys.exit(0)
