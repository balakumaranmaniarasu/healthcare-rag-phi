"""Shared paths, logging and helpers for the healthcare RAG starter."""
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MASKED_DIR = PROJECT_ROOT / "data" / "masked"
EVAL_DIR = PROJECT_ROOT / "eval"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "healthcare_docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

INGESTED_FILE = MASKED_DIR / "_ingested.jsonl"  # intermediate, still contains PHI (gitignored)
MASKED_FILE = MASKED_DIR / "masked_documents.jsonl"
CHUNKS_FILE = MASKED_DIR / "chunks.jsonl"


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    return logging.getLogger(name)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rel(path) -> str:
    return os.path.relpath(path, PROJECT_ROOT)
