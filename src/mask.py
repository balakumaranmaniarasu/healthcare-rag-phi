"""Stage 2: PHI masking, kept as a separate, auditable step BEFORE indexing.

Removes or replaces direct identifiers:
  - patient names (from the labeled/structured patient fields, plus a "Patient: X" pattern)
  - MRNs, phone numbers, emails, street addresses (labeled fields + regex)
  - dates, shifted by a fixed offset per patient (same patient -> same shift in every document)

The per-patient shift is derived from a keyed hash of the MRN, so the MRN itself is never
stored in the masked output. The secret key lives in PHI_SHIFT_SECRET (a local demo default
is used if it is not set). The mapping is never written to disk.

This is a portfolio demo of masking, not a certified HIPAA de-identification method.

Run:  python -m src.mask
"""
import hashlib
import hmac
import os
import re
import sys
from datetime import datetime, timedelta

from src.common import INGESTED_FILE, MASKED_FILE, get_logger, read_jsonl, rel, write_jsonl

log = get_logger("mask")

SECRET = os.environ.get("PHI_SHIFT_SECRET", "local-demo-secret-change-me").encode()
MAX_SHIFT_DAYS = 365

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s*|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)")
MRN_RE = re.compile(r"\bMRN[:\s#-]*\d{5,}\b|\bMRN-\d{5,}\b", re.IGNORECASE)
ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s+){1,3}"
    r"(?:Ave|Avenue|St|Street|Blvd|Boulevard|Ln|Lane|Rd|Road|Dr|Drive|Way|Ct|Court|Pl|Place)\b\.?"
    r"(?:,\s*[A-Z][a-zA-Z ]+)?(?:,\s*[A-Z]{2}\s*\d{5})?"
)
LABELED_NAME_RE = re.compile(r"\bPatient:\s*([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,2})")

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
US_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
LONG_DATE_RE = re.compile(rf"\b({MONTHS})\s+(\d{{1,2}}),\s*(\d{{4}})\b")


def patient_shift_days(patient_key: str) -> int:
    """Deterministic offset in [-MAX_SHIFT_DAYS, -1] or [1, MAX_SHIFT_DAYS] from the patient key."""
    digest = hmac.new(SECRET, (patient_key or "unknown").encode(), hashlib.sha256).hexdigest()
    n = int(digest[:8], 16)
    days = n % MAX_SHIFT_DAYS + 1
    return -days if (n // MAX_SHIFT_DAYS) % 2 == 0 else days


def _shift(dt: datetime, days: int) -> datetime:
    return dt + timedelta(days=days)


def shift_dates(text: str, days: int) -> str:
    def iso(m):
        try:
            return _shift(datetime.strptime(m.group(0), "%Y-%m-%d"), days).strftime("%Y-%m-%d")
        except ValueError:
            return m.group(0)

    def us(m):
        try:
            return _shift(datetime.strptime(m.group(0), "%m/%d/%Y"), days).strftime("%m/%d/%Y")
        except ValueError:
            return m.group(0)

    def long_(m):
        try:
            d = _shift(datetime.strptime(m.group(0), "%B %d, %Y"), days)
            return f"{d.strftime('%B')} {d.day}, {d.year}"
        except ValueError:
            return m.group(0)

    text = ISO_DATE_RE.sub(iso, text)
    text = US_DATE_RE.sub(us, text)
    text = LONG_DATE_RE.sub(long_, text)
    return text


def mask_text(text: str, patient: dict, days: int) -> str:
    # 1) Known identifiers from structured fields first (most precise)
    for name in sorted(set(patient.get("names") or []), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(name)}\b", "[NAME]", text)
    if patient.get("address"):
        text = text.replace(patient["address"], "[ADDRESS]")
    # 2) Pattern-based catch-all for anything the fields missed
    text = LABELED_NAME_RE.sub("Patient: [NAME]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = MRN_RE.sub("[MRN]", text)
    if patient.get("mrn"):
        text = text.replace(patient["mrn"], "[MRN]")
    text = ADDRESS_RE.sub("[ADDRESS]", text)
    # 3) Dates: consistent shift per patient
    text = shift_dates(text, days)
    return text


def mask_documents(docs):
    masked = []
    for d in docs:
        p = d.get("patient") or {}
        key = p.get("mrn") or "|".join(p.get("names") or [])
        days = patient_shift_days(key)
        text = mask_text(d["text"], p, days)
        masked.append({
            "doc_id": d["doc_id"],
            "doc_type": d["doc_type"],
            "title": mask_text(d.get("title", ""), p, days),
            "document_date": shift_dates(d["document_date"], days) if d.get("document_date") else None,
            "source_file": d["source_file"],
            "load_timestamp": d["load_timestamp"],
            "text": text,
        })
    return masked


def mask(in_file=INGESTED_FILE, out_file=MASKED_FILE):
    docs = read_jsonl(in_file)
    masked = mask_documents(docs)
    write_jsonl(out_file, masked)
    patients = {(d.get("patient") or {}).get("mrn") for d in docs}
    log.info("mask: input=%d masked=%d distinct_patients=%d -> %s", len(docs), len(masked), len(patients), rel(out_file))
    return masked


def find_phi(text: str, known_values=()):
    """Return labels of PHI patterns still present in text (used by the quality checks)."""
    hits = []
    if EMAIL_RE.search(text):
        hits.append("email")
    if PHONE_RE.search(text):
        hits.append("phone")
    if MRN_RE.search(text):
        hits.append("mrn")
    if ADDRESS_RE.search(text):
        hits.append("address")
    for v in known_values:
        if v and re.search(rf"\b{re.escape(v)}\b", text):
            hits.append(f"known_value:{v}")
    return hits


if __name__ == "__main__":
    mask()
    sys.exit(0)
