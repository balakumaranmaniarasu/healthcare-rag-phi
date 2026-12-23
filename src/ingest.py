"""Stage 1: ingest raw JSON records (clinical notes and FHIR-style bundles).

Reads every .json file in data/raw, extracts the clinical text plus metadata
(doc_id, doc_type, document date, source file, load timestamp) and the patient
identifiers that the masking stage needs. Drops empty records and logs counts.

Run:  python -m src.ingest
"""
import json
import sys

from src.common import INGESTED_FILE, RAW_DIR, get_logger, rel, utc_now, write_jsonl

log = get_logger("ingest")


def _coding_list(resource, key="code"):
    out = []
    for c in (resource.get(key) or {}).get("coding", []):
        if c.get("code"):
            out.append(f"{c['code']} ({c.get('display', '')})".strip())
    return out


def parse_note(rec: dict) -> dict:
    """Flat clinical-note / lab-report format."""
    p = rec.get("patient", {}) or {}
    codes = rec.get("codes", {}) or {}
    parts = [rec.get("title", ""), rec.get("text", "")]
    if codes.get("icd10"):
        parts.append("ICD-10 codes: " + ", ".join(codes["icd10"]))
    if codes.get("loinc"):
        parts.append("LOINC codes: " + ", ".join(codes["loinc"]))
    # Put identifiers in a header so the masking stage has realistic PHI to remove.
    header = (
        f"Patient: {p.get('name', '')} | MRN: {p.get('mrn', '')} | DOB: {p.get('dob', '')} | "
        f"Phone: {p.get('phone', '')} | Email: {p.get('email', '')} | Address: {p.get('address', '')}"
    )
    return {
        "doc_id": rec.get("doc_id"),
        "doc_type": rec.get("doc_type", "clinical_note"),
        "document_date": rec.get("encounter_date"),
        "title": rec.get("title", ""),
        "text": header + "\n" + "\n".join(x for x in parts if x),
        "patient": {
            "names": [p["name"]] if p.get("name") else [],
            "mrn": p.get("mrn"),
            "phone": p.get("phone"),
            "email": p.get("email"),
            "address": p.get("address"),
        },
    }


def parse_fhir_bundle(rec: dict) -> dict:
    """Simplified FHIR R4 Bundle: Patient, Encounter, Condition, Observation, DocumentReference."""
    names, patient, narrative, conditions, observations, enc_date = [], {}, [], [], [], None
    for entry in rec.get("entry", []):
        res = entry.get("resource", {})
        rt = res.get("resourceType")
        if rt == "Patient":
            for n in res.get("name", []):
                full = " ".join(n.get("given", []) + ([n["family"]] if n.get("family") else []))
                if full:
                    names.append(full)
                    names.extend(g for g in n.get("given", []) if len(g) > 2)
                    if n.get("family"):
                        names.append(n["family"])
            mrn = next((i.get("value") for i in res.get("identifier", []) if i.get("value")), None)
            telecom = {t.get("system"): t.get("value") for t in res.get("telecom", [])}
            addr = res.get("address", [{}])[0] if res.get("address") else {}
            addr_str = ", ".join(
                x for x in [", ".join(addr.get("line", [])), addr.get("city"),
                            " ".join(x for x in [addr.get("state"), addr.get("postalCode")] if x)] if x
            )
            patient = {"names": names, "mrn": mrn, "phone": telecom.get("phone"),
                       "email": telecom.get("email"), "address": addr_str, "dob": res.get("birthDate")}
        elif rt == "Encounter":
            enc_date = (res.get("period") or {}).get("start")
        elif rt == "Condition":
            conditions += _coding_list(res)
        elif rt == "Observation":
            label = ", ".join(_coding_list(res))
            vq = res.get("valueQuantity") or {}
            val = f"{vq.get('value', '')} {vq.get('unit', '')}".strip() if vq else str(res.get("valueString", ""))
            observations.append(f"{label}: {val} on {res.get('effectiveDateTime', '')}".strip())
        elif rt == "DocumentReference":
            if res.get("content_text"):
                narrative.append(res["content_text"])

    header = (
        f"Patient: {names[0] if names else ''} | MRN: {patient.get('mrn', '')} | DOB: {patient.get('dob', '')} | "
        f"Phone: {patient.get('phone', '')} | Email: {patient.get('email', '')} | Address: {patient.get('address', '')}"
    )
    parts = [rec.get("title", "")] + narrative
    if conditions:
        parts.append("Conditions (ICD-10): " + "; ".join(conditions))
    if observations:
        parts.append("Observations (LOINC): " + "; ".join(observations))
    patient.pop("dob", None)
    return {
        "doc_id": rec.get("doc_id"),
        "doc_type": rec.get("doc_type", "fhir_bundle"),
        "document_date": enc_date or (rec.get("timestamp") or "")[:10] or None,
        "title": rec.get("title", ""),
        "text": header + "\n" + "\n".join(x for x in parts if x),
        "patient": patient,
    }


def ingest(raw_dir=RAW_DIR, out_file=INGESTED_FILE):
    files = sorted(raw_dir.glob("*.json"))
    load_ts = utc_now()
    docs, dropped, failed = [], 0, 0
    for f in files:
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            failed += 1
            log.warning("Skipping unreadable JSON %s: %s", f.name, e)
            continue
        doc = parse_fhir_bundle(rec) if rec.get("resourceType") == "Bundle" else parse_note(rec)
        body = doc["text"].split("\n", 1)[1] if "\n" in doc["text"] else ""
        if not doc.get("doc_id") or not body.strip():
            dropped += 1
            log.warning("Dropping empty record %s", f.name)
            continue
        doc["source_file"] = rel(f)
        doc["load_timestamp"] = load_ts
        docs.append(doc)
    write_jsonl(out_file, docs)
    log.info("ingest: files_found=%d loaded=%d dropped_empty=%d failed_parse=%d -> %s",
             len(files), len(docs), dropped, failed, rel(out_file))
    return docs, {"files_found": len(files), "loaded": len(docs), "dropped_empty": dropped, "failed_parse": failed}


if __name__ == "__main__":
    _, stats = ingest()
    sys.exit(0 if stats["loaded"] else 1)
