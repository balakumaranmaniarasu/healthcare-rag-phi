# Healthcare RAG Pipeline with PHI Masking

A retrieval-augmented generation (RAG) pipeline over **synthetic** clinical notes and FHIR-style records.
Patient identifiers are masked **before** anything is chunked, embedded or indexed. Everything runs locally
and free on WSL2 Ubuntu: no cloud account, no API keys, no paid services.

> **Synthetic data only.** Every record in \`data/raw/\` was made up for this project: fake names, fake MRNs,
> 555 phone numbers, examplecorp.com emails and made-up addresses. Never put real patient data in this repo.
> The masking here is a portfolio demonstration, not a certified HIPAA de-identification method.

## Problem

Clinicians and analysts often need answers buried in free-text notes and FHIR resources, but those documents
contain PHI (names, MRNs, phone numbers, emails, addresses, dates). Sending them straight into an embedding
index or an LLM spreads PHI into new systems. This project shows a data-engineering approach:

1. Ingest notes and FHIR-style bundles with metadata and load timestamps.
2. Mask PHI as a separate, auditable step.
3. Run quality gates that fail the pipeline if PHI is left over.
4. Chunk, embed and index only the masked text.
5. Search, optionally generate cited answers with a local LLM, and measure retrieval quality.

## Architecture

\`\`\`mermaid
flowchart LR
    A[data/raw/*.json<br/>synthetic notes + FHIR bundles] --> B[ingest.py<br/>extract text + metadata<br/>drop empty, log counts]
    B --> C[data/masked/_ingested.jsonl<br/>intermediate, still has PHI]
    C --> D[mask.py<br/>names, MRN, phone, email, address<br/>per-patient date shift]
    D --> E[data/masked/masked_documents.jsonl]
    E --> F{quality checks<br/>no empty text<br/>no leftover PHI}
    F -->|pass| G[embed.py<br/>chunk ~220 words<br/>all-MiniLM-L6-v2]
    F -->|fail| X[pipeline stops]
    G --> H[(Chroma<br/>chroma_db/)]
    H --> I[search.py<br/>top-k chunks + sources]
    I --> J[answer.py<br/>optional local Ollama<br/>answers only from chunks, cites doc ids]
    H --> K[evaluate.py<br/>hit rate@k on eval/questions.json]
\`\`\`

| Stage | File | Output |
|---|---|---|
| Ingest | \`src/ingest.py\` | \`data/masked/_ingested.jsonl\` (intermediate, gitignored) |
| Mask PHI | \`src/mask.py\` | \`data/masked/masked_documents.jsonl\` |
| Quality checks, orchestration | \`src/pipeline.py\` | \`eval/pipeline_run.json\` (counts per stage) |
| Chunk, embed, store | \`src/embed.py\` | \`data/masked/chunks.jsonl\`, \`chroma_db/\` |
| Search | \`src/search.py\` | top-k chunks with doc id, type, date, source file, score |
| Answer (optional) | \`src/answer.py\` | cited answer from local Ollama, or retrieved chunks if Ollama is missing |
| Evaluate | \`src/evaluate.py\` | \`eval/results.json\` |

## Data format

Two JSON shapes are supported in \`data/raw/\`:

**Clinical note / lab report** (\`note_*.json\`):
\`\`\`json
{
  "doc_id": "NOTE-001",
  "doc_type": "progress_note",
  "patient": {"name": "...", "mrn": "MRN-...", "dob": "YYYY-MM-DD", "phone": "...", "email": "...", "address": "..."},
  "encounter_date": "YYYY-MM-DD",
  "title": "...",
  "text": "free-text note",
  "codes": {"icd10": ["E11.9"], "loinc": ["4548-4"]}
}
\`\`\`

**FHIR-style bundle** (\`fhir_*.json\`): a simplified FHIR R4 \`Bundle\` with \`Patient\` (identifier MRN, name,
telecom, address, birthDate), \`Encounter\`, \`Condition\` (ICD-10-CM coding), \`Observation\` (LOINC coding, value)
and a \`DocumentReference\` holding the narrative.

The starter ships **20 records** for 10 synthetic patients (14 notes/lab reports, 6 FHIR bundles).
**Next step: expand to 50 to 100 records** so retrieval is tested on more look-alike documents, and add
records that share patients so the per-patient date shift is exercised more.

## PHI masking step

\`src/mask.py\` is deliberately separate from ingest and indexing, so it can be reviewed and tested on its own.

- **Names:** replaced using the structured patient fields (full name, and given/family names in FHIR), plus a
  pattern for \`Patient: First Last\` -> \`[NAME]\`.
- **MRN:** labeled field and \`MRN-########\` pattern -> \`[MRN]\`.
- **Phone, email, address:** labeled fields plus regex patterns -> \`[PHONE]\`, \`[EMAIL]\`, \`[ADDRESS]\`.
- **Dates:** every date (ISO \`2026-02-10\`, US \`02/10/2026\`, long \`February 10, 2026\`, and DOB) is shifted by a
  fixed number of days per patient, between 1 and 365 days forward or back. The offset comes from a keyed
  hash (HMAC-SHA256) of the MRN, so the same patient gets the same shift in every document and time gaps
  between that patient's events are preserved. The MRN is not stored in the masked output. Set your own key
  with \`export PHI_SHIFT_SECRET=...\`.
- **Quality gate:** \`src/pipeline.py\` checks the masked output for empty text, duplicate doc ids, leftover
  email/phone/MRN/address patterns, any original identifier value, and unshifted document dates. It stops
  with a non-zero exit code if any check fails.

Known limits: regex masking cannot catch every free-text identifier (nicknames, misspellings, provider names,
rare locations). A production system would add an NER model (for example a clinical de-identification model)
and human review.

## Install (WSL2 Ubuntu)

\`\`\`bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
python3 --version          # must be 3.11 or newer (Ubuntu 24.04 ships 3.12)
\`\`\`

Unzip or clone the project, then:

\`\`\`bash
cd ~/projects/healthcare-rag-phi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
\`\`\`

The first pipeline run downloads the \`all-MiniLM-L6-v2\` embedding model (about 90 MB) from Hugging Face.
After that it works offline.

Optional local LLM for generated answers:

\`\`\`bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
\`\`\`

## Run

\`\`\`bash
source .venv/bin/activate

# Everything: ingest -> mask -> quality checks -> embed -> store -> evaluate
python -m src.pipeline --k 3

# Or stage by stage
python -m src.ingest
python -m src.mask
python -m src.embed
python -m src.search "which patient had a meniscus tear" --k 3
python -m src.answer "What medication was started for atrial fibrillation?" --k 3
python -m src.evaluate --k 3
\`\`\`

If Ollama is not installed or not running, \`src/answer.py\` prints the retrieved chunks and their sources
instead of failing.

## Evaluation

\`eval/questions.json\` has 15 test questions, each with the expected source doc id(s).
\`src/evaluate.py\` computes **hit rate@k**: the share of questions where at least one expected doc id is in the
top-k retrieved chunks.

| Metric | Starter data (20 docs) | After expanding to 80 docs |
|---|---|---|
| Hit rate@1 | 1.00 (15/15) | 0.60 (9/15) |
| Hit rate@3 | 1.00 (15/15) | 1.00 (15/15) |
| Hit rate@5 | 1.00 (15/15) | 1.00 (15/15) |
| PHI quality gate | pass | pass |

On the starter data (20 synthetic documents, 15 questions), hit rate@1 and hit rate@3 were both 1.00 (15/15), and the PHI quality gate passed. This was an easy test because the documents were short and clearly different. After expanding to 80 synthetic documents, including near-duplicate notes, hit rate@1 dropped to 0.60 (9/15) because look-alike notes sometimes ranked first, while hit rate@3 and hit rate@5 stayed at 1.00 (15/15). The PHI quality gate still passed.

## What to improve

- Expand to 50 to 100 synthetic records, including near-duplicate notes, to make evaluation meaningful.
- Add NER-based de-identification (for example a clinical NER model) alongside regex masking, and measure
  masking recall on labeled synthetic PHI.
- Try better chunking (sentence-aware, 200 to 400 words) and compare embedding models.
- Add hybrid search (keyword + vector) and a reranker, and compare hit rate and MRR.
- Evaluate answer quality and citation correctness when Ollama is enabled.
- Add incremental loads, a run manifest, and orchestration (for example Airflow) with alerts on quality failures.
- Add unit tests for masking and date shifting, and a CI check that runs the quality gate.
- Map the local pieces to a cloud design (object storage landing zone, warehouse tables, governed views).

## Push to GitHub

Create an empty public repository named \`healthcare-rag-phi\` at https://github.com/balakumaranmaniarasu
(no README, license or .gitignore on GitHub), then from the project folder in WSL:

\`\`\`bash
git init
git add .
git status        # confirm .venv/, chroma_db/ and data/masked/_ingested.jsonl are NOT listed
git commit -m "Healthcare RAG pipeline with PHI masking (synthetic data)"
git branch -M main
git remote add origin https://github.com/balakumaranmaniarasu/healthcare-rag-phi.git
git push -u origin main
\`\`\`

GitHub asks for a personal access token instead of a password when pushing over HTTPS.
