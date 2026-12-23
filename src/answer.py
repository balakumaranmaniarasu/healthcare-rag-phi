"""Optional stage: generate an answer with a local Ollama model using ONLY the retrieved chunks.

If Ollama is not installed or not running, this falls back to showing the retrieved
chunks, so the rest of the project still works without it.

Run:  python -m src.answer "What was the A1c at the diabetes follow-up?" --k 3
"""
import argparse
import json
import shutil
import urllib.error
import urllib.request

from src.search import format_hits, search

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"

SYSTEM_PROMPT = (
    "You answer questions about clinical documents. Use ONLY the context below. "
    "If the answer is not in the context, say: 'I cannot find that in the provided documents.' "
    "Cite the source document ids in square brackets, for example [NOTE-001]. "
    "The documents are synthetic and masked; never guess patient identities."
)


def ollama_available(timeout: float = 2.0) -> bool:
    if shutil.which("ollama") is None:
        return False
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def build_prompt(question: str, hits) -> str:
    context = "\n\n".join(f"[{h['doc_id']}] {h['title']}\n{h['text']}" for h in hits)
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def ask_ollama(prompt: str, model: str, timeout: float = 120.0) -> str:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()).get("response", "").strip()


def answer(question: str, k: int = 3, model: str = DEFAULT_MODEL):
    hits = search(question, k)
    sources = list(dict.fromkeys(h["doc_id"] for h in hits))
    if not ollama_available():
        return {"mode": "retrieval_only", "answer": None, "sources": sources, "hits": hits,
                "note": "Ollama is not installed or not running. Showing retrieved chunks instead. "
                        "To enable answers: install Ollama, run 'ollama pull llama3.2', then retry."}
    try:
        text = ask_ollama(build_prompt(question, hits), model)
        return {"mode": "ollama", "answer": text, "sources": sources, "hits": hits}
    except Exception as e:  # model not pulled, timeout, etc.
        return {"mode": "retrieval_only", "answer": None, "sources": sources, "hits": hits,
                "note": f"Ollama call failed ({e}). Showing retrieved chunks instead. Try 'ollama pull {model}'."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    out = answer(a.question, a.k, a.model)
    if out["answer"]:
        print(out["answer"])
    else:
        print(out["note"])
        print(format_hits(out["hits"]))
    print("Sources:", ", ".join(out["sources"]))
