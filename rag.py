"""PolicyPilot core RAG pipeline.

PDF loading -> chunking -> embeddings -> FAISS vector search -> guardrails -> grounded, cited answer.
"""

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "openai/gpt-oss-20b"  # Groq model ID; override with GROQ_MODEL in secrets.toml
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Guardrail 1: if the best matching chunk is less similar than this, refuse instead of guessing.
MIN_SIMILARITY = 0.25

REFUSAL = "I couldn't find that in the plan documents. Please check your full plan documents or contact your insurer."
MEDICAL_REFUSAL = (
    "I can explain what your health plan covers and what you may pay, but I can't give medical advice. "
    "Please talk to a doctor or pharmacist about symptoms, treatments, or medications."
)

# Guardrail 2: simple screen for medical-advice questions (coverage questions are fine).
MEDICAL_ADVICE_PATTERNS = [
    r"\bshould i (take|use|stop|start)\b",
    r"\bwhat (medicine|medication|drug) should\b",
    r"\b(dosage|dose|how many mg)\b",
    r"\bdiagnos(e|is)\b",
    r"\bdo i have\b",
    r"\bis it safe to\b",
    r"\bhow (do|can|should) i treat\b",
    r"\bsymptoms? of\b",
]

SYSTEM_PROMPT = f"""You are PolicyPilot, an assistant that explains health insurance plan documents.
Answer the question using ONLY the numbered context below.
Rules:
- Cite every fact you use inline with the context number, like [1] or [2].
- When context comes from more than one plan, name the plan (file name) for each fact.
- If the context does not contain the answer, reply exactly: "{REFUSAL}"
- Never give medical advice. Never use outside knowledge. Be concise and factual."""


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def load_pdf(file):
    """Return [(page_number, text)] for each page with extractable text. Accepts a path or file-like object."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_pages(pages, source_name, chunk_size=800, overlap=150):
    """Split each page into overlapping character windows, keeping page numbers for citations."""
    chunks = []
    for page_num, text in pages:
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(Chunk(text=text[start:end], source=source_name, page=page_num))
            if end == len(text):
                break
            start = end - overlap
    return chunks


def load_embedding_model(model_name=EMBED_MODEL):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class VectorStore:
    """In-memory FAISS index over normalized sentence embeddings (inner product = cosine similarity)."""

    def __init__(self, model):
        self.model = model
        self.index = None
        self.chunks = []

    def add(self, chunks):
        import faiss

        if not chunks:
            return
        embeddings = self.model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        ).astype("float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query, k=5):
        """Return [(Chunk, similarity)] sorted best first."""
        if self.index is None or not self.chunks:
            return []
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    @property
    def sources(self):
        return sorted({c.source for c in self.chunks})


def build_store_from_folder(model, folder):
    """Index every PDF in a folder."""
    store = VectorStore(model)
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        store.add(chunk_pages(load_pdf(pdf_path), pdf_path.name))
    return store


def is_medical_advice(question):
    q = question.lower()
    return any(re.search(p, q) for p in MEDICAL_ADVICE_PATTERNS)


def build_context(results):
    return "\n\n".join(
        f"[{n}] (plan: {c.source}, page {c.page})\n{c.text}" for n, (c, _) in enumerate(results, start=1)
    )


def get_client(api_key):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def answer_question(client, store, question, k=5, model=DEFAULT_LLM):
    """Guardrails -> retrieve -> generate a cited answer, timing each step."""
    result = {
        "answer": "",
        "sources": [],
        "retrieval_ms": 0.0,
        "generation_ms": 0.0,
        "guardrail": None,  # None, "medical_advice", or "low_similarity"
    }

    if is_medical_advice(question):
        result.update(answer=MEDICAL_REFUSAL, guardrail="medical_advice")
        return result

    t0 = time.perf_counter()
    results = store.search(question, k=k)
    result["retrieval_ms"] = (time.perf_counter() - t0) * 1000
    result["sources"] = results

    if not results or results[0][1] < MIN_SIMILARITY:
        result.update(answer=REFUSAL, guardrail="low_similarity")
        return result

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(results)}\n\nQuestion: {question}"},
    ]
    t1 = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=messages, temperature=0.1)
    result["generation_ms"] = (time.perf_counter() - t1) * 1000
    result["answer"] = response.choices[0].message.content.strip()
    return result


def api_key_from_env():
    return os.getenv("GROQ_API_KEY", "")
