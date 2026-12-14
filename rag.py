"""
Documents se sawaal (RAG).

Kaam kaise karta hai:
  1. PDF/TXT/MD padho -> text
  2. Text ko ~1200 character ke tukdon (chunks) me todo
  3. Har tukda Gemini embedding se numbers me badlo
  4. Sawaal aane par sawaal ka embedding banao, cosine similarity se sabse
     milte-julte tukde nikalo, aur wahi AI ko context me do

Vector database ki zarurat nahi — personal use ke liye numpy ka brute-force
search kaafi tez hai (hazaaron chunks tak milliseconds).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import requests

EMBED_MODEL = "gemini-embedding-001"
BATCH_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

CHUNK_CHARS = 1200
OVERLAP = 200
EMBED_BATCH = 20

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".csv"}


class RagError(RuntimeError):
    """Document ya embedding ki galti, seedha UI me dikhane layak."""


# ------------------------------------------------------------------ reading
def read_document(name: str, data: bytes) -> str:
    """File ka poora text nikalo."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise RagError(f"'{name}' ka type support nahi hai. PDF, TXT, MD, CSV chalta hai.")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RagError("PDF padhne ke liye pypdf chahiye: pip install pypdf") from e
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(p.extract_text() or "") for p in reader.pages]
        except Exception as e:  # corrupt ya password-protected PDF
            raise RagError(f"'{name}' padhi nahi gayi: {e}") from e
        text = "\n\n".join(pages)
        if len(text.strip()) < 20:
            raise RagError(f"'{name}' me text nahi mila (shayad scanned pages hain).")
        return text

    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Text ko overlapping tukdon me todo, sentence ke kinare par katne ki koshish."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks, i = [], 0
    while i < len(text):
        piece = text[i:i + size]
        if i + size < len(text):  # beech me kat raha hai to sentence end dhoondo
            cuts = [piece.rfind(mark) for mark in (". ", "? ", "! ", "। ")]
            cut = max(cuts)
            if cut > size * 0.5:
                piece = piece[:cut + 1]
        piece = piece.strip()
        if piece:
            chunks.append(piece)
        if i + len(piece) >= len(text):  # text khatam — aage na badho
            break
        i += max(len(piece) - overlap, 1)
    return chunks


# ------------------------------------------------------------------ embeddings
def embed_texts(api_key: str, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Texts -> normalised vectors (n, dim). Gemini API use karta hai."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    if not api_key.strip():
        raise RagError("Embeddings ke liye Gemini API key chahiye (sidebar me daalo).")

    url = BATCH_URL.format(model=EMBED_MODEL)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        body = {"requests": [
            {"model": f"models/{EMBED_MODEL}",
             "content": {"parts": [{"text": t}]},
             "taskType": task_type}
            for t in batch
        ]}
        try:
            r = requests.post(url, params={"key": api_key}, json=body, timeout=120)
        except requests.RequestException as e:
            raise RagError(f"Embedding call fail: {e}") from e
        if r.status_code != 200:
            raise RagError(f"Embedding error {r.status_code}: {r.text[:400]}")
        data = r.json()
        embeddings = data.get("embeddings") or []
        if len(embeddings) != len(batch):
            raise RagError(f"Embedding response adhoora: {len(embeddings)}/{len(batch)}")
        vectors.extend(e["values"] for e in embeddings)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# ------------------------------------------------------------------ index
class Index:
    """Chunks + vectors + sources. Ek npz file me save hota hai."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.vectors: np.ndarray | None = None

    # --- state
    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def files(self) -> list[str]:
        return sorted(set(self.sources))

    def add(self, source: str, chunks: list[str], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise RagError("chunks aur vectors ki ginti alag hai.")
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        return len(chunks)

    def remove_source(self, source: str) -> None:
        keep = [i for i, s in enumerate(self.sources) if s != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.sources = [self.sources[i] for i in keep]
        self.vectors = None if self.vectors is None else self.vectors[keep]

    def clear(self) -> None:
        self.chunks, self.sources, self.vectors = [], [], None

    # --- disk
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        vectors = self.vectors if self.vectors is not None else np.zeros((0, 1), dtype=np.float32)
        np.savez_compressed(
            self.path,
            vectors=vectors,
            meta=json.dumps({"chunks": self.chunks, "sources": self.sources}),
        )

    def load(self) -> "Index":
        if not self.path.is_file():
            return self
        try:
            with np.load(self.path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                vectors = data["vectors"]
            self.chunks = meta.get("chunks", [])
            self.sources = meta.get("sources", [])
            self.vectors = vectors if len(self.chunks) else None
        except Exception:  # purani/kharab file — chup-chaap khaali index
            self.clear()
        return self

    # --- search
    def search(self, query_vector: np.ndarray, k: int = 4) -> list[dict]:
        if self.vectors is None or not len(self.chunks) or k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise RagError(
                "Index purane embedding model se bana hai. Documents dobara index karo."
            )
        scores = self.vectors @ q  # dono normalised hain, isliye dot = cosine
        top = np.argsort(scores)[::-1][:k]
        return [
            {"score": float(scores[i]), "text": self.chunks[i], "source": self.sources[i]}
            for i in top
        ]


def build_context(hits: list[dict], max_chars: int = 6000) -> str:
    """Search results ko prompt ke liye ek text block me badlo."""
    parts, used = [], 0
    for i, hit in enumerate(hits, 1):
        block = f"[{i}] ({hit['source']})\n{hit['text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)
