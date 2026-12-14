"""
Documents se sawaal (RAG) - v4: page numbers, hybrid search, accuracy threshold.

Kaam:
  1. PDF/TXT/MD/CSV padho -> har page ka text (PDF me page number bhi)
  2. Text ko ~1200 character ke tukdon me todo
  3. Gemini embeddings se numbers me badlo
  4. Sawaal par hybrid search: cosine similarity (70%) + keyword score (30%)
  5. Sabse kamzor score wale hisse phenk do, taaki AI hawa me jawab na de
"""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import numpy as np
import requests

EMBED_MODEL = "gemini-embedding-001"
BATCH_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

CHUNK_CHARS = 1200
OVERLAP = 200
EMBED_BATCH = 20

# hybrid search ka weight: vector zyada, keyword thoda
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

# isse neeche score wale hisse AI ko nahi diye jate (hawa me jawab na bane)
MIN_SCORE = 0.28

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".csv"}

# keyword search me yeh aam shabd ginte nahi (warna "ka", "hai" har jagah match karega)
STOPWORDS = {
    "ka", "ki", "ke", "ko", "se", "me", "mein", "hai", "hain", "tha", "the", "thi", "ho", "hoga",
    "kya", "kyun", "kab", "kahan", "kaun", "kaise", "kitna", "kitne", "aur", "ya", "par", "bhi",
    "nahi", "na", "to", "hi", "is", "us", "yeh", "wo", "ye", "jo", "koi", "sab", "kuch",
    "the", "a", "an", "is", "are", "was", "were", "be", "of", "to", "in", "on", "for", "and",
    "or", "what", "which", "who", "how", "when", "where", "why", "do", "does", "did", "it",
    "this", "that", "with", "from", "as", "at", "by", "my", "me", "i", "you", "your",
}

_WORD = re.compile(r"[a-z0-9]+|[\u0900-\u097f]+|[\u0b80-\u0bff]+|[\u0c00-\u0c7f]+|"
                   r"[\u0c80-\u0cff]+|[\u0d00-\u0d7f]+|[\u0980-\u09ff]+|[\u0a00-\u0a7f]+|"
                   r"[\u0a80-\u0aff]+|[\u0b00-\u0b7f]+|[\u0e00-\u0e7f]+")


class RagError(RuntimeError):
    """Document ya embedding ki galti, seedha UI me dikhane layak."""


def _terms(text: str) -> list[str]:
    return _WORD.findall(text.lower())


# ------------------------------------------------------------------ reading
def read_document_pages(name: str, data: bytes) -> list[tuple[int, str]]:
    """File -> [(page_no, text)]. PDF me har page alag; text file ek page."""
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
            pages = [((i + 1), (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
        except Exception as e:  # corrupt ya password-protected PDF
            raise RagError(f"'{name}' padhi nahi gayi: {e}") from e
        text_len = sum(len(t.strip()) for _, t in pages)
        if text_len < 20:
            raise RagError(f"'{name}' me text nahi mila (shayad scanned pages hain).")
        return pages

    return [(1, data.decode("utf-8", errors="replace"))]


def read_document(name: str, data: bytes) -> str:
    """Poora text (ek string)."""
    return "\n\n".join(text for _, text in read_document_pages(name, data))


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
        if i + len(piece) >= len(text):
            break
        i += max(len(piece) - overlap, 1)
    return chunks


def chunk_pages(pages: list[tuple[int, str]], size: int = CHUNK_CHARS,
                overlap: int = OVERLAP) -> list[tuple[int, str]]:
    """Har page ko alag todta hai, taaki page number sahi rahe."""
    out: list[tuple[int, str]] = []
    for page_no, text in pages:
        for chunk in chunk_text(text, size, overlap):
            out.append((page_no, chunk))
    return out


# ------------------------------------------------------------------ embeddings
def embed_texts(api_key: str, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Texts -> normalised vectors (n, dim)."""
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
    """Chunks + pages + vectors + sources. Ek npz file me save hota hai."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.pages: list[int] = []
        self.vectors: np.ndarray | None = None
        self._df: dict[str, int] | None = None  # keyword search ka cache

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def files(self) -> list[str]:
        return sorted(set(self.sources))

    def add(self, source: str, chunks: list[str], vectors: np.ndarray,
            pages: list[int] | None = None) -> int:
        if len(chunks) != len(vectors):
            raise RagError("chunks aur vectors ki ginti alag hai.")
        if pages is not None and len(pages) != len(chunks):
            raise RagError("chunks aur pages ki ginti alag hai.")
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))
        self.pages.extend(pages if pages is not None else [1] * len(chunks))
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self._df = None
        return len(chunks)

    def remove_source(self, source: str) -> None:
        keep = [i for i, s in enumerate(self.sources) if s != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.sources = [self.sources[i] for i in keep]
        self.pages = [self.pages[i] for i in keep]
        self.vectors = None if self.vectors is None else self.vectors[keep]
        self._df = None

    def clear(self) -> None:
        self.chunks, self.sources, self.pages, self.vectors = [], [], [], None
        self._df = None

    # --- disk
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        vectors = self.vectors if self.vectors is not None else np.zeros((0, 1), dtype=np.float32)
        np.savez_compressed(
            self.path,
            vectors=vectors,
            meta=json.dumps({"chunks": self.chunks, "sources": self.sources,
                             "pages": self.pages}),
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
            self.pages = meta.get("pages") or [1] * len(self.chunks)
            self.vectors = vectors if len(self.chunks) else None
            self._df = None
        except Exception:  # purani/kharab file - chup-chaap khaali index
            self.clear()
        return self

    # --- keyword scoring (BM25 jaisa simple idf)
    def _doc_freq(self) -> dict[str, int]:
        if self._df is None:
            df: dict[str, int] = {}
            for chunk in self.chunks:
                for term in set(_terms(chunk)):
                    df[term] = df.get(term, 0) + 1
            self._df = df
        return self._df

    def _keyword_scores(self, query_text: str) -> np.ndarray:
        n = len(self.chunks)
        scores = np.zeros(n, dtype=np.float32)
        query_terms = [t for t in _terms(query_text) if len(t) > 1 and t not in STOPWORDS]
        if not query_terms or not n:
            return scores

        df = self._doc_freq()
        weights = {t: math.log(1.0 + n / (1.0 + df.get(t, 0))) for t in set(query_terms)}
        total = sum(weights.values()) or 1.0
        for i, chunk in enumerate(self.chunks):
            present = set(_terms(chunk))
            hit = sum(w for t, w in weights.items() if t in present)
            scores[i] = hit / total
        return scores

    # --- search
    def search(self, query_vector: np.ndarray, k: int = 4,
               query_text: str = "", min_score: float = 0.0) -> list[dict]:
        """Hybrid search: vector + keyword. min_score se kamzor hisse hata dete hain."""
        if self.vectors is None or not len(self.chunks) or k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise RagError("Index purane embedding model se bana hai. Documents dobara index karo.")

        cosine = self.vectors @ q  # dono normalised, isliye dot = cosine
        cosine = np.clip(cosine, 0.0, 1.0)
        keyword = self._keyword_scores(query_text) if query_text else np.zeros_like(cosine)
        combined = VECTOR_WEIGHT * cosine + KEYWORD_WEIGHT * keyword

        order = np.argsort(combined)[::-1][:k]
        hits = []
        for i in order:
            score = float(combined[i])
            if score < min_score:
                continue
            hits.append({
                "score": score,
                "vector_score": float(cosine[i]),
                "keyword_score": float(keyword[i]),
                "text": self.chunks[i],
                "source": self.sources[i],
                "page": int(self.pages[i]) if i < len(self.pages) else 1,
            })
        return hits


def build_context(hits: list[dict], max_chars: int = 6000) -> str:
    """Search results ko prompt ke liye ek text block me badlo."""
    parts, used = [], 0
    for i, hit in enumerate(hits, 1):
        page = f", page {hit['page']}" if hit.get("page") else ""
        block = f"[{i}] ({hit['source']}{page})\n{hit['text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)
