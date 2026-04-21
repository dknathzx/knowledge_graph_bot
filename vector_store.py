"""
vector_store.py — FAISS-based vector store for document chunks.
Uses Ollama embeddings (nomic-embed-text) or falls back to sentence-transformers.
"""

import os
import json
import numpy as np
import faiss
import requests
from pathlib import Path
from typing import List, Dict, Tuple

# ── Embedding backends ────────────────────────────────────────────────────────

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL  = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def _embed_ollama(texts: List[str]) -> np.ndarray:
    """Call Ollama /api/embed endpoint."""
    vecs = []
    for text in texts:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns {"embeddings": [[...]]}
        vecs.append(data["embeddings"][0])
    return np.array(vecs, dtype="float32")


def _embed_sentence_transformers(texts: List[str]) -> np.ndarray:
    """Fallback: local sentence-transformers (all-MiniLM-L6-v2)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, show_progress_bar=False).astype("float32")


def embed_texts(texts: List[str], backend: str = "ollama") -> np.ndarray:
    """Embed a list of texts, auto-falling-back to sentence-transformers."""
    if backend == "ollama":
        try:
            return _embed_ollama(texts)
        except Exception as e:
            print(f"[vector_store] Ollama embed failed ({e}), using sentence-transformers.")
            return _embed_sentence_transformers(texts)
    return _embed_sentence_transformers(texts)


# ── FAISS index wrapper ───────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Thin FAISS wrapper that stores chunks + metadata alongside embeddings.
    Persists to disk as: index.faiss + metadata.json
    """

    def __init__(self, store_dir: str = "faiss_store", backend: str = "ollama"):
        self.store_dir  = Path(store_dir)
        self.backend    = backend
        self.index      = None          # faiss.IndexFlatIP
        self.chunks     : List[str]       = []
        self.metadata   : List[Dict]      = []  # {source, page, ...}
        self._dim       = None

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._maybe_load()

    # ── persistence ──────────────────────────────────────────────────────────

    def _index_path(self):   return self.store_dir / "index.faiss"
    def _meta_path(self):    return self.store_dir / "metadata.json"

    def _maybe_load(self):
        if self._index_path().exists() and self._meta_path().exists():
            self.index = faiss.read_index(str(self._index_path()))
            with open(self._meta_path()) as f:
                saved = json.load(f)
            self.chunks   = saved["chunks"]
            self.metadata = saved["metadata"]
            self._dim     = self.index.d

    def save(self):
        if self.index is None:
            return
        faiss.write_index(self.index, str(self._index_path()))
        with open(self._meta_path(), "w") as f:
            json.dump({"chunks": self.chunks, "metadata": self.metadata}, f)

    def clear(self):
        self.index    = None
        self.chunks   = []
        self.metadata = []
        self._dim     = None
        if self._index_path().exists():  self._index_path().unlink()
        if self._meta_path().exists():   self._meta_path().unlink()

    # ── ingestion ─────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[str], metadata: List[Dict]):
        """Embed and add chunks to the FAISS index."""
        if not chunks:
            return
        vecs = embed_texts(chunks, self.backend)
        # normalise for cosine similarity via inner product
        faiss.normalize_L2(vecs)

        if self.index is None:
            self._dim  = vecs.shape[1]
            self.index = faiss.IndexFlatIP(self._dim)

        self.index.add(vecs)
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        self.save()

    # ── retrieval ─────────────────────────────────────────────────────────────

    def search(self, query: str, k: int = 5) -> List[Tuple[str, Dict, float]]:
        """Return top-k (chunk, meta, score) tuples."""
        if self.index is None or self.index.ntotal == 0:
            return []
        q_vec = embed_texts([query], self.backend)
        faiss.normalize_L2(q_vec)
        scores, idxs = self.index.search(q_vec, min(k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx >= 0:
                results.append((self.chunks[idx], self.metadata[idx], float(score)))
        return results

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
