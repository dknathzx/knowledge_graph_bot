"""
ingest.py — Load PDFs/text files, split into overlapping chunks.
"""

from pathlib import Path
from typing import List, Tuple, Dict
import re


# ── chunking ──────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> List[str]:
    """
    Split text into overlapping word-level chunks.
    Tries to break on sentence boundaries first.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Split on sentence boundaries for cleaner chunks
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks, current, current_len = [], [], 0
    overlap_buf = []

    for sent in sentences:
        words     = sent.split()
        sent_len  = len(words)

        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current))
            # keep overlap
            all_words    = current
            overlap_words = all_words[-overlap:] if len(all_words) > overlap else all_words
            current      = overlap_words + words
            current_len  = len(current)
        else:
            current.extend(words)
            current_len += sent_len

    if current:
        chunks.append(" ".join(current))

    return chunks


# ── PDF reader ────────────────────────────────────────────────────────────────

def load_pdf(path: str) -> List[Tuple[int, str]]:
    """Return list of (page_number, page_text) from a PDF."""
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages  = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def load_text(path: str) -> List[Tuple[int, str]]:
    """Treat a plain text file as a single 'page'."""
    text = Path(path).read_text(errors="replace")
    return [(1, text)]


# ── main entry ────────────────────────────────────────────────────────────────

def ingest_file(
    path: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> Tuple[List[str], List[Dict]]:
    """
    Ingest a single PDF or .txt file.
    Returns (chunks, metadata_list).
    """
    path = str(path)
    ext  = Path(path).suffix.lower()

    if ext == ".pdf":
        pages = load_pdf(path)
    elif ext in (".txt", ".md"):
        pages = load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    chunks, meta = [], []
    source = Path(path).name

    for page_num, text in pages:
        for chunk in chunk_text(text, chunk_size, overlap):
            chunks.append(chunk)
            meta.append({"source": source, "page": page_num})

    return chunks, meta
