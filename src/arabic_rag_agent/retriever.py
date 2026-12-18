"""Chunking + BM25 retrieval over Arabic enterprise documents.

BM25 is implemented directly (no external dependencies) so the whole
pipeline runs offline and deterministically. In a production deployment
this layer would be swapped for embeddings + a vector store; the interface
(`Retriever.search`) is the seam where that swap happens.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import tokenize


@dataclass
class Document:
    doc_id: str
    title: str
    department: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    text: str
    tokens: list[str] = field(default_factory=list)


@dataclass
class Hit:
    chunk: Chunk
    score: float


def load_documents(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                Document(
                    doc_id=row["id"],
                    title=row["title"],
                    department=row["department"],
                    text=row["text"],
                )
            )
    return docs


def chunk_document(doc: Document, *, max_chars: int = 420) -> list[Chunk]:
    """Split on sentence boundaries into chunks of at most ``max_chars``."""
    sentences = [s.strip() for s in doc.text.replace("؟", ".").split(".") if s.strip()]
    chunks: list[Chunk] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current}. {sentence}" if current else sentence
        if len(candidate) > max_chars and current:
            chunks.append(_make_chunk(doc, len(chunks), current))
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(_make_chunk(doc, len(chunks), current))
    return chunks


def _make_chunk(doc: Document, index: int, text: str) -> Chunk:
    text = text.strip()
    if not text.endswith("."):
        text += "."
    return Chunk(
        chunk_id=f"{doc.doc_id}#{index}",
        doc_id=doc.doc_id,
        title=doc.title,
        department=doc.department,
        text=text,
        tokens=tokenize(f"{doc.title} {text}"),
    )


class BM25Retriever:
    """Okapi BM25 over chunks, with document-frequency statistics."""

    def __init__(self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        for doc in documents:
            self.chunks.extend(chunk_document(doc))
        self._tf: list[Counter[str]] = [Counter(c.tokens) for c in self.chunks]
        self._avg_len = (
            sum(len(c.tokens) for c in self.chunks) / len(self.chunks)
            if self.chunks
            else 0.0
        )
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, *, top_k: int = 3) -> list[Hit]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        scored: list[Hit] = []
        for chunk, tf in zip(self.chunks, self._tf):
            doc_len = len(chunk.tokens) or 1
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * doc_len / self._avg_len)
                score += idf * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scored.append(Hit(chunk=chunk, score=score))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]
