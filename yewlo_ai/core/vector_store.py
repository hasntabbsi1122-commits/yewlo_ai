"""
FAISS-backed vector store for uploaded-document retrieval.

One VectorStore instance holds the chunks + index for the current upload
session. It's intentionally kept in memory (via Streamlit session state)
rather than persisted globally, since each user's uploaded documents are
private to their session.
"""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from core.text_splitter import Chunk


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class VectorStore:
    """A simple cosine-similarity FAISS index (via inner product on normalized vectors)."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return vectors / norms

    def add(self, chunks: list[Chunk], embeddings: list[np.ndarray | None]) -> int:
        """Add chunks with their embeddings, skipping any that failed to embed. Returns count added."""
        valid_pairs = [(c, e) for c, e in zip(chunks, embeddings) if e is not None]
        if not valid_pairs:
            return 0
        vectors = np.vstack([e for _, e in valid_pairs]).astype(np.float32)
        vectors = self._normalize(vectors)
        self._index.add(vectors)
        self._chunks.extend(c for c, _ in valid_pairs)
        return len(valid_pairs)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if self.size == 0:
            return []
        query = self._normalize(query_embedding.reshape(1, -1).astype(np.float32))
        top_k = min(top_k, self.size)
        scores, indices = self._index.search(query, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(RetrievedChunk(chunk=self._chunks[idx], score=float(score)))
        return results

    def source_names(self) -> list[str]:
        seen: list[str] = []
        for chunk in self._chunks:
            if chunk.source not in seen:
                seen.append(chunk.source)
        return seen
