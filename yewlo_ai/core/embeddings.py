"""
Thin, resilient wrapper around the Gemini embedding API.

Centralizing embedding calls here means both the FAQ engine and the
document RAG pipeline share the same retry/error behavior, and either
could later swap embedding providers without touching call sites.
"""
from __future__ import annotations

import time

import google.generativeai as genai
import numpy as np

from core.errors import EmbeddingError, logger

_MAX_RETRIES = 3
_RETRY_BACKOFF_SECONDS = 1.5


def embed_text(text: str, model_name: str, task_type: str) -> np.ndarray:
    """Embed a single piece of text, retrying transient failures."""
    last_error: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            result = genai.embed_content(model=model_name, content=text, task_type=task_type)
            return np.array(result["embedding"], dtype=np.float32)
        except Exception as exc:  # noqa: BLE001 - network/SDK errors are all treated as transient
            last_error = exc
            logger.warning("Embedding attempt %s/%s failed: %s", attempt, _MAX_RETRIES, exc)
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
    raise EmbeddingError(f"Embedding failed after {_MAX_RETRIES} attempts: {last_error}")


def embed_batch(texts: list[str], model_name: str, task_type: str, on_progress=None) -> list[np.ndarray | None]:
    """
    Embed many texts one at a time (the free-tier Gemini embedding endpoint
    doesn't support true batching), tolerating individual failures so one
    bad chunk doesn't abort the whole document.
    """
    embeddings: list[np.ndarray | None] = []
    for i, text in enumerate(texts):
        try:
            embeddings.append(embed_text(text, model_name, task_type))
        except EmbeddingError as exc:
            logger.error("Skipping chunk %s after repeated embedding failures: %s", i, exc)
            embeddings.append(None)
        if on_progress:
            on_progress(i + 1, len(texts))
    return embeddings


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return -1.0
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return -1.0
    return float(np.dot(a, b) / denom)
