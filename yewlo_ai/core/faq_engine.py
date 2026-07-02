"""
FAQ retrieval-augmented engine.

This preserves the original NLC FAQ chatbot behavior (answer strictly
from an Excel-backed FAQ sheet, refuse anything out of scope) behind the
YEWLO AI brand, with embeddings now cached per-row and resilient to
partial embedding failures.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable

import google.generativeai as genai
import numpy as np
import pandas as pd

from config import AppConfig
from core.embeddings import cosine_similarity, embed_text
from core.errors import GenerationError, logger

FALLBACK_MESSAGE = (
    "I'm the YEWLO AI FAQ Assistant. I can only answer questions about {org} "
    "based on our FAQ records. Please ask something related to {org}."
)

_FAQ_PROMPT = """You are YEWLO AI, the official FAQ assistant for {org}.

You must answer the user's question using ONLY the CONTEXT provided below, which was
retrieved from the official FAQ database. Do not use outside knowledge.

Rules:
- If the CONTEXT contains the answer, answer clearly and professionally using it.
- If the CONTEXT does NOT contain enough information to answer, or the question is a
  greeting or unrelated to {org} (e.g. "hi", "how are you", general knowledge, coding, etc.),
  respond ONLY with:
  "{fallback}"

CONTEXT:
{context}

USER QUESTION:
{question}
"""


class FAQEntry:
    __slots__ = ("question", "answer", "embedding")

    def __init__(self, question: str, answer: str, embedding: np.ndarray | None):
        self.question = question
        self.answer = answer
        self.embedding = embedding


class FAQEngine:
    def __init__(self, config: AppConfig):
        self.config = config
        self._generation_model = genai.GenerativeModel(config.generation_model)
        self._index: list[FAQEntry] = []

    @property
    def is_ready(self) -> bool:
        return len(self._index) > 0

    def load(self, excel_path: Path, on_progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
        """Load the FAQ Excel file and build (or load cached) embeddings."""
        df = pd.read_excel(excel_path)
        cache_path = self.config.faq_embeddings_cache

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("num_rows") == len(df):
                    self._index = cached["index"]
                    logger.info("Loaded cached FAQ embeddings (%s rows)", len(df))
                    return df
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load FAQ embedding cache, rebuilding: %s", exc)

        index: list[FAQEntry] = []
        for i in range(len(df)):
            q_text = str(df["Question"][i])
            a_text = str(df["Answer"][i])
            try:
                embedding = embed_text(q_text, self.config.embedding_model, task_type="retrieval_document")
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to embed FAQ row %s: %s", i, exc)
                embedding = None
            index.append(FAQEntry(q_text, a_text, embedding))
            if on_progress:
                on_progress(i + 1, len(df))

        self._index = index
        with open(cache_path, "wb") as f:
            pickle.dump({"num_rows": len(df), "index": index}, f)
        return df

    def _retrieve(self, question: str) -> list[tuple[float, FAQEntry]]:
        query_embedding = embed_text(question, self.config.embedding_model, task_type="retrieval_query")
        scored = [(cosine_similarity(query_embedding, entry.embedding), entry) for entry in self._index]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[: self.config.faq_top_k]

    def answer(self, question: str) -> tuple[str, list[tuple[float, FAQEntry]]]:
        fallback = FALLBACK_MESSAGE.format(org=self.config.faq_org_name)
        if not self.is_ready:
            return fallback, []

        retrieved = self._retrieve(question)
        top_score = retrieved[0][0] if retrieved else -1.0
        if not retrieved or top_score < self.config.faq_similarity_threshold:
            return fallback, retrieved

        context = "\n\n".join(f"Q: {entry.question}\nA: {entry.answer}" for _, entry in retrieved)
        prompt = _FAQ_PROMPT.format(
            org=self.config.faq_org_name, fallback=fallback, context=context, question=question
        )
        try:
            response = self._generation_model.generate_content(prompt)
            return response.text, retrieved
        except Exception as exc:  # noqa: BLE001
            raise GenerationError(f"Failed to generate an answer: {exc}") from exc
