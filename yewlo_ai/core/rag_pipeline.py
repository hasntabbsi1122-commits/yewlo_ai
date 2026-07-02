"""
End-to-end RAG pipeline for user-uploaded documents.

Flow: Document Loader -> Text Splitter -> Embedding Model -> Vector Store
      -> Retriever -> LLM Response Generation

This module is deliberately provider-agnostic at the interface level so
the embedding/generation backend (currently Gemini) could be swapped
without changing the pipeline's shape.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import google.generativeai as genai

from config import AppConfig
from core.document_loader import load_document, validate_upload
from core.embeddings import embed_batch, embed_text
from core.errors import DocumentParsingError, GenerationError, logger
from core.text_splitter import split_text
from core.vector_store import VectorStore

NO_ANSWER_MESSAGE = "I could not find relevant information in the uploaded documents."

_DOC_QA_PROMPT = """You are YEWLO AI, a document question-answering assistant.

Answer the user's question using ONLY the CONTEXT below, which was retrieved from
documents the user uploaded. Do not use outside knowledge and do not guess.

Rules:
- If the CONTEXT contains enough information, answer clearly and cite which
  document(s) the information came from.
- If the CONTEXT does not contain the answer, respond with exactly:
  "{no_answer}"

CONTEXT:
{context}

USER QUESTION:
{question}
"""


@dataclass
class IngestResult:
    filename: str
    chunks_added: int
    chunks_failed: int


class DocumentRAGPipeline:
    """Owns a per-session vector store and answers questions against it."""

    def __init__(self, config: AppConfig, embedding_dimension: int = 3072):
        self.config = config
        self._generation_model = genai.GenerativeModel(config.generation_model)
        self._store = VectorStore(dimension=embedding_dimension)
        self._embedding_dimension_locked = False

    @property
    def has_documents(self) -> bool:
        return self._store.size > 0

    @property
    def indexed_sources(self) -> list[str]:
        return self._store.source_names()

    def ingest_file(self, path: Path, on_progress: Callable[[int, int], None] | None = None) -> IngestResult:
        """Load, chunk, embed, and index a single uploaded file."""
        text = load_document(path)
        chunks = split_text(
            text,
            source=path.name,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            raise DocumentParsingError(f"'{path.name}' produced no usable text chunks.")

        embeddings = embed_batch(
            [c.text for c in chunks],
            model_name=self.config.embedding_model,
            task_type="retrieval_document",
            on_progress=on_progress,
        )

        if not self._embedding_dimension_locked:
            first_valid = next((e for e in embeddings if e is not None), None)
            if first_valid is not None and first_valid.shape[0] != self._store.dimension:
                self._store = VectorStore(dimension=first_valid.shape[0])
            self._embedding_dimension_locked = True

        added = self._store.add(chunks, embeddings)
        failed = len(chunks) - added
        logger.info("Ingested '%s': %s chunks added, %s failed", path.name, added, failed)
        return IngestResult(filename=path.name, chunks_added=added, chunks_failed=failed)

    def answer(self, question: str) -> tuple[str, list]:
        """Retrieve relevant chunks and generate a grounded answer. Returns (answer, retrieved_chunks)."""
        if not self.has_documents:
            return NO_ANSWER_MESSAGE, []

        query_embedding = embed_text(question, self.config.embedding_model, task_type="retrieval_query")
        retrieved = self._store.search(query_embedding, top_k=self.config.doc_top_k)

        top_score = retrieved[0].score if retrieved else -1.0
        if not retrieved or top_score < self.config.doc_similarity_threshold:
            return NO_ANSWER_MESSAGE, retrieved

        context = "\n\n".join(
            f"[Source: {r.chunk.source}]\n{r.chunk.text}" for r in retrieved
        )
        prompt = _DOC_QA_PROMPT.format(no_answer=NO_ANSWER_MESSAGE, context=context, question=question)

        try:
            response = self._generation_model.generate_content(prompt)
            return response.text, retrieved
        except Exception as exc:  # noqa: BLE001
            raise GenerationError(f"Failed to generate an answer: {exc}") from exc

    def reset(self) -> None:
        self._store = VectorStore(dimension=self._store.dimension)
