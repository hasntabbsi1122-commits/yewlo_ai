"""
Intelligent text chunking.

Splits on paragraph/sentence boundaries where possible instead of hard
character cuts, then applies a sliding overlap so context isn't lost at
chunk edges.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_into_sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]


def split_text(text: str, source: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Chunk]:
    """
    Chunk text into overlapping windows of roughly `chunk_size` characters,
    preferring to break on paragraph or sentence boundaries.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(_split_into_sentences(paragraph))

    chunks: list[Chunk] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
        # Carry the tail of the previous chunk forward as overlap context.
        overlap_text = current[-chunk_overlap:] if current else ""
        current = f"{overlap_text} {unit}".strip() if overlap_text else unit

        # A single unit longer than chunk_size gets hard-wrapped as a fallback.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size - chunk_overlap:]

    if current:
        chunks.append(current)

    return [Chunk(text=c, source=source, chunk_index=i) for i, c in enumerate(chunks) if c.strip()]
