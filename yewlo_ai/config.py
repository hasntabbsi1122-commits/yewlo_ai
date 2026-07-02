"""
Central configuration for YEWLO AI.

All tunable values and environment-driven settings live here so the rest
of the codebase never touches os.environ directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env.example")
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
CACHE_DIR = DATA_DIR / "cache"

for _dir in (DATA_DIR, UPLOAD_DIR, VECTOR_STORE_DIR, CACHE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


def _get_env(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.environ.get(name, default)
    if required and not value:
        raise EnvironmentError(
            f"Missing required environment variable '{name}'. "
            f"Copy .env.example to .env and set it, or export it in your shell."
        )
    return value


@dataclass(frozen=True)
class AppConfig:
    # --- Branding ---
    app_name: str = "YEWLO AI"
    app_tagline: str = "Your Enterprise Workspace for Learning & Operations"
    faq_org_name: str = "National Logistics Corporation (NLC)"

    # --- API / Models ---
    gemini_api_key: str = field(default_factory=lambda: _get_env("GEMINI_API_KEY", required=True))
    generation_model: str = field(default_factory=lambda: _get_env("YEWLO_GEN_MODEL", "gemini-2.5-flash"))
    embedding_model: str = field(default_factory=lambda: _get_env("YEWLO_EMBED_MODEL", "models/gemini-embedding-001"))

    # --- Retrieval tuning ---
    faq_top_k: int = int(_get_env("YEWLO_FAQ_TOP_K", "3"))
    faq_similarity_threshold: float = float(_get_env("YEWLO_FAQ_THRESHOLD", "0.55"))
    doc_top_k: int = int(_get_env("YEWLO_DOC_TOP_K", "4"))
    doc_similarity_threshold: float = float(_get_env("YEWLO_DOC_THRESHOLD", "0.45"))

    # --- Chunking ---
    chunk_size: int = int(_get_env("YEWLO_CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(_get_env("YEWLO_CHUNK_OVERLAP", "150"))

    # --- Uploads ---
    max_file_size_mb: int = int(_get_env("YEWLO_MAX_FILE_MB", "20"))
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")

    # --- Paths ---
    faq_excel_file: str = field(default_factory=lambda: _get_env("YEWLO_FAQ_EXCEL", "nlc_faq.xlsx"))
    faq_embeddings_cache: Path = CACHE_DIR / "faq_embeddings.pkl"
    upload_dir: Path = UPLOAD_DIR
    vector_store_dir: Path = VECTOR_STORE_DIR


config = AppConfig()
