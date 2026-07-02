"""Custom exceptions and a shared logger for YEWLO AI."""
import logging
import sys

logger = logging.getLogger("yewlo_ai")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class YewloError(Exception):
    """Base exception for all YEWLO AI errors."""


class UnsupportedFileTypeError(YewloError):
    """Raised when a user uploads a file type we don't support."""


class FileTooLargeError(YewloError):
    """Raised when an uploaded file exceeds the configured size limit."""


class DocumentParsingError(YewloError):
    """Raised when a document can't be parsed into text."""


class EmbeddingError(YewloError):
    """Raised when the embedding API fails."""


class GenerationError(YewloError):
    """Raised when the LLM generation call fails."""
