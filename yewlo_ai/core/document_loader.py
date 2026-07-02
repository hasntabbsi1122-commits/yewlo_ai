"""
Document loading and text extraction.

Each loader takes a file path and returns plain text. The registry at the
bottom makes it easy to add new formats later without touching the rest
of the pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from core.errors import DocumentParsingError, FileTooLargeError, UnsupportedFileTypeError, logger


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001 - a single bad page shouldn't kill the upload
            logger.warning("Failed to extract text from page %s of %s: %s", page_number, path.name, exc)
    text = "\n".join(pages).strip()
    if not text:
        raise DocumentParsingError(
            f"No extractable text found in '{path.name}'. It may be a scanned/image-only PDF."
        )
    return text


def _load_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip(" |"):
                paragraphs.append(row_text)
    text = "\n".join(paragraphs).strip()
    if not text:
        raise DocumentParsingError(f"No extractable text found in '{path.name}'.")
    return text


def _load_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = path.read_text(encoding=encoding).strip()
            if not text:
                raise DocumentParsingError(f"'{path.name}' is empty.")
            return text
        except UnicodeDecodeError:
            continue
    raise DocumentParsingError(f"Could not decode '{path.name}' with any supported encoding.")


_LOADERS: dict[str, Callable[[Path], str]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
}


def validate_upload(filename: str, size_bytes: int, max_size_mb: int, allowed_extensions: tuple[str, ...]) -> str:
    """Validate an upload before it touches disk. Returns the lowercase extension."""
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        raise UnsupportedFileTypeError(
            f"'{ext or 'unknown'}' files are not supported. Allowed types: {', '.join(allowed_extensions)}"
        )
    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileTooLargeError(f"'{filename}' is {size_bytes / (1024 * 1024):.1f} MB, over the {max_size_mb} MB limit.")
    return ext


def load_document(path: Path) -> str:
    """Extract plain text from a supported document."""
    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFileTypeError(f"No loader registered for '{ext}' files.")
    try:
        return loader(path)
    except (DocumentParsingError, UnsupportedFileTypeError):
        raise
    except Exception as exc:  # noqa: BLE001 - convert any parser-library error into our own type
        raise DocumentParsingError(f"Failed to parse '{path.name}': {exc}") from exc
