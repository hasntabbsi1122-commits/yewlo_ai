# YEWLO AI

A document-grounded question-answering assistant built with Retrieval-Augmented Generation (RAG). Upload a PDF, DOCX, TXT, or Markdown file and ask questions about it — answers are generated strictly from the content you provide, not from the model's general knowledge.

## Overview

Most chatbots answer from whatever the underlying model happens to know, which makes them unreliable for anything tied to a specific document: a contract, a policy, a report, a research paper. YEWLO AI addresses this by retrieving relevant passages from the uploaded file before generating a response, and by refusing to answer when nothing relevant is found rather than guessing.

The system runs as a Streamlit application backed by a Gemini embedding and generation model, with a FAISS vector index built per session from the documents a user uploads.

## How it works

```
Upload → Text Extraction → Chunking → Embedding → FAISS Index → Retrieval → Generation
```

1. **Text extraction** — PDF, DOCX, TXT, and Markdown files are parsed into plain text.
2. **Chunking** — text is split into overlapping, paragraph/sentence-aware segments so context isn't cut mid-thought.
3. **Embedding** — each chunk is embedded using a Gemini embedding model.
4. **Indexing** — embeddings are stored in a FAISS cosine-similarity index, scoped to the current session.
5. **Retrieval** — a user's question is embedded and matched against the index to pull the most relevant chunks.
6. **Generation** — the retrieved chunks are passed to the generation model as context, with an explicit instruction not to answer from outside that context. If the top match falls below a similarity threshold, the app returns a fixed "not found in the uploaded documents" response instead of generating an answer.

## Project structure

```
yewlo_ai/
├── app.py                   # Streamlit application
├── config.py                 # Configuration, loaded from environment variables
├── requirements.txt
├── .env.example
├── core/
│   ├── document_loader.py    # File parsing and upload validation
│   ├── text_splitter.py      # Chunking logic
│   ├── embeddings.py         # Embedding calls with retry handling
│   ├── vector_store.py       # FAISS index wrapper
│   ├── rag_pipeline.py       # End-to-end retrieval and generation pipeline
│   └── errors.py             # Custom exceptions and logging
└── data/
    ├── uploads/               # Uploaded files (excluded from version control)
    └── vector_store/          # Reserved for persisted indexes
```

Adding support for a new file format requires a single loader function in `core/document_loader.py`; no other module needs to change. Swapping the embedding or generation provider is isolated to `core/embeddings.py` and the model calls in `core/rag_pipeline.py`.

## Key design decisions

- **Grounded answers only.** A similarity threshold gates generation — if retrieval doesn't return a confident match, the app says so instead of producing a plausible-sounding but unsupported answer.
- **Per-chunk fault tolerance.** A single malformed or unembeddable chunk is skipped and logged rather than failing the entire document.
- **Typed exceptions.** Document parsing, validation, and generation errors are raised as distinct exception types and surfaced to the user, instead of being swallowed by a generic `except Exception`.
- **Session-scoped state.** Each session gets its own vector index, so uploads and answers from one user session never leak into another.

## Setup

Requires Python 3.10+.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env` to a valid Gemini API key. The application will not start without it.

3. Run locally:
   ```bash
   streamlit run app.py
   ```
   Streamlit will print a local URL (typically `http://localhost:8501`).

## Configuration reference

All runtime settings are read from environment variables via `config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — (required) | Gemini API key |
| `YEWLO_GEN_MODEL` | `gemini-2.5-flash` | Generation model |
| `YEWLO_EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `YEWLO_DOC_TOP_K` | `4` | Chunks retrieved per query |
| `YEWLO_DOC_THRESHOLD` | `0.45` | Minimum cosine similarity required before answering |
| `YEWLO_CHUNK_SIZE` | `1000` | Chunk size, in characters |
| `YEWLO_CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks, in characters |
| `YEWLO_MAX_FILE_MB` | `20` | Maximum upload size |

## Deployment

**Docker**
```bash
docker build -t yewlo-ai .
docker run -p 8501:8501 --env-file .env yewlo-ai
```

**Streamlit Community Cloud**
1. Push the repository to GitHub (`.env` and uploaded/cached data are excluded via `.gitignore`).
2. Create a new app pointing at `app.py`.
3. Add `GEMINI_API_KEY` under the app's Secrets settings.

**Any other host** (Render, Railway, EC2, etc.): set `GEMINI_API_KEY` as an environment variable and run:
```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Notes

- API keys are read exclusively from environment variables and are never hardcoded.
- Uploads are validated by file extension and size before being written to disk or parsed.
- This project currently uses `google-generativeai`, which is in maintenance mode upstream. Migrating to `google-genai` is planned; the change is isolated to `core/embeddings.py` and `core/rag_pipeline.py`.

## License

Add a license file appropriate for your use case (MIT, Apache 2.0, or similar) if you intend for others to reuse this code.
- `.env`, uploaded files, and embedding caches are excluded from version control via `.gitignore`.
