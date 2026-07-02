# YEWLO AI

A production-ready RAG assistant with two modes:

- **FAQ Assistant** — answers questions from a curated FAQ spreadsheet (the original chatbot, rebranded and hardened).
- **Document Chat** — upload your own PDF, DOCX, TXT, or Markdown files and ask questions answered *only* from those files. If the answer isn't in your documents, it says so instead of guessing.

---

## ⚠️ Before you do anything: rotate your API key

The original project had a real Gemini API key hardcoded as a fallback value in the source file. That key has been **removed** from this codebase — the app now refuses to start without `GEMINI_API_KEY` set via environment variable. Because that key was exposed in a shared file, **treat it as compromised and generate a new one** at https://aistudio.google.com/apikey, then use the new key below.

---

## Architecture

```
Document Loader → Text Splitter → Embedding Model → Vector Store (FAISS) → Retriever → LLM Generation
```

```
yewlo_ai/
├── app.py                  # Streamlit UI (both modes)
├── config.py                # Central configuration, loads .env
├── requirements.txt
├── .env.example
├── nlc_faq.xlsx             # (you provide) FAQ source spreadsheet
├── core/
│   ├── document_loader.py   # PDF / DOCX / TXT / MD text extraction + upload validation
│   ├── text_splitter.py     # Paragraph/sentence-aware chunking with overlap
│   ├── embeddings.py        # Gemini embedding wrapper with retries
│   ├── vector_store.py      # FAISS cosine-similarity index
│   ├── rag_pipeline.py      # Document RAG orchestration
│   ├── faq_engine.py        # FAQ RAG orchestration (original chatbot logic)
│   └── errors.py            # Shared exceptions + logger
└── data/
    ├── uploads/              # Uploaded files land here (gitignored)
    ├── cache/                # FAQ embedding cache (gitignored)
    └── vector_store/         # Reserved for persisted indexes (gitignored)
```

The pipeline is modular by design: to support a new file type, add one function to `core/document_loader.py`'s loader registry — nothing else needs to change. To swap embedding/LLM providers, only `core/embeddings.py` and the `genai.GenerativeModel` calls need updating.

## What changed from the original project

- **Branding**: renamed from "NLC" to "YEWLO AI" everywhere (title, header, chat, sidebar, footer, config). The FAQ mode still refers to National Logistics Corporation as the *organization the FAQ is about*, since that's factual content, not the app's name.
- **Removed the hardcoded API key** and made `GEMINI_API_KEY` a required environment variable.
- **New Document Chat mode**: full upload → chunk → embed → FAISS index → retrieve → generate pipeline, isolated per session, with a hard "I could not find relevant information in the uploaded documents" fallback when retrieval confidence is low.
- **Yellow & white UI theme**, chat-style interface (typing indicator, chat bubbles, auto-scroll via `st.chat_message`), upload progress, per-file status, clear-chat and reset-documents controls, empty states, and mobile-responsive banner.
- **Reliability**: upload validation (type/size), retry logic on embedding calls, per-chunk failure tolerance (one bad chunk doesn't kill the whole document), structured logging, and typed custom exceptions instead of bare `except Exception` swallowing errors silently.
- **Code quality**: split the original single 250-line script into a modular package with type hints, docstrings, and no duplicated logic between the FAQ and document flows (both share `core/embeddings.py`).

## Setup

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your API key**:
   ```bash
   cp .env.example .env
   # then edit .env and set GEMINI_API_KEY=<your new key>
   ```

3. **Add your FAQ spreadsheet** (for FAQ Assistant mode): place `nlc_faq.xlsx` in the project root with `Question` and `Answer` columns, or point `YEWLO_FAQ_EXCEL` in `.env` to a different filename/path.

4. **Run locally**:
   ```bash
   streamlit run app.py
   ```
   Open the URL Streamlit prints (typically http://localhost:8501).

## Deployment

**Streamlit Community Cloud**
1. Push this repo to GitHub (the `.gitignore` already excludes `.env` and uploaded/cached data).
2. Create a new app pointing at `app.py`.
3. In the app's "Secrets" settings, add:
   ```toml
   GEMINI_API_KEY = "your-new-key"
   ```

**Docker / any container host**
```bash
docker build -t yewlo-ai .
docker run -p 8501:8501 --env-file .env yewlo-ai
```
(Add a `Dockerfile` with a `python:3.11-slim` base, `pip install -r requirements.txt`, and `CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]` if you need containerized deployment — the app itself has no other infrastructure dependencies.)

**Any other host (Render, Railway, EC2, etc.)**: set `GEMINI_API_KEY` as an environment variable and run `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Configuration reference

All tunables live in `.env` (see `.env.example`) and are read once at startup via `config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — (required) | Gemini API key |
| `YEWLO_GEN_MODEL` | `gemini-2.5-flash` | Generation model |
| `YEWLO_EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `YEWLO_FAQ_TOP_K` / `YEWLO_DOC_TOP_K` | `3` / `4` | Chunks retrieved per query |
| `YEWLO_FAQ_THRESHOLD` / `YEWLO_DOC_THRESHOLD` | `0.55` / `0.45` | Minimum cosine similarity before answering |
| `YEWLO_CHUNK_SIZE` / `YEWLO_CHUNK_OVERLAP` | `1000` / `150` | Document chunking (characters) |
| `YEWLO_MAX_FILE_MB` | `20` | Max upload size |
| `YEWLO_FAQ_EXCEL` | `nlc_faq.xlsx` | Path to the FAQ spreadsheet |

## Known upstream note

`google-generativeai` (used here, same as the original project) is Google's deprecated SDK — it still works but no longer receives updates. When you have time, consider migrating to `google-genai`; the swap is isolated to `core/embeddings.py`, `core/faq_engine.py`, and `core/rag_pipeline.py`.

## Security notes

- API keys are only ever read from environment variables — never hardcoded.
- Uploads are validated by extension and size before being written to disk or parsed.
- Malformed documents (empty PDFs, corrupt files) raise a typed error and are reported per-file without crashing the app or other uploads in the same batch.
- `.env`, uploaded files, and embedding caches are excluded from version control via `.gitignore`.
