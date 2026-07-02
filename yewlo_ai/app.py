"""
YEWLO Space AI — Streamlit entry point.

Single mode: Document Chat — upload PDFs/DOCX/TXT/MD and ask questions
grounded only in those files (full RAG pipeline).

NOTE: This file is a UI redesign only. Backend logic (ingestion, retrieval,
generation, session state shape) is unchanged from the working version.
"""
from __future__ import annotations

from pathlib import Path

import google.generativeai as genai
import streamlit as st

from config import config
from core.document_loader import validate_upload
from core.errors import YewloError
from core.rag_pipeline import DocumentRAGPipeline

genai.configure(api_key=config.gemini_api_key)

# UI-only brand text — does not touch config.py or business logic.
BRAND_NAME = "YEWLO Space AI"
BRAND_TAGLINE = "Grounded in your documents"

st.set_page_config(page_title=f"{BRAND_NAME}", page_icon="✦", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --yw-bg: #FFFCF4;
    --yw-surface: #FFFFFF;
    --yw-yellow: #FFDD7A;
    --yw-yellow-deep: #E0A315;
    --yw-ink: #241F0F;
    --yw-stone: #8B8368;
    --yw-line: #F0E6C4;
    --yw-user-bubble: #FFE9A8;
    --yw-danger: #B3441E;
    --font-display: 'Fraunces', Georgia, serif;
    --font-body: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', 'SF Mono', Consolas, monospace;
}

html, body, .stApp { background-color: var(--yw-bg); font-family: var(--font-body); color: var(--yw-ink); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 880px; }

/* ---- Header ---- */
.yw-header {
    display: flex; align-items: center; gap: 14px;
    padding-bottom: 22px; margin-bottom: 26px;
    border-bottom: 1px solid var(--yw-line);
}
.yw-mark {
    width: 38px; height: 38px; border-radius: 10px;
    background: var(--yw-yellow);
    display: flex; align-items: center; justify-content: center;
    font-family: var(--font-display); font-weight: 600; font-size: 19px;
    color: var(--yw-ink); flex-shrink: 0;
}
.yw-header-text h1 {
    font-family: var(--font-display); font-weight: 600; font-size: 22px;
    margin: 0; letter-spacing: -0.01em; color: var(--yw-ink);
}
.yw-header-text p {
    font-family: var(--font-mono); font-size: 10.5px; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--yw-stone); margin: 2px 0 0 0;
}

/* ---- Welcome screen ---- */
.yw-welcome { padding: 40px 0 8px 0; animation: yw-rise 0.5s ease-out; }
.yw-welcome h2 {
    font-family: var(--font-display); font-weight: 500; font-size: 34px;
    letter-spacing: -0.015em; color: var(--yw-ink); margin: 0 0 10px 0; max-width: 520px;
}
.yw-welcome p { color: var(--yw-stone); font-size: 15px; margin: 0 0 30px 0; max-width: 480px; }

/* ---- Suggestion cards (rendered via st.button, restyled) ---- */
div[data-testid="column"] div.stButton > button {
    background: var(--yw-surface) !important;
    border: 1px solid var(--yw-line) !important;
    border-radius: 12px !important;
    color: var(--yw-ink) !important;
    text-align: left !important;
    padding: 16px 18px !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
    box-shadow: 0 1px 2px rgba(36,31,15,0.03) !important;
    height: auto !important;
    white-space: normal !important;
    transition: border-color 0.15s ease, transform 0.15s ease !important;
}
div[data-testid="column"] div.stButton > button:hover {
    border-color: var(--yw-yellow-deep) !important;
    transform: translateY(-1px);
    background: var(--yw-surface) !important;
    color: var(--yw-ink) !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: var(--yw-surface); border-right: 1px solid var(--yw-line);
}
section[data-testid="stSidebar"] .yw-side-brand {
    font-family: var(--font-display); font-weight: 600; font-size: 17px; color: var(--yw-ink);
}
section[data-testid="stSidebar"] .yw-side-caption {
    font-size: 12.5px; color: var(--yw-stone); line-height: 1.5;
}
section[data-testid="stSidebar"] .yw-side-label {
    font-family: var(--font-mono); font-size: 10px; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--yw-stone); margin: 18px 0 8px 0;
}

/* ---- File uploader reskin (drag & drop card) ---- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--yw-bg) !important;
    border: 1.5px dashed var(--yw-line) !important;
    border-radius: 12px !important;
    transition: border-color 0.15s ease, background 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--yw-yellow-deep) !important;
    background: #FFF9EA !important;
}

/* ---- Document chips ---- */
.yw-doc-chip {
    display: flex; align-items: center; gap: 6px;
    background: var(--yw-bg); border: 1px solid var(--yw-line);
    border-radius: 8px; padding: 6px 10px; margin-bottom: 6px;
    font-size: 12.5px; color: var(--yw-ink);
}
.yw-doc-chip .ext {
    font-family: var(--font-mono); font-size: 9.5px; letter-spacing: 0.03em;
    color: var(--yw-yellow-deep); background: var(--yw-yellow);
    padding: 1px 5px; border-radius: 4px; text-transform: uppercase;
}

/* ---- Chat messages ---- */
[data-testid="stChatMessage"] { background: transparent; padding: 4px 0; }
[data-testid="stChatMessageContent"] { font-size: 14.5px; }

.yw-msg-user {
    background: var(--yw-user-bubble); color: var(--yw-ink);
    border-radius: 16px 16px 4px 16px; padding: 12px 16px;
    font-size: 14.5px; line-height: 1.55; display: inline-block; max-width: 100%;
}
.yw-msg-assistant {
    position: relative;
    background: var(--yw-surface); border: 1px solid var(--yw-line);
    border-radius: 4px 16px 16px 16px; padding: 14px 18px 14px 20px;
    font-size: 14.5px; line-height: 1.6; color: var(--yw-ink);
    box-shadow: 0 1px 3px rgba(36,31,15,0.04);
    animation: yw-rise 0.3s ease-out;
}
.yw-msg-assistant::before {
    content: ""; position: absolute; left: 0; top: 6px; bottom: 6px; width: 3px;
    background: var(--yw-yellow-deep); border-radius: 3px;
    animation: yw-grow 0.4s ease-out;
    transform-origin: top;
}
.yw-msg-fallback::before { background: var(--yw-line); }
.yw-msg-fallback { color: var(--yw-stone); }

/* ---- Source chips ---- */
.yw-sources { margin-top: 10px; padding-left: 20px; display: flex; flex-wrap: wrap; gap: 6px; }
.yw-source-chip {
    font-family: var(--font-mono); font-size: 10.5px; color: var(--yw-yellow-deep);
    background: #FFF9EA; border: 1px solid var(--yw-line);
    padding: 3px 9px; border-radius: 999px;
}

/* ---- Typing indicator ---- */
.yw-typing { display: flex; gap: 4px; padding: 6px 2px; }
.yw-typing span {
    width: 6px; height: 6px; border-radius: 50%; background: var(--yw-yellow-deep);
    animation: yw-bounce 1.1s infinite ease-in-out;
}
.yw-typing span:nth-child(2) { animation-delay: 0.15s; }
.yw-typing span:nth-child(3) { animation-delay: 0.3s; }

/* ---- Empty states ---- */
.yw-empty { text-align: center; padding: 44px 20px; color: var(--yw-stone); }
.yw-empty .icon { font-size: 30px; margin-bottom: 8px; opacity: 0.7; }
.yw-empty .msg { font-size: 13.5px; }

/* ---- Inputs / buttons / status / progress ---- */
div.stChatInput textarea, div.stChatInput input {
    border-radius: 12px !important; border: 1.5px solid var(--yw-line) !important;
    background: var(--yw-surface) !important;
}
div.stButton > button {
    background: var(--yw-yellow) !important; color: var(--yw-ink) !important;
    border-radius: 9px !important; font-weight: 600 !important; border: none !important;
    padding: 8px 16px !important; font-size: 13px !important;
    transition: transform 0.15s ease, background 0.15s ease !important;
}
div.stButton > button:hover { background: var(--yw-yellow-deep) !important; transform: translateY(-1px); }

[data-testid="stStatusWidget"], [data-testid="stStatus"] {
    border-radius: 10px !important; border: 1px solid var(--yw-line) !important;
    background: var(--yw-surface) !important;
}
.stProgress > div > div > div > div { background: var(--yw-yellow-deep) !important; }

@keyframes yw-bounce { 0%, 80%, 100% { transform: translateY(0); opacity: 0.5; } 40% { transform: translateY(-5px); opacity: 1; } }
@keyframes yw-rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
@keyframes yw-grow { from { transform: scaleY(0); } to { transform: scaleY(1); } }

@media (prefers-reduced-motion: reduce) {
    .yw-welcome, .yw-msg-assistant, .yw-typing span, .yw-msg-assistant::before { animation: none !important; }
}

@media (max-width: 640px) {
    .yw-welcome h2 { font-size: 26px; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Session state (unchanged shape — only 'pending_question' added for
# suggestion-card clicks, needed to route them into the same answer path
# as st.chat_input)
# ----------------------------------------------------------------------------
if "doc_pipeline" not in st.session_state:
    st.session_state.doc_pipeline = DocumentRAGPipeline(config)
if "doc_chat_history" not in st.session_state:
    st.session_state.doc_chat_history = []
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def render_typing_indicator(placeholder):
    placeholder.markdown(
        '<div class="yw-typing"><span></span><span></span><span></span></div>',
        unsafe_allow_html=True,
    )


def render_answer_card(text: str, ok: bool):
    css_class = "yw-msg-assistant" if ok else "yw-msg-assistant yw-msg-fallback"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)


SUGGESTIONS = [
    ("Summarize this", "Give me a summary of the key points across my uploaded documents."),
    ("Find a figure", "What numbers, dates, or figures are mentioned in these documents?"),
    ("Compare sections", "Are there any inconsistencies or differences between the documents?"),
    ("Ask a question", "What is this document mainly about?"),
]

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="yw-side-brand">✦ {BRAND_NAME}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="yw-side-caption">{BRAND_TAGLINE}. Answers are retrieved from your '
        f'uploaded files only — nothing is generated outside that context.</p>',
        unsafe_allow_html=True,
    )

    if st.button("+ New chat", use_container_width=True):
        st.session_state.doc_chat_history = []
        st.rerun()

    st.markdown('<div class="yw-side-label">Documents</div>', unsafe_allow_html=True)
    if st.session_state.doc_pipeline.indexed_sources:
        for name in st.session_state.doc_pipeline.indexed_sources:
            ext = Path(name).suffix.lstrip(".").upper() or "FILE"
            st.markdown(
                f'<div class="yw-doc-chip"><span class="ext">{ext}</span>{name}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<p class="yw-side-caption">No documents indexed yet.</p>', unsafe_allow_html=True
        )

    if st.session_state.doc_pipeline.indexed_sources:
        if st.button("Clear documents", use_container_width=True):
            st.session_state.doc_pipeline.reset()
            st.session_state.ingested_files = set()
            st.session_state.doc_chat_history = []
            st.rerun()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="yw-header">
        <div class="yw-mark">Y</div>
        <div class="yw-header-text">
            <h1>{BRAND_NAME}</h1>
            <p>{BRAND_TAGLINE}</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Upload
# ----------------------------------------------------------------------------
with st.expander("Upload documents", expanded=not st.session_state.doc_pipeline.has_documents):
    uploaded_files = st.file_uploader(
        "Drop PDF, DOCX, TXT, or Markdown files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        new_files = [f for f in uploaded_files if f.name not in st.session_state.ingested_files]
        if new_files:
            for uploaded in new_files:
                file_bytes = uploaded.getvalue()
                status = st.status(f"Processing '{uploaded.name}'...", expanded=True)
                try:
                    validate_upload(
                        uploaded.name, len(file_bytes), config.max_file_size_mb, config.allowed_extensions
                    )
                    dest = config.upload_dir / uploaded.name
                    dest.write_bytes(file_bytes)

                    progress = st.progress(0, text="Embedding document chunks...")

                    def _on_progress(done, total):
                        progress.progress(done / total, text=f"Embedding chunks... ({done}/{total})")

                    result = st.session_state.doc_pipeline.ingest_file(dest, on_progress=_on_progress)
                    progress.empty()

                    st.session_state.ingested_files.add(uploaded.name)
                    status.update(
                        label=f"'{uploaded.name}' indexed — {result.chunks_added} chunks ready"
                        + (f", {result.chunks_failed} skipped" if result.chunks_failed else ""),
                        state="complete",
                        expanded=False,
                    )
                except YewloError as exc:
                    status.update(label=f"'{uploaded.name}' failed: {exc}", state="error", expanded=True)
                except Exception as exc:  # noqa: BLE001
                    status.update(label=f"'{uploaded.name}' failed unexpectedly: {exc}", state="error", expanded=True)

# ----------------------------------------------------------------------------
# Welcome screen (shown before the first message)
# ----------------------------------------------------------------------------
if not st.session_state.doc_chat_history:
    st.markdown(
        """
        <div class="yw-welcome">
            <h2>Ask your documents anything.</h2>
            <p>Upload a file above, then ask questions grounded strictly in what you uploaded.
            No outside knowledge, no guessing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(2)
    for i, (title, prompt) in enumerate(SUGGESTIONS):
        with cols[i % 2]:
            if st.button(f"{title}\n\n{prompt}", key=f"suggestion_{i}", use_container_width=True):
                st.session_state.pending_question = prompt
                st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Chat history
# ----------------------------------------------------------------------------
for turn in st.session_state.doc_chat_history:
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.markdown(f'<div class="yw-msg-user">{turn["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(turn["content"])

if st.session_state.doc_chat_history:
    pass  # history already rendered above
elif st.session_state.doc_pipeline.has_documents:
    st.markdown(
        """
        <div class="yw-empty">
            <div class="icon">📄</div>
            <div class="msg">Your documents are indexed. Ask a question below, or pick a suggestion above.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Question input — from chat box or a clicked suggestion card
# ----------------------------------------------------------------------------
typed_question = st.chat_input("Ask a question about your uploaded documents...")
question = typed_question or st.session_state.pending_question
st.session_state.pending_question = None

if question:
    if not st.session_state.doc_pipeline.has_documents:
        st.warning("Please upload at least one document before asking a question.")
    else:
        st.session_state.doc_chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(f'<div class="yw-msg-user">{question}</div>', unsafe_allow_html=True)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            render_typing_indicator(placeholder)
            try:
                answer_text, retrieved = st.session_state.doc_pipeline.answer(question)
                is_fallback = answer_text.strip() == "I could not find relevant information in the uploaded documents."
                placeholder.empty()
                render_answer_card(answer_text, ok=not is_fallback)
                if retrieved and not is_fallback:
                    chips = "".join(
                        f'<span class="yw-source-chip">{r.chunk.source} · {r.score:.2f}</span>'
                        for r in retrieved
                    )
                    st.markdown(f'<div class="yw-sources">{chips}</div>', unsafe_allow_html=True)
                    with st.expander("View retrieved context"):
                        for r in retrieved:
                            st.markdown(f"**Source:** {r.chunk.source}  \n**Score:** {r.score:.3f}")
                            st.markdown(r.chunk.text[:500] + ("..." if len(r.chunk.text) > 500 else ""))
                            st.markdown("---")
            except YewloError as exc:
                placeholder.empty()
                st.error(str(exc))
                answer_text = f"Error: {exc}"
            except Exception as exc:  # noqa: BLE001
                placeholder.empty()
                st.error(f"Unexpected error: {exc}")
                answer_text = f"Error: {exc}"

        st.session_state.doc_chat_history.append({"role": "assistant", "content": answer_text})
        st.rerun()

st.markdown(
    f"""
    <br><br>
    <div style='text-align: center; color: var(--yw-stone); font-size: 12px; font-family: var(--font-mono);'>
    {BRAND_NAME}
    </div>
    """,
    unsafe_allow_html=True,
)