"""
document_processor.py
─────────────────────
Handles everything related to reading uploaded files, extracting text,
splitting into chunks, and building the FAISS vector store.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import io
from typing import List

# ── Third-party ───────────────────────────────────────────────────────────────
import docx
import pdfplumber
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Internal ──────────────────────────────────────────────────────────────────
from config import CHUNK_OVERLAP, CHUNK_SIZE, DEBUG, MAX_FILE_SIZE_MB
from model_loaders import load_embeddings


# ── PDF helpers ───────────────────────────────────────────────────────────────

def _words_to_text(words: list) -> str:
    """Convert a list of pdfplumber word dicts to a plain-text string."""
    lines: dict = {}
    for w in words:
        key = round(w["top"] / 5)
        lines.setdefault(key, []).append(w["text"])
    return "\n".join(" ".join(lines[k]) for k in sorted(lines))


def extract_text_from_page(page) -> str:
    """
    Extract text from a single pdfplumber page.
    Handles both single-column and two-column layouts.
    """
    words = page.extract_words(x_tolerance=3, y_tolerance=3, keep_blank_chars=False)
    if not words:
        return ""

    page_width  = page.width
    left_words  = [w for w in words if w["x1"] <= page_width * 0.55]
    right_words = [w for w in words if w["x0"] >= page_width * 0.45]

    is_two_column = (
        len(left_words) > 10
        and len(right_words) > 10
        and len(left_words) / max(len(words), 1) < 0.85
    )

    if is_two_column:
        left_words.sort(key=lambda w: (round(w["top"] / 5), w["x0"]))
        right_words.sort(key=lambda w: (round(w["top"] / 5), w["x0"]))
        return _words_to_text(left_words) + "\n" + _words_to_text(right_words)

    words.sort(key=lambda w: (round(w["top"] / 5), w["x0"]))
    return _words_to_text(words)


# ── File readers ──────────────────────────────────────────────────────────────

def _read_pdf(uploaded_file) -> str:
    text = ""
    with pdfplumber.open(uploaded_file) as pdf_file:
        for page_num, page in enumerate(pdf_file.pages):
            page_text = extract_text_from_page(page)
            if DEBUG:
                print(f"[PDF] {uploaded_file.name} — Page {page_num + 1}: {len(page_text)} chars")
            text += page_text + "\n\n"
    return text


def _read_txt(uploaded_file) -> str:
    raw = uploaded_file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if DEBUG:
        print(f"[TXT] {uploaded_file.name}: {len(text)} chars")
    return text


def _read_docx(uploaded_file) -> str:
    doc = docx.Document(io.BytesIO(uploaded_file.read()))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                paragraphs.append(row_text)
    text = "\n".join(paragraphs)
    if DEBUG:
        print(f"[DOCX] {uploaded_file.name}: {len(text)} chars")
    return text


# ── Public API ────────────────────────────────────────────────────────────────

def get_file_text(uploaded_files) -> str:
    """
    Extract and concatenate text from all uploaded files.

    Each file's content is prefixed with a ``[SOURCE: <filename>]`` tag so
    that downstream chunks carry source metadata.

    Skips files that are:
      - too large (> MAX_FILE_SIZE_MB)
      - unsupported format
      - produce no extractable text
    """
    all_text = ""
    for uploaded_file in uploaded_files:
        size_mb = uploaded_file.size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            st.warning(
                f"⚠️ Skipped {uploaded_file.name} — "
                f"file exceeds {MAX_FILE_SIZE_MB} MB limit ({size_mb:.1f} MB)."
            )
            continue

        filename = uploaded_file.name.lower()
        file_text = ""
        try:
            if filename.endswith(".pdf"):
                file_text = _read_pdf(uploaded_file)
            elif filename.endswith(".txt"):
                file_text = _read_txt(uploaded_file)
            elif filename.endswith(".docx"):
                file_text = _read_docx(uploaded_file)
            else:
                st.warning(f"⚠️ Skipped unsupported file: {uploaded_file.name} (PDF, TXT, DOCX only).")
                continue

            if not file_text.strip():
                st.warning(
                    f"⚠️ No text could be extracted from {uploaded_file.name}. "
                    "It may be a scanned image."
                )
                continue

            all_text += f"[SOURCE: {uploaded_file.name}]\n{file_text}\n\n"

        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] Failed to read {uploaded_file.name}: {e}")
            st.warning(f"⚠️ Could not read {uploaded_file.name}: {e}")

    return all_text


def get_text_chunks(text: str) -> List[str]:
    """Split raw text into overlapping chunks suitable for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_text(text)
    if DEBUG:
        print(f"[Chunking] Total chunks: {len(chunks)}")
    return chunks


def get_vectorstore(text_chunks: List[str]) -> FAISS:
    """Embed text chunks and build a FAISS vector store."""
    embeddings = load_embeddings()
    return FAISS.from_texts(texts=text_chunks, embedding=embeddings)


def debug_search_chunks(vectorstore, query: str, top_n: int = 20) -> None:
    """Print raw FAISS similarity results — useful for verifying extraction quality."""
    if not DEBUG:
        return
    results = vectorstore.similarity_search_with_score(query, k=top_n)
    print(f"\n{'=' * 60}")
    print(f"🔎 RAW FAISS top-{top_n} for: '{query}'")
    for i, (doc, score) in enumerate(results):
        print(f"\n[{i + 1}] FAISS score: {score:.4f}")
        print(doc.page_content[:400])
    print("=" * 60)
