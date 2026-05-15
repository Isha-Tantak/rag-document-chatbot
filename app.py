"""
app.py
──────
Streamlit entry point.  Wires together the UI and delegates all business
logic to the dedicated modules:

    config              — constants / tuneable parameters
    model_loaders       — cached ML model singletons
    document_processor  — file reading, chunking, vector store creation
    retriever           — FAISS + CrossEncoder reranking retriever
    chain               — LangChain RAG pipeline builder
    chat_handler        — question/answer orchestration & retry logic
    callbacks           — LangChain token-usage callback
    htmlTemplates       — HTML/CSS chat bubble templates
"""

# ── Third-party ───────────────────────────────────────────────────────────────
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

# ── Internal modules ──────────────────────────────────────────────────────────
from auth_ui import render_auth_page
from chain import get_conversation_chain
from chat_handler import handle_userinput
from document_processor import debug_search_chunks, get_file_text, get_text_chunks, get_vectorstore
from firebase_auth import ensure_valid_token
from htmlTemplates import bot_template, css, user_template


# ── Session state initialisation ─────────────────────────────────────────────

_SESSION_DEFAULTS: dict = {
    "user":         None,   # populated by Firebase auth
    "conversation": None,
    "chat_history": [],
    "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
}


def _init_session_state() -> None:
    for key, default in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        # ── Signed-in user info + sign-out ────────────────────────────────────
        user = st.session_state.get("user")
        if user:
            st.markdown(f"👤 **{user['display_name']}**")
            st.caption(user["email"])
            if st.button("Sign Out", use_container_width=True):
                # Wipe the entire session so no RAG state leaks to next user
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
            st.divider()

        st.subheader("Your documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT or DOCX files and click Process",
            accept_multiple_files=True,
            type=["pdf", "txt", "docx"],
        )

        if st.button("Process"):
            if not uploaded_files:
                st.error("❌ No files uploaded. Please upload at least one file.")
                return

            with st.spinner("Processing…"):
                try:
                    raw_text = get_file_text(uploaded_files)

                    if not raw_text.strip():
                        st.error("❌ No text could be extracted from the uploaded files.")
                        return

                    text_chunks = get_text_chunks(raw_text)
                    if not text_chunks:
                        st.error("❌ Could not split document into chunks.")
                        return

                    vectorstore = get_vectorstore(text_chunks)
                    debug_search_chunks(vectorstore, "universities mentioned")

                    st.session_state.conversation = get_conversation_chain(vectorstore)
                    st.session_state.chat_history = []
                    st.session_state.token_usage  = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    }

                    st.success(
                        f"✅ Processed {len(text_chunks)} chunks from "
                        f"{len(uploaded_files)} file(s). You can now ask questions."
                    )
                    st.rerun()

                except Exception as e:  # noqa: BLE001
                    print(f"[ERROR] Processing failed: {e}")
                    st.error(f"❌ Failed to process documents: {e}")


# ── Main chat area ────────────────────────────────────────────────────────────

def _render_chat() -> None:
    if st.session_state.conversation is None:
        st.info("📂 Upload and process your documents from the sidebar to get started.")
        return

    user_question = st.text_input("Ask a question about your documents:")
    if user_question:
        handle_userinput(user_question)

    if st.session_state.chat_history:
        for message in st.session_state.chat_history:
            if isinstance(message, HumanMessage):
                st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
            else:
                st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)

        tu = st.session_state.token_usage
        st.info(
            f"📊 **Token Usage (session total)** — "
            f"Input: {tu['input_tokens']} | "
            f"Output: {tu['output_tokens']} | "
            f"Total: {tu['total_tokens']}"
        )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Chat with your Documents", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    _init_session_state()

    # ── Auth gate ─────────────────────────────────────────────────────────────
    user = st.session_state.get("user")

    if not user:
        # No session → show login / signup
        render_auth_page()
        st.stop()   # <-- hard stop: nothing below runs without auth

    # ── Token refresh (handles long idle / back-button returning to expired session)
    try:
        st.session_state.user = ensure_valid_token(user)
    except ValueError:
        # Refresh token is invalid or revoked → force re-login
        st.warning("⚠️ Your session has expired. Please sign in again.")
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    # ── Authenticated app ─────────────────────────────────────────────────────
    st.header("Chat with your Documents :books:")

    _render_chat()
    _render_sidebar()


if __name__ == "__main__":
    main()
