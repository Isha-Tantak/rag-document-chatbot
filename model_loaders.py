"""
model_loaders.py
────────────────
Cached, singleton loaders for heavy ML models.
Using @st.cache_resource means models are loaded once per app session,
not on every Streamlit rerun.
"""

import streamlit as st
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL, RERANKER_MODEL


@st.cache_resource
def load_reranker() -> CrossEncoder:
    """Load and cache the CrossEncoder reranking model."""
    return CrossEncoder(RERANKER_MODEL)


@st.cache_resource
def load_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace sentence-embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
