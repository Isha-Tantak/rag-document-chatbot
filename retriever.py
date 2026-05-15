"""
retriever.py
────────────
Custom LangChain retriever that combines FAISS semantic search with
CrossEncoder reranking and a relevance-score threshold filter.
"""

from typing import Any, List

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from config import (
    DEBUG,
    RERANKER_FETCH_K,
    RERANKER_SCORE_THRESHOLD,
    RERANKER_TOP_K,
)
from model_loaders import load_reranker


class ReRankRetriever(BaseRetriever):
    """
    Two-stage retriever:
      1. FAISS semantic search — casts a wide net (fetch_k candidates).
      2. CrossEncoder reranking — re-scores and filters candidates by
         a minimum relevance threshold before returning top_k documents.
    """

    vectorstore: Any
    fetch_k: int = RERANKER_FETCH_K
    top_k: int = RERANKER_TOP_K
    score_threshold: float = RERANKER_SCORE_THRESHOLD

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun = None,  # noqa: ARG002
    ) -> List[Document]:
        # ── Stage 1: FAISS semantic search ────────────────────────────────────
        results = self.vectorstore.similarity_search_with_score(query, k=self.fetch_k)
        if not results:
            raise ValueError(
                "No chunks passed the relevance threshold. "
                "The query is likely not covered by the uploaded documents."
            )

        docs = [doc for doc, _ in results]

        # ── Stage 2: CrossEncoder reranking ───────────────────────────────────
        reranker = load_reranker()
        pairs  = [[query, doc.page_content] for doc in docs]
        scores = reranker.predict(pairs)

        ranked   = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        filtered = [(s, d) for s, d in ranked if s >= self.score_threshold]

        if DEBUG:
            print("\n" + "=" * 60)
            print(f"🔍 QUERY: {query}")
            print(
                f"📊 FAISS fetched: {len(docs)} | "
                f"After threshold ({self.score_threshold}): {len(filtered)} | "
                f"Returning: {min(self.top_k, len(filtered))}"
            )
            for i, (score, doc) in enumerate(filtered[: self.top_k]):
                src = doc.metadata.get("source", "unknown")
                print(f"\n--- Chunk {i + 1} | Score: {score:.4f} | Source: {src} ---")
                print(doc.page_content[:300])
            print("=" * 60 + "\n")

        if not filtered:
            raise ValueError(
                "No chunks passed the relevance threshold. "
                "The query is likely not covered by the uploaded documents."
            )

        return [doc for _, doc in filtered[: self.top_k]]
