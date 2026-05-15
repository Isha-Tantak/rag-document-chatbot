"""
config.py
─────────
Application-wide constants and configuration.
All tuneable parameters live here so they can be adjusted without
touching business logic.
"""

# ── Debug ─────────────────────────────────────────────────────────────────────
DEBUG: bool = True            # Set False in production to suppress console logs

# ── File upload limits ────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB: int = 20    # Max upload size per file (megabytes)

# ── Conversation & history ────────────────────────────────────────────────────
MAX_HISTORY_EXCHANGES: int = 6  # Keep last N question/answer pairs to control token cost

# ── API retry policy ──────────────────────────────────────────────────────────
MAX_RETRIES: int = 3          # Retries on transient API errors (429, 500)
RETRY_DELAY_SECONDS: int = 2  # Base delay (seconds) between retries — multiplied by attempt

# ── Retriever ─────────────────────────────────────────────────────────────────
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
RERANKER_FETCH_K: int = 50    # FAISS candidates to fetch before reranking
RERANKER_TOP_K: int = 3       # Final documents returned to the LLM
RERANKER_SCORE_THRESHOLD: float = -3.0  # Minimum CrossEncoder score to accept a chunk

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL: str = "gemini-2.5-flash"
LLM_TEMPERATURE: float = 0.2
LLM_MAX_OUTPUT_TOKENS: int = 2048

# ── Text splitting ────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
