"""
chat_handler.py
───────────────
Stateless helper functions that orchestrate a single question/answer
exchange: history trimming and the LLM invocation + retry loop.
"""

import time

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from callbacks import TokenUsageCallback
from config import DEBUG, MAX_HISTORY_EXCHANGES, MAX_RETRIES, RETRY_DELAY_SECONDS


def get_trimmed_history(chat_history: list) -> list:
    """Return only the last MAX_HISTORY_EXCHANGES exchanges to control token cost."""
    max_messages = MAX_HISTORY_EXCHANGES * 2  # each exchange = 1 human + 1 AI message
    return chat_history[-max_messages:] if len(chat_history) > max_messages else chat_history


def handle_userinput(user_question: str) -> None:
    """
    Process a user question, invoke the RAG chain, and update session state.

    Handles:
      - Input sanitisation
      - Chat history trimming
      - Retry logic for transient API errors (429, 500)
      - User-friendly error messages
      - Token usage tracking
    """
    user_question = user_question.strip()
    if not user_question:
        st.warning("⚠️ Please enter a question.")
        return

    if st.session_state.conversation is None:
        st.warning("⚠️ Please upload and process your documents first.")
        return

    if st.session_state.chat_history is None:
        st.session_state.chat_history = []

    cb = TokenUsageCallback()
    trimmed_history = get_trimmed_history(st.session_state.chat_history)

    # ── Retry loop for transient API errors ───────────────────────────────────
    last_error = None
    response   = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = st.session_state.conversation.invoke(
                {"input": user_question, "chat_history": trimmed_history},
                config={"callbacks": [cb]},
            )
            last_error = None
            break  # success — exit retry loop
        except ValueError as e:
            if "no chunks passed" in str(e).lower():
                st.warning("🔍 Your question doesn't seem to be covered by the uploaded documents.")
            else:
                st.error(f"❌ Unexpected error: {e}")
            return
        except Exception as e:  # noqa: BLE001
            last_error   = e
            error_msg    = str(e)
            is_retryable = (
                "429"      in error_msg
                or "500"   in error_msg
                or "quota" in error_msg.lower()
                or "internal" in error_msg.lower()
            )
            if is_retryable and attempt < MAX_RETRIES:
                print(f"[RETRY {attempt}/{MAX_RETRIES}] Transient error: {error_msg}")
                time.sleep(RETRY_DELAY_SECONDS * attempt)
                continue
            break  # non-retryable or exhausted retries

    if last_error is not None:
        _show_api_error(last_error)
        return

    answer = (response or {}).get("answer", "").strip()

    if DEBUG:
        print("\n" + "=" * 60)
        print(f"💬 USER QUESTION: {user_question}")
        print(f"🤖 GEMINI RESPONSE:\n{answer}")
        print("=" * 60 + "\n")

    if not answer:
        st.error("❌ Received an empty response from the model. Please try again.")
        return

    # ── Persist history and token totals ─────────────────────────────────────
    st.session_state.chat_history.append(HumanMessage(content=user_question))
    st.session_state.chat_history.append(AIMessage(content=answer))

    tu = st.session_state.token_usage
    tu["input_tokens"]  += cb.input_tokens
    tu["output_tokens"] += cb.output_tokens
    tu["total_tokens"]  += cb.total_tokens

    if DEBUG:
        print(
            f"[Token Usage] This call → "
            f"Input: {cb.input_tokens} | "
            f"Output: {cb.output_tokens} | "
            f"Total: {cb.total_tokens}"
        )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _show_api_error(error: Exception) -> None:
    """Map common API exceptions to user-friendly Streamlit error messages."""
    msg = str(error)
    print(f"[ERROR] LLM call failed after {MAX_RETRIES} attempts: {msg}")

    if "429" in msg or "quota" in msg.lower():
        st.error("🚫 Google API quota exceeded. Please wait and try again.")
    elif "401" in msg or "403" in msg or "api key" in msg.lower():
        st.error("🔑 Invalid or missing GOOGLE_API_KEY. Check your .env file.")
    elif "timeout" in msg.lower():
        st.error("⏱️ Request timed out. Please try again.")
    elif "500" in msg or "internal" in msg.lower():
        st.error("🔧 Google API internal error. Please try again in a moment.")
    else:
        st.error(f"❌ An error occurred: {msg}")
