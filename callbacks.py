"""
callbacks.py
────────────
Custom LangChain callback handlers.
"""

from langchain_core.callbacks import BaseCallbackHandler


class TokenUsageCallback(BaseCallbackHandler):
    """Captures real token usage from Google Gemini LLM responses."""

    def __init__(self) -> None:
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:  # noqa: ANN001
        for generation in response.generations:
            for gen in generation:
                usage = getattr(gen.message, "usage_metadata", None)
                if usage:
                    self.input_tokens  += usage.get("input_tokens", 0)
                    self.output_tokens += usage.get("output_tokens", 0)
                    self.total_tokens  += usage.get("total_tokens", 0)
