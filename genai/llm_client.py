"""
llm_client.py
-------------
Thin wrapper around the Anthropic Messages API.

The whole "Generative AI Integration Layer" in the block diagram (root
cause analysis, corrective action recommendation, synopsis generation,
chatbot) is written to work with OR without a live LLM connection:

  * If the environment variable ANTHROPIC_API_KEY is set, calls go to the
    real model and you get fully natural-language, context-aware output.
  * If it is NOT set (e.g. during an offline classroom demo), every
    `DiagnosticsEngine` method below falls back to the structured
    template logic in knowledge_base.py, so the pipeline still runs
    end-to-end and produces sensible output.

This mirrors good practice for a capstone project: the discriminative CV
model must always work locally; the generative layer is an enhancement,
not a hard dependency.
"""
import os
import requests

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5"


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str = None, max_tokens: int = 600):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Returns the model's text response, or None if no API key / on error."""
        if not self.is_available:
            return None
        try:
            resp = requests.post(
                ANTHROPIC_API_URL,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
            return "\n".join(text_blocks).strip() or None
        except Exception as exc:  # network error, bad key, rate limit, etc.
            print(f"[LLMClient] Falling back to offline template (reason: {exc})")
            return None
