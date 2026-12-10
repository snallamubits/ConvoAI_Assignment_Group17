"""Groq provider over its OpenAI-compatible HTTP API (owner: M4).

Uses ``httpx`` (already a dependency) rather than another SDK. Request settings, pinned
for reproducibility:

* model: ``GROQ_MODEL`` (default ``openai/gpt-oss-20b``)
* temperature: ``LLM_TEMPERATURE`` (default 0)
* JSON mode: ``response_format={"type": "json_object"}``; the caller's JSON schema is
  added to the system message, and ``LLMClient`` still validates the answer with Pydantic
* ``reasoning_effort="low"`` for gpt-oss models (they reason before answering; low keeps
  latency down for a one-line intent decision)
* timeout: ``LLM_TIMEOUT_SECONDS``; retries are left to ``LLMClient``

HTTP and network errors are mapped to ``LLMTransientError`` / ``LLMPermanentError``, the
same contract as ``GeminiProvider``. The key is sent only in the Authorization header and
never appears in an error message.
"""

from __future__ import annotations

import json

import httpx

from recurtrack.llm.client import LLMPermanentError, LLMTimeoutError, LLMTransientError

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
# Reasoning models count their hidden reasoning against this budget, so it is larger
# than Gemini's 512; the visible answer is still one short JSON object.
MAX_COMPLETION_TOKENS = 2048
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class GroqProvider:
    """``Provider`` implementation for Groq-hosted models."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def build_payload(self, system: str, user: str, json_schema: dict | None) -> dict:
        """Request body for one call (separate so it can be unit-tested)."""
        if json_schema is not None:
            system = (
                f"{system}\n\nRespond with one JSON object matching this JSON schema:\n"
                f"{json.dumps(json_schema)}"
            )
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }
        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        return payload

    def complete(self, system: str, user: str, json_schema: dict | None) -> str:
        """Call Groq once and return the answer text.

        Raises:
            LLMTimeoutError: request timed out.
            LLMTransientError: rate limit (429), server error or network problem.
            LLMPermanentError: invalid key, bad request, unknown model, empty answer.
        """
        try:
            response = self._client.post(
                GROQ_CHAT_URL,
                headers=self._headers,
                json=self.build_payload(system, user, json_schema),
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("groq request timed out") from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(f"network error: {type(exc).__name__}") from exc

        if response.status_code in TRANSIENT_HTTP_CODES:
            raise LLMTransientError(f"groq HTTP {response.status_code}")
        if response.status_code >= 400:
            raise LLMPermanentError(f"groq HTTP {response.status_code}")
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMPermanentError("groq returned an unexpected response shape") from exc
        if not text:
            raise LLMPermanentError("groq returned no text")
        return text
