"""Google Gemini provider via the official ``google-genai`` SDK (owner: M4).

Request settings (pinned for reproducibility, reported in the README and report):

* model: ``GEMINI_MODEL`` (default ``gemini-3.1-flash-lite``)
* temperature: ``LLM_TEMPERATURE`` (default 0, as deterministic as the API allows)
* JSON mode: ``response_mime_type="application/json"`` plus ``response_json_schema`` built
  from the caller's Pydantic model, so the model is constrained to the expected shape
* timeout: ``LLM_TIMEOUT_SECONDS``, converted to the SDK's **milliseconds**
* SDK retries: left to ``LLMClient`` (one retry policy, one place)

SDK errors are mapped to our ``LLMTransientError`` / ``LLMPermanentError`` so no
``google.genai`` type leaks into the rest of the application.
"""

from __future__ import annotations

import httpx
import httpx2
from google import genai
from google.genai import errors, types

from recurtrack.llm.client import LLMPermanentError, LLMTimeoutError, LLMTransientError

MAX_OUTPUT_TOKENS = 512  # replies are one JSON object or a short message
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}

# google-genai 3.x sends requests with ``httpx2``, a separate package whose exceptions do
# NOT subclass ``httpx``'s. Catching only ``httpx`` let a live ``httpx2.ReadTimeout`` escape
# unmapped (never retried, crashed the evaluation script). Both families are mapped.
TIMEOUT_ERRORS = (httpx.TimeoutException, httpx2.TimeoutException)
TRANSPORT_ERRORS = (httpx.TransportError, httpx2.TransportError)


class GeminiProvider:
    """``Provider`` implementation for Google Gemini."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 15.0,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout_ms = int(timeout_seconds * 1000)
        self._client = client or genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=self.timeout_ms)
        )

    def build_config(self, system: str, json_schema: dict | None) -> types.GenerateContentConfig:
        """Request configuration for one call (separate so it can be unit-tested)."""
        config: dict = {
            "system_instruction": system,
            "temperature": self.temperature,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "http_options": types.HttpOptions(timeout=self.timeout_ms),
        }
        if json_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = json_schema
        return types.GenerateContentConfig(**config)

    def complete(self, system: str, user: str, json_schema: dict | None) -> str:
        """Call Gemini once and return the response text.

        Raises:
            LLMTimeoutError: request timed out.
            LLMTransientError: rate limit, server error or network problem.
            LLMPermanentError: invalid key, bad request, unknown model, empty answer.
        """
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=user, config=self.build_config(system, json_schema)
            )
        except TIMEOUT_ERRORS as exc:
            raise LLMTimeoutError("gemini request timed out") from exc
        except TRANSPORT_ERRORS as exc:
            raise LLMTransientError(f"network error: {type(exc).__name__}") from exc
        except errors.APIError as exc:
            if exc.code in TRANSIENT_HTTP_CODES:
                raise LLMTransientError(f"gemini HTTP {exc.code}") from exc
            raise LLMPermanentError(f"gemini HTTP {exc.code}") from exc

        text = response.text
        if not text:
            raise LLMPermanentError("gemini returned no text (blocked or empty)")
        return text
