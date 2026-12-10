"""Provider-independent LLM client: retries, validation, metrics (owner: M4).

    NLU (M1) ── generate_json(system, user, Schema) ──┐
                                                      ├─▶ LLMClient ──▶ Provider.complete()
    Responses (M3) ── generate_text(system, user) ────┘     retries, JSON validation, stats

Why a separate client from the providers:
* One place for **retry policy**. Only transient errors (timeout, 429 rate limit, 5xx)
  are retried, with exponential backoff; bad keys and bad requests fail fast.
* One place for **output validation**. JSON is parsed and validated against the caller's
  Pydantic schema; anything else raises ``LLMOutputError`` and the caller falls back.
* One place for **observability**: calls, failures, retries, latency (shown in the UI).
* A **circuit breaker**. When the provider is down, each logical call costs up to
  ``(1 + max_retries) × timeout`` (about 45 s at the defaults), and one turn can make two
  calls (NLU + rephrase). After ``breaker_threshold`` consecutive failed calls the client
  stops contacting the provider for ``breaker_cooldown_seconds`` and fails at once, so the
  NLP fallback answers immediately. The next call after the cool-down is a trial.

All failures surface as ``LLMError`` subclasses; callers never see SDK-specific errors.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(Exception):
    """Base class for every LLM failure the rest of the app may see."""


class LLMTransientError(LLMError):
    """Worth retrying: timeout, rate limit, server error, network blip."""


class LLMTimeoutError(LLMTransientError):
    """The provider did not answer in time."""


class LLMPermanentError(LLMError):
    """Not worth retrying: invalid key, bad request, unknown model."""


class LLMOutputError(LLMError):
    """The provider answered, but not with valid JSON for the requested schema."""


class LLMCircuitOpenError(LLMError):
    """Skipped without calling the provider: it failed repeatedly and is cooling down."""


class Provider(Protocol):
    """A concrete back-end (Gemini, mock).

    ``complete`` returns the raw model text. When ``json_schema`` is given, the provider
    should request JSON output matching it. It must raise ``LLMTransientError`` or
    ``LLMPermanentError`` (not SDK errors).
    """

    name: str
    model: str

    def complete(self, system: str, user: str, json_schema: dict | None) -> str: ...


@dataclass
class LLMStats:
    """Running counters for the UI and the evaluation report."""

    calls: int = 0
    failures: int = 0
    retries: int = 0
    invalid_outputs: int = 0
    short_circuited: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def mean_latency_ms(self) -> float:
        """Mean latency of successful calls (0 if none)."""
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0


class LLMClient:
    """Implements M1's ``StructuredLLM`` and M3's ``TextLLM`` protocols over a provider."""

    def __init__(
        self,
        provider: Provider,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        breaker_threshold: int = 2,
        breaker_cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep  # injectable, so tests don't actually wait
        self.breaker_threshold = breaker_threshold
        self.breaker_cooldown_seconds = breaker_cooldown_seconds
        self._clock = clock  # injectable, so tests can move time forward
        self._consecutive_failures = 0
        self._open_until: float | None = None
        self.stats = LLMStats()

    @property
    def circuit_open(self) -> bool:
        """True while the client is skipping the provider after repeated failures."""
        return self._open_until is not None and self._clock() < self._open_until

    def _record_outcome(self, ok: bool) -> None:
        """Update the breaker after one logical call (bad JSON counts as a success here)."""
        if ok:
            self._consecutive_failures, self._open_until = 0, None
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.breaker_threshold:
            self._open_until = self._clock() + self.breaker_cooldown_seconds
            logger.warning(
                "llm circuit open for %.0fs after %d failed calls",
                self.breaker_cooldown_seconds,
                self._consecutive_failures,
            )

    def generate_json(self, system: str, user: str, schema: type[SchemaT]) -> SchemaT:
        """Ask for JSON matching ``schema`` and validate it.

        Raises:
            LLMError: on provider failure after retries, or invalid output (no retry:
                with temperature 0 the same prompt tends to give the same invalid output).
        """
        raw = self._call(system, user, schema.model_json_schema())
        try:
            return schema.model_validate(json.loads(_strip_code_fence(raw)))
        except (json.JSONDecodeError, ValidationError) as exc:
            self.stats.invalid_outputs += 1
            raise LLMOutputError(f"output does not match {schema.__name__}") from exc

    def generate_text(self, system: str, user: str) -> str:
        """Free-text completion (used for number-checked rephrasing)."""
        return self._call(system, user, None)

    def _call(self, system: str, user: str, json_schema: dict | None) -> str:
        """One logical call with retries on transient errors."""
        if self.circuit_open:
            self.stats.short_circuited += 1
            raise LLMCircuitOpenError("provider cooling down after repeated failures")
        self.stats.calls += 1
        attempt = 0
        while True:
            start = time.perf_counter()
            try:
                text = self.provider.complete(system, user, json_schema)
            except LLMTransientError as exc:
                if attempt >= self.max_retries:
                    self.stats.failures += 1
                    self._record_outcome(ok=False)
                    logger.warning(  # our own messages, e.g. "gemini HTTP 429": no secrets
                        "llm %s failed after %d attempt(s): %s (%s)",
                        self.provider.name,
                        attempt + 1,
                        type(exc).__name__,
                        exc,
                    )
                    raise
                delay = self.backoff_seconds * (2**attempt)
                attempt += 1
                self.stats.retries += 1
                logger.info(
                    "llm transient error (%s: %s); retry %d in %.1fs",
                    type(exc).__name__,
                    exc,
                    attempt,
                    delay,
                )
                self._sleep(delay)
                continue
            except LLMError as exc:
                self.stats.failures += 1
                self._record_outcome(ok=False)
                logger.warning(
                    "llm %s failed: %s (%s)", self.provider.name, type(exc).__name__, exc
                )
                raise
            latency = (time.perf_counter() - start) * 1000
            self.stats.latencies_ms.append(latency)
            self._record_outcome(ok=True)
            logger.info("llm %s/%s ok in %.0f ms", self.provider.name, self.provider.model, latency)
            return text


def _strip_code_fence(text: str) -> str:
    """Remove a ```json ... ``` wrapper some models add despite JSON mode."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    return stripped.strip()
