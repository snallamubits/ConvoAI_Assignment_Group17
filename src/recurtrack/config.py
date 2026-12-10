"""Configuration and logging (owner: M4).

Settings come from ``.env`` (optional) and the process environment; real environment
variables win, so CI or a demo can override the file. The API key is kept in a Pydantic
``SecretStr``: it never appears in ``repr``, logs, the UI or exceptions.

Graceful degradation (FR9): ``LLM_PROVIDER=gemini`` without a key does not crash. The
effective provider becomes ``none`` and the reason is shown in the sidebar and logged.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
PINNED_GEMINI_MODEL = "gemini-3.1-flash-lite"
PINNED_GROQ_MODEL = "openai/gpt-oss-20b"
# Key shapes: Google "AIza" + 35 URL-safe chars; Groq "gsk_" + 40+ alphanumerics.
KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"gsk_[0-9A-Za-z]{40,}"),
)


class Provider(StrEnum):
    """LLM back-ends. ``mock`` is deterministic and offline (tests and key-less demos)."""

    GEMINI = "gemini"
    GROQ = "groq"
    MOCK = "mock"
    NONE = "none"


class Settings(BaseModel):
    """Validated runtime settings (immutable)."""

    model_config = ConfigDict(frozen=True)

    llm_provider: Provider = Provider.GEMINI
    google_api_key: SecretStr | None = None
    gemini_model: str = PINNED_GEMINI_MODEL
    groq_api_key: SecretStr | None = None
    groq_model: str = PINNED_GROQ_MODEL
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_rephrase: bool = False  # LLM rewording of replies (numbers are always checked)
    nlu_confidence_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    session_db: Path = REPO_ROOT / "data" / "sessions" / "sessions.sqlite3"
    log_level: str = "INFO"
    degraded_reason: str | None = None  # why the requested provider is not in use

    @property
    def model_label(self) -> str:
        """What the UI shows: provider and model, never the key."""
        if self.llm_provider is Provider.GEMINI:
            return f"gemini / {self.gemini_model}"
        if self.llm_provider is Provider.GROQ:
            return f"groq / {self.groq_model}"
        return self.llm_provider.value


_ENV_FIELDS = {
    "LLM_PROVIDER": "llm_provider",
    "GOOGLE_API_KEY": "google_api_key",
    "GEMINI_MODEL": "gemini_model",
    "GROQ_API_KEY": "groq_api_key",
    "GROQ_MODEL": "groq_model",
    "LLM_TEMPERATURE": "llm_temperature",
    "LLM_TIMEOUT_SECONDS": "llm_timeout_seconds",
    "LLM_MAX_RETRIES": "llm_max_retries",
    "LLM_REPHRASE": "llm_rephrase",
    "NLU_CONFIDENCE_THRESHOLD": "nlu_confidence_threshold",
    "SESSION_DB": "session_db",
    "LOG_LEVEL": "log_level",
}
_PLACEHOLDER_KEYS = {"", "your-google-api-key-here", "your-groq-api-key-here"}
_KEY_FIELD = {Provider.GEMINI: "google_api_key", Provider.GROQ: "groq_api_key"}
_KEY_PREFIX = {"AIza": Provider.GEMINI, "gsk_": Provider.GROQ}


def load_settings(
    env_file: Path | None = DEFAULT_ENV_FILE, environ: Mapping[str, str] | None = None
) -> Settings:
    """Build ``Settings`` from an optional .env file plus the environment.

    Args:
        env_file: Path to a dotenv file; missing files are fine (key-less mode).
        environ: Environment mapping (defaults to ``os.environ``); overrides the file.

    Raises:
        ValueError: when a value is invalid (e.g. ``LLM_TIMEOUT_SECONDS=-1``). The message
            names the variable but never echoes the API key.
    """
    raw: dict[str, str | None] = {}
    if env_file is not None and env_file.is_file():
        raw.update(dotenv_values(env_file))
    env = os.environ if environ is None else environ
    raw.update({k: v for k, v in env.items() if k in _ENV_FIELDS})

    values = {field: raw[var] for var, field in _ENV_FIELDS.items() if raw.get(var) is not None}
    for field in _KEY_FIELD.values():
        key = values.pop(field, None)
        if key is not None and key.strip() not in _PLACEHOLDER_KEYS:
            values[field] = key.strip()
    try:
        settings = Settings(**values)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ValueError(f"invalid configuration: {problems}") from None

    return _usable_provider(settings)


def _usable_provider(settings: Settings) -> Settings:
    """Switch to the provider whose key is present, or degrade to ``none`` with a reason.

    ``LLM_PROVIDER=gemini`` with only a Groq key uses Groq (and vice versa), so pasting
    either key into ``.env`` just works. Neither key: the offline NLP path.
    """
    wanted = settings.llm_provider
    if wanted not in _KEY_FIELD or getattr(settings, _KEY_FIELD[wanted]) is not None:
        return settings
    for other, field in _KEY_FIELD.items():
        if getattr(settings, field) is not None:
            return settings.model_copy(update={"llm_provider": other})
    return settings.model_copy(
        update={
            "llm_provider": Provider.NONE,
            "degraded_reason": "no GOOGLE_API_KEY or GROQ_API_KEY set; using the offline NLP path",
        }
    )


def detect_provider(key: str) -> Provider:
    """Which provider a key belongs to, from its prefix (``AIza`` Gemini, ``gsk_`` Groq).

    Raises:
        ValueError: unknown prefix. The message never echoes the key.
    """
    for prefix, provider in _KEY_PREFIX.items():
        if key.startswith(prefix):
            return provider
    raise ValueError("unrecognised API key: Gemini keys start with 'AIza', Groq keys with 'gsk_'")


def with_api_key(settings: Settings, key: str | None) -> Settings:
    """Settings for one UI session whose user typed a Gemini or Groq key in the sidebar.

    The key overrides ``.env`` for that session only: it is held in a ``SecretStr`` (its
    ``repr`` and ``str`` show ``**********``), and nothing here writes, logs or prints it.

    Args:
        settings: The app-wide settings from ``load_settings``.
        key: What the user typed; blank or the ``.env.example`` placeholder means "no key".

    Returns:
        ``settings`` unchanged when there is no key, else a copy using the key's provider
        (detected from its prefix) with this key.

    Raises:
        ValueError: if the key contains whitespace inside it (a paste mistake) or has an
            unknown prefix. The message never echoes the key.
    """
    clean = (key or "").strip()
    if clean in _PLACEHOLDER_KEYS:
        return settings
    if any(ch.isspace() for ch in clean):
        raise ValueError("the API key contains spaces or line breaks; paste it again")
    provider = detect_provider(clean)
    return settings.model_copy(
        update={
            "llm_provider": provider,
            _KEY_FIELD[provider]: SecretStr(clean),
            "degraded_reason": None,
        }
    )


class SecretRedactingFilter(logging.Filter):
    """Masks anything shaped like a Google or Groq API key in log records (defence in depth)."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = message
        for pattern in KEY_PATTERNS:
            redacted = pattern.sub(lambda m: m.group(0)[:4] + "***REDACTED***", redacted)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """One-line structured logs on stderr, with key redaction. Safe to call repeatedly."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not any(getattr(h, "_recurtrack", False) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(SecretRedactingFilter())
        handler._recurtrack = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
