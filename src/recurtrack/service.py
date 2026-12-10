"""Composition root: build the whole assistant from ``Settings`` (owner: M4).

The UI and the API both call ``build_services`` so they run exactly the same stack:

    Settings ─▶ LLMClient(Gemini | Mock) ─▶ HybridNLU (M1) ─▶ DialogueManager (M3)
                                         └─▶ rephraser (optional) ─┘   └─▶ SessionStore

``use_llm=False`` builds the same stack with no LLM at all (the sidebar toggle), so the
offline NLP path can be demonstrated on demand.
"""

from __future__ import annotations

from dataclasses import dataclass

from recurtrack.config import Provider, Settings
from recurtrack.dialogue.manager import DialogueManager
from recurtrack.dialogue.store import SessionStore
from recurtrack.llm.client import LLMClient
from recurtrack.llm.mock import MockProvider
from recurtrack.nlu.hybrid import HybridNLU


@dataclass(frozen=True)
class Services:
    """Everything a front-end needs."""

    settings: Settings
    manager: DialogueManager
    store: SessionStore
    llm: LLMClient | None

    @property
    def llm_label(self) -> str:
        """Provider/model shown to the user (never the key)."""
        return self.settings.model_label if self.llm else "none (offline NLP)"


def build_llm(settings: Settings) -> LLMClient | None:
    """LLM client for the configured provider (Gemini, Groq or mock), or None for ``none``."""
    if settings.llm_provider is Provider.NONE:
        return None
    if settings.llm_provider is Provider.MOCK:
        return LLMClient(MockProvider(), max_retries=settings.llm_max_retries)
    if settings.llm_provider is Provider.GROQ:
        from recurtrack.llm.groq_provider import GroqProvider

        assert settings.groq_api_key is not None  # load_settings / with_api_key guarantee this
        provider = GroqProvider(
            api_key=settings.groq_api_key.get_secret_value(),
            model=settings.groq_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        return LLMClient(provider, max_retries=settings.llm_max_retries)
    from recurtrack.llm.providers import GeminiProvider  # imported only when used

    assert settings.google_api_key is not None  # load_settings guarantees this
    provider = GeminiProvider(
        api_key=settings.google_api_key.get_secret_value(),
        model=settings.gemini_model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    return LLMClient(provider, max_retries=settings.llm_max_retries)


def build_services(
    settings: Settings, use_llm: bool = True, store: SessionStore | None = None
) -> Services:
    """Wire the full assistant.

    Args:
        settings: From ``config.load_settings``.
        use_llm: False forces the offline NLP path even if a provider is configured.
        store: Session store to share (e.g. one SQLite file for both UI modes).
    """
    llm = build_llm(settings) if use_llm else None
    store = store or SessionStore(settings.session_db)
    nlu = HybridNLU(llm=llm, threshold=settings.nlu_confidence_threshold)
    manager = DialogueManager(
        nlu=nlu, store=store, rephraser=llm if (llm and settings.llm_rephrase) else None
    )
    return Services(settings, manager, store, llm)
