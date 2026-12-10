"""Thin FastAPI wrapper: the same assistant as a callable HTTP API (owner: M4).

Run:  ``uvicorn recurtrack.api:app --port 8000``  then open http://localhost:8000/docs

Endpoints
* ``GET  /health``: provider/model in use (never the key)
* ``POST /chat``: ``{"message", "session_id"?}`` → reply text, table, attachment, state
* ``POST /sessions/{id}/statement``: load a bundled statement by name
* ``GET  /sessions/{id}``: dialogue-state summary

Sessions are persisted in the same SQLite store as the UI, so a conversation started over
the API can be resumed in the UI and the other way round.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recurtrack.config import configure_logging, load_settings
from recurtrack.dialogue.responses import BotReply
from recurtrack.dialogue.state import DialogueState
from recurtrack.service import Services, build_services
from recurtrack.ui.components import state_panel

app = FastAPI(
    title="RecurTrack API",
    version="0.1.0",
    description="Recurring payment tracker: conversational API (synthetic data).",
)


@lru_cache(maxsize=1)
def services() -> Services:
    """Process-wide services, built once from .env / environment."""
    settings = load_settings()
    configure_logging(settings.log_level)
    return build_services(settings)


class ChatRequest(BaseModel):
    """One user turn."""

    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)


class StatementRequest(BaseModel):
    """Which bundled statement to load."""

    name: str = Field(min_length=1, max_length=64)


class ChatResponse(BaseModel):
    """Assistant reply plus enough state for a client to render it."""

    session_id: str
    text: str
    table: list[dict[str, str]] | None = None
    attachment: dict[str, str] | None = None
    state: dict[str, Any]


def _load_or_new(session_id: str | None) -> DialogueState:
    if session_id:
        state = services().store.load(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="unknown session_id")
        return state
    return DialogueState()


def _response(state: DialogueState, reply: BotReply) -> ChatResponse:
    attachment = None
    if reply.attachment:
        attachment = {
            "filename": reply.attachment.filename,
            "mime": reply.attachment.mime,
            "content": reply.attachment.content,
        }
    return ChatResponse(
        session_id=state.session_id,
        text=reply.text,
        table=reply.table,
        attachment=attachment,
        state=state_panel(state),
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness plus the provider/model label."""
    return {"status": "ok", "llm": services().llm_label}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Handle one turn; omit ``session_id`` to start a new session."""
    state = _load_or_new(request.session_id)
    reply = services().manager.handle_turn(state, request.message)
    return _response(state, reply)


@app.post("/sessions/{session_id}/statement", response_model=ChatResponse)
def load_statement(session_id: str, request: StatementRequest) -> ChatResponse:
    """Load a bundled statement into an existing session."""
    state = _load_or_new(session_id)
    reply = services().manager.load_named(state, request.name)
    services().store.save(state)
    return _response(state, reply)


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    """Dialogue-state summary for a saved session."""
    return state_panel(_load_or_new(session_id))
