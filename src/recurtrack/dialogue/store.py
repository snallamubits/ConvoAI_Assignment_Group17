"""SQLite session persistence, so a conversation can be resumed later (owner: M3).

Why SQLite: it ships with Python (no extra service), writes are atomic transactions, and
one file is easy to inspect in the viva (``sqlite3 data/sessions/sessions.sqlite3``).
The whole ``DialogueState`` is stored as one JSON document per session. At this size
(tens of candidates), that is simpler and safer than normalised tables.

Data is local only (``data/sessions/`` is git-ignored) and holds only what the user
typed plus synthetic statement results.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
from pathlib import Path

from pydantic import ValidationError

from recurtrack.dialogue.state import DialogueState

logger = logging.getLogger(__name__)
DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "sessions" / "sessions.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    statement  TEXT,
    state_json TEXT NOT NULL
)
"""


class SessionStore:
    """Save, load, list and delete dialogue sessions."""

    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def save(self, state: DialogueState) -> None:
        """Insert or replace the session (one transaction)."""
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?)",
                (
                    state.session_id,
                    dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    state.statement,
                    json.dumps(state.to_dict()),
                ),
            )

    def load(self, session_id: str) -> DialogueState | None:
        """The saved session, or None if missing or unreadable (logged, never raised)."""
        row = self._conn.execute(
            "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        try:
            return DialogueState.from_dict(json.loads(row[0]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError) as exc:
            logger.warning(
                "session %s is corrupt (%s); starting fresh", session_id, type(exc).__name__
            )
            return None

    def list_sessions(self) -> list[tuple[str, str, str | None]]:
        """(session_id, updated_at, statement), most recent first."""
        return self._conn.execute(
            "SELECT session_id, updated_at, statement FROM sessions ORDER BY updated_at DESC"
        ).fetchall()

    def delete(self, session_id: str) -> None:
        """Remove one session (no error if it does not exist)."""
        with self._conn:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
