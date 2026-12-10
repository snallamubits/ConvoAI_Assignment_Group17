"""Dialogue state: everything the assistant remembers across turns (owner: M3).

State machine (see docs/02_architecture.md, Figure 3)::

    IDLE ──load, ambiguous charges──▶ CONFIRMING ──queue empty──▶ SUMMARY
      │  └──load, nothing ambiguous─────────────────────────────────▲
      └─asks about charges─▶ NEED_STATEMENT ──statement given──▶ (as for load)

    Corrections, follow-ups, what-if and undo are accepted in CONFIRMING and SUMMARY and
    keep the confirmation-queue position. Loading another statement starts again.

What lives here and why:

* ``candidates``: the current truth about each charge (immutable objects; a change
  replaces the object, so before/after snapshots are cheap and safe).
* ``queue``: ambiguous candidates still to confirm, in the order they will be asked.
* ``focus``: the candidate "it"/"that" refers to (the one last discussed).
* ``last_listed``: what "the second one" refers to (the last numbered list shown).
* ``pending``: an open clarification question and the intent it will resume.
* ``undo_stack``: snapshots before each change, for "undo" and old → new reports.

``to_dict``/``from_dict`` give a JSON-safe form for the session store.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from recurtrack.nlu.intents import Entities, Intent
from recurtrack.schemas import CandidateStatus, RecurringCandidate

MAX_TURN_HISTORY = 50
MAX_UNDO = 30


class Stage(StrEnum):
    """Dialogue stages."""

    IDLE = "idle"
    NEED_STATEMENT = "need_statement"
    CONFIRMING = "confirming"
    SUMMARY = "summary"


class Slot(StrEnum):
    """What a clarification question is waiting for."""

    STATEMENT = "statement"
    CANDIDATE = "candidate"
    AMOUNT = "amount"
    FREQUENCY = "frequency"
    CONFIRM_ACTION = "confirm_action"  # yes/no before an uncued LLM-proposed change


@dataclass(frozen=True)
class Pending:
    """An open clarification: the slot we asked for and the request to resume."""

    slot: Slot
    intent: Intent
    entities: Entities
    options: tuple[str, ...] = ()  # candidate ids offered, for Slot.CANDIDATE


@dataclass(frozen=True)
class UndoEntry:
    """State before one change, plus a human description of the change."""

    description: str
    candidates: dict[str, RecurringCandidate]
    queue: tuple[str, ...]
    stage: Stage
    focus: str | None


@dataclass(frozen=True)
class TurnRecord:
    """One user turn, for the UI's state panel and the transcripts."""

    user: str
    intent: str
    source: str
    confidence: float
    latency_ms: float
    bot: str


@dataclass
class DialogueState:
    """Mutable per-session state. Only the dialogue manager and corrections mutate it."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage: Stage = Stage.IDLE
    statement: str | None = None
    period: tuple[dt.date, dt.date] | None = None
    candidates: dict[str, RecurringCandidate] = field(default_factory=dict)
    queue: list[str] = field(default_factory=list)
    focus: str | None = None
    last_listed: list[str] = field(default_factory=list)
    pending: Pending | None = None
    undo_stack: list[UndoEntry] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)

    # ------------------------------------------------------------------ queries
    @property
    def has_statement(self) -> bool:
        """True once a statement has been loaded and analysed."""
        return self.statement is not None

    @property
    def current_question(self) -> str | None:
        """Candidate id we are currently asking about (head of the queue)."""
        return self.queue[0] if self.queue else None

    def known_merchants(self) -> set[str]:
        """Merchants with a candidate in this statement (limits NLU entity matching)."""
        return {c.merchant for c in self.candidates.values()}

    def with_status(self, *statuses: CandidateStatus) -> list[RecurringCandidate]:
        """Candidates in the given statuses, in insertion (display) order."""
        return [c for c in self.candidates.values() if c.status in statuses]

    # ---------------------------------------------------------------- mutation
    def snapshot(self, description: str) -> None:
        """Push an undo entry describing the change about to happen."""
        self.undo_stack.append(
            UndoEntry(description, dict(self.candidates), tuple(self.queue), self.stage, self.focus)
        )
        del self.undo_stack[:-MAX_UNDO]

    def restore(self, entry: UndoEntry) -> None:
        """Return to the state captured in ``entry``."""
        self.candidates = dict(entry.candidates)
        self.queue = list(entry.queue)
        self.stage = entry.stage
        self.focus = entry.focus

    def record_turn(self, turn: TurnRecord) -> None:
        """Append to the bounded turn history."""
        self.turns.append(turn)
        del self.turns[:-MAX_TURN_HISTORY]

    # ----------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (Decimals and dates become strings)."""

        def cands(d: dict[str, RecurringCandidate]) -> dict[str, Any]:
            return {k: v.model_dump(mode="json") for k, v in d.items()}

        return {
            "session_id": self.session_id,
            "stage": self.stage.value,
            "statement": self.statement,
            "period": [d.isoformat() for d in self.period] if self.period else None,
            "candidates": cands(self.candidates),
            "queue": list(self.queue),
            "focus": self.focus,
            "last_listed": list(self.last_listed),
            "pending": None
            if self.pending is None
            else {
                "slot": self.pending.slot.value,
                "intent": self.pending.intent.value,
                "entities": self.pending.entities.model_dump(mode="json"),
                "options": list(self.pending.options),
            },
            "undo_stack": [
                {
                    "description": u.description,
                    "candidates": cands(u.candidates),
                    "queue": list(u.queue),
                    "stage": u.stage.value,
                    "focus": u.focus,
                }
                for u in self.undo_stack
            ],
            "turns": [t.__dict__ for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialogueState:
        """Rebuild a state from ``to_dict`` output.

        Raises:
            KeyError / pydantic.ValidationError: if the data is corrupt. The session store
            treats that as "no saved session".
        """

        def cands(d: dict[str, Any]) -> dict[str, RecurringCandidate]:
            return {k: RecurringCandidate.model_validate(v) for k, v in d.items()}

        pending = data["pending"]
        return cls(
            session_id=data["session_id"],
            stage=Stage(data["stage"]),
            statement=data["statement"],
            period=(
                tuple(dt.date.fromisoformat(d) for d in data["period"])  # type: ignore[arg-type]
                if data["period"]
                else None
            ),
            candidates=cands(data["candidates"]),
            queue=list(data["queue"]),
            focus=data["focus"],
            last_listed=list(data["last_listed"]),
            pending=None
            if pending is None
            else Pending(
                slot=Slot(pending["slot"]),
                intent=Intent(pending["intent"]),
                entities=Entities.model_validate(pending["entities"]),
                options=tuple(pending["options"]),
            ),
            undo_stack=[
                UndoEntry(
                    u["description"],
                    cands(u["candidates"]),
                    tuple(u["queue"]),
                    Stage(u["stage"]),
                    u["focus"],
                )
                for u in data["undo_stack"]
            ],
            turns=[TurnRecord(**t) for t in data["turns"]],
        )
