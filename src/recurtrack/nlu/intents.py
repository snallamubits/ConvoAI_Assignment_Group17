"""Intent inventory and the NLU output contract (owner: M1).

``NLUResult`` is what the dialogue manager (M3) receives for every user turn, whether
the classical NLP path or the LLM produced it. Both paths must fill the same model,
which is how the hybrid policy can swap them freely.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from recurtrack.schemas import Frequency


class Intent(StrEnum):
    """Everything a user can ask the tracker to do (16 intents)."""

    LOAD_STATEMENT = "load_statement"  # "load the salaried sample"
    LIST_RECURRING = "list_recurring"  # "what are my subscriptions?"
    CONFIRM_YES = "confirm_yes"  # "yes, that's a subscription"
    CONFIRM_NO = "confirm_no"  # "no, that's food"
    SET_FREQUENCY = "set_frequency"  # "it's yearly", "Netflix is quarterly"
    CORRECT_AMOUNT = "correct_amount"  # "Spotify is actually ₹199"
    MARK_CANCELLED = "mark_cancelled"  # "I cancelled the gym"
    UNDO = "undo"  # "undo that"
    EXPLAIN = "explain"  # "why did you flag it?"
    ASK_SPEND = "ask_spend"  # "how much did Netflix cost in March?"
    WHAT_IF = "what_if"  # "what if I cancel Netflix and Spotify?"
    SHOW_SUMMARY = "show_summary"  # "what's my monthly total?"
    EXPORT = "export"  # "export as CSV"
    GREET = "greet"  # "hi"
    HELP = "help"  # "what can you do?"
    OUT_OF_SCOPE = "out_of_scope"  # "what's the weather?", gibberish


class NLUSource(StrEnum):
    """Which path produced the result (logged on every turn, shown in the UI)."""

    NLP = "nlp"  # classifier confidence >= threshold
    LLM = "llm"  # low confidence, LLM answered and validated
    NLP_FALLBACK = "nlp_fallback"  # low confidence, LLM disabled / failed / invalid
    RULE = "rule"  # input guard (empty or garbage input)


class Entities(BaseModel):
    """Slots extracted from one utterance. Everything is optional."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    merchants: tuple[str, ...] = ()  # canonical names, in order of mention
    amount: Decimal | None = Field(default=None, gt=0)  # range checks: dialogue policies (M3)
    frequency: Frequency | None = None
    month: int | None = Field(default=None, ge=1, le=12)
    year: int | None = Field(default=None, ge=2000, le=2100)
    ordinal: int | None = None  # 1 = first, 2 = second, -1 = last
    has_reference: bool = False  # "it", "that", "this one"
    export_format: str | None = Field(default=None, pattern="^(csv|markdown)$")
    statement: str | None = None  # bundled sample name: student | salaried | family


class NLUResult(BaseModel):
    """Understanding of one user turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str  # sanitised input actually analysed
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    entities: Entities = Entities()
    source: NLUSource
    fallback_reason: str | None = None  # why the LLM was not used / not trusted
    latency_ms: float = Field(default=0.0, ge=0.0)
    # True when the LLM proposed a state change (cancel / confirm / reject) but the text has
    # no cue word for it: the dialogue manager must ask "yes/no?" before acting on it.
    needs_confirmation: bool = False
