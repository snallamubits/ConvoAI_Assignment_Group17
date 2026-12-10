"""Dialogue policies: which charge the user means, and what is missing (owner: M3).

These are pure functions of (state, entities) so each rule can be unit-tested and
explained on its own. The manager decides *when* to call them; the policies decide
*what* the answer is.

Reference resolution order (``resolve_targets``):

1. Explicit merchant names ("Netflix and Spotify"). If a merchant has several candidates
   (two Jio plans), an amount in the same sentence picks one ("the 749 Jio"); otherwise
   we ask which one.
2. Ordinals ("the second one") index the last numbered list shown to the user.
3. A merchant the user named that is *not* in this statement: say so, do not guess.
4. "it" / "that", or an answer to the question we just asked: the focus candidate.
5. Otherwise ask "which charge do you mean?" with numbered options.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from recurtrack.dialogue.state import DialogueState, Slot
from recurtrack.formatting import money
from recurtrack.nlu.intents import Entities, Intent
from recurtrack.schemas import CandidateStatus

MAX_REASONABLE_AMOUNT = Decimal("1000000")  # ₹10 lakh per charge
MAX_OPTIONS = 6

# Intents that need a loaded statement first (FR7: "no statement loaded").
NEEDS_STATEMENT: frozenset[Intent] = frozenset(
    {
        Intent.LIST_RECURRING,
        Intent.CONFIRM_YES,
        Intent.CONFIRM_NO,
        Intent.SET_FREQUENCY,
        Intent.CORRECT_AMOUNT,
        Intent.MARK_CANCELLED,
        Intent.EXPLAIN,
        Intent.ASK_SPEND,
        Intent.WHAT_IF,
        Intent.SHOW_SUMMARY,
        Intent.EXPORT,
    }
)
# Intents whose target defaults to the current question while confirming ("yes", "it's yearly").
ANSWERS_CURRENT_QUESTION: frozenset[Intent] = frozenset(
    {
        Intent.CONFIRM_YES,
        Intent.CONFIRM_NO,
        Intent.SET_FREQUENCY,
        Intent.CORRECT_AMOUNT,
    }
)
# Intents that may act on several charges at once.
MULTI_TARGET: frozenset[Intent] = frozenset({Intent.WHAT_IF, Intent.MARK_CANCELLED})

# Elliptical follow-ups that reuse the previous question: "and in October?", "what about July?"
_ELLIPSIS = re.compile(r"^\s*(and|also|what about|how about)\b", re.IGNORECASE)


def continues_previous(state: DialogueState, intent: Intent, ents: Entities, text: str) -> bool:
    """True when ``text`` is an elliptical repeat of the previous question about the focus.

    Example: "how much was Spotify in August?" then "and in October?". The second turn names
    no charge, so without this rule it would be read as "all charges in October".

    Args:
        state: Current state; ``state.turns[-1]`` is the previous turn.
        intent: Intent of the current turn.
        ents: Entities of the current turn (a named merchant always wins).
        text: Raw user text.
    """
    return (
        bool(_ELLIPSIS.match(text))
        and not ents.merchants
        and state.focus in state.candidates
        and bool(state.turns)
        and state.turns[-1].intent == intent.value
    )


# Intents that do not need a target at all (ask_spend falls back to "all charges").
OPTIONAL_TARGET: frozenset[Intent] = frozenset({Intent.ASK_SPEND})


@dataclass(frozen=True)
class Resolution:
    """Outcome of reference resolution: targets, or a reason to ask."""

    targets: tuple[str, ...] = ()
    options: tuple[str, ...] = ()  # set when we must ask the user to choose
    unknown_merchants: tuple[str, ...] = ()  # mentioned, but not in this statement

    @property
    def resolved(self) -> bool:
        """True if at least one target was found."""
        return bool(self.targets)


def candidates_for_merchant(state: DialogueState, merchant: str) -> list[str]:
    """Candidate ids of one merchant, excluding ones the user rejected."""
    return [
        cid
        for cid, c in state.candidates.items()
        if c.merchant == merchant and c.status is not CandidateStatus.REJECTED
    ]


def narrow_by_amount(state: DialogueState, ids: list[str], amount: Decimal | None) -> list[str]:
    """Keep candidates whose typical amount equals ``amount`` (no-op without an amount)."""
    if amount is None:
        return ids
    matching = [cid for cid in ids if state.candidates[cid].typical_amount == amount]
    return matching or ids


def default_options(state: DialogueState) -> tuple[str, ...]:
    """What to offer when the user's reference is unclear: open questions, else everything."""
    pool = state.queue or [
        cid for cid, c in state.candidates.items() if c.status is not CandidateStatus.REJECTED
    ]
    return tuple(pool[:MAX_OPTIONS])


def resolve_targets(
    state: DialogueState,
    intent: Intent,
    ents: Entities,
    unknown_mentions: tuple[str, ...] = (),
) -> Resolution:
    """Work out which candidate(s) the user is talking about.

    Args:
        state: Current dialogue state.
        intent: The intent being handled (changes the defaults, see module docstring).
        ents: Extracted entities.
        unknown_mentions: Merchants named in the text that are not in this statement.

    Returns:
        ``Resolution`` with targets, or options to ask about, or unknown merchants.
    """
    allow_many = intent in MULTI_TARGET
    if ents.merchants:
        targets: list[str] = []
        for merchant in ents.merchants:
            ids = narrow_by_amount(state, candidates_for_merchant(state, merchant), ents.amount)
            if len(ids) > 1 and not allow_many:
                return Resolution(options=tuple(ids))
            targets += ids
        if len(targets) > 1 and not allow_many:
            return Resolution(options=tuple(targets))
        if targets:
            return Resolution(targets=tuple(targets))

    if ents.ordinal is not None and state.last_listed:
        index = ents.ordinal - 1 if ents.ordinal > 0 else len(state.last_listed) - 1
        if 0 <= index < len(state.last_listed):
            return Resolution(targets=(state.last_listed[index],))

    if unknown_mentions:
        return Resolution(unknown_merchants=unknown_mentions)

    answering = intent in ANSWERS_CURRENT_QUESTION and state.current_question is not None
    if answering and not ents.has_reference:
        return Resolution(targets=(state.current_question,))  # type: ignore[arg-type]
    if (ents.has_reference or answering) and state.focus in state.candidates:
        return Resolution(targets=(state.focus,))  # type: ignore[arg-type]

    if intent in OPTIONAL_TARGET:
        return Resolution()
    return Resolution(options=default_options(state))


def pick_from_options(options: tuple[str, ...], state: DialogueState, ents: Entities) -> str | None:
    """Resolve an answer to "which one?" using an ordinal, a merchant or an amount."""
    if ents.ordinal is not None:
        index = ents.ordinal - 1 if ents.ordinal > 0 else len(options) - 1
        return options[index] if 0 <= index < len(options) else None
    pool = list(options)
    if ents.merchants:
        pool = [cid for cid in pool if state.candidates[cid].merchant in ents.merchants]
    if ents.amount is not None:
        pool = [cid for cid in pool if state.candidates[cid].typical_amount == ents.amount]
    if len(pool) == 1 and (ents.merchants or ents.amount is not None):
        return pool[0]
    position = bare_position(ents)
    if position is not None and 1 <= position <= len(options):
        return options[position - 1]  # "2" = the second option, not ₹2 (live test)
    return None


def bare_position(ents: Entities) -> int | None:
    """A reply that is just a whole number ("2") with no merchant, or None.

    The amount extractor reads "2" as ₹2. When no listed option costs that amount, a bare
    whole number is the option's position in the numbered list.
    """
    amount = ents.amount
    if ents.merchants or amount is None or amount != amount.to_integral_value():
        return None
    return int(amount)


def missing_slot(intent: Intent, ents: Entities) -> Slot | None:
    """The slot an intent cannot do without, if it is missing from the entities."""
    if intent is Intent.CORRECT_AMOUNT and ents.amount is None:
        return Slot.AMOUNT
    if intent is Intent.SET_FREQUENCY and ents.frequency is None:
        return Slot.FREQUENCY
    return None


def amount_problem(amount: Decimal) -> str | None:
    """Why an amount cannot be accepted, or None if it is fine."""
    if amount > MAX_REASONABLE_AMOUNT:
        return f"{money(amount)} looks too large for one charge"
    if amount.as_tuple().exponent < -2:  # type: ignore[operator]
        return "amounts can have at most two decimal places"
    return None


def resolve_month_year(
    month: int, year: int | None, period: tuple | None
) -> tuple[int, int] | None:
    """Pick the year for a month the user named, using the statement period.

    Returns (year, month) inside the statement period, or None if the month is not
    covered (the caller then says what the statement does cover).
    """
    if period is None:
        return None
    start, end = period
    years = [year] if year else list(range(end.year, start.year - 1, -1))
    for y in years:
        if (start.year, start.month) <= (y, month) <= (end.year, end.month):
            return y, month
    return None
