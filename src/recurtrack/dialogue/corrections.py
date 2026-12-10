"""State changes with old → new reporting, undo, and what-if (owner: M3, FR5/FR6).

Every change goes through ``_apply``:

1. push an undo snapshot,
2. replace the affected (immutable) candidates,
3. keep the confirmation queue consistent,
4. return a ``Change`` with the monthly total before and after.

So "undo" is always exact, and every correction can say "₹15,098 → ₹15,158".
``what_if`` works on copies and never touches the state (UC6).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from recurtrack.detection.monthly import monthly_breakdown, monthly_equivalent
from recurtrack.dialogue.state import DialogueState, Stage
from recurtrack.formatting import join_names, money
from recurtrack.schemas import CandidateStatus, Frequency, RecurringCandidate

OPEN_STATUSES = frozenset({CandidateStatus.AMBIGUOUS})


@dataclass(frozen=True)
class FieldChange:
    """One field of one candidate that changed."""

    candidate_id: str
    field: str
    old: str
    new: str


@dataclass(frozen=True)
class Change:
    """Result of a correction, an undo or a confirmation."""

    description: str
    total_before: Decimal
    total_after: Decimal
    fields: tuple[FieldChange, ...] = ()


@dataclass(frozen=True)
class WhatIf:
    """Hypothetical savings; the saved state is not modified."""

    cancelled: tuple[str, ...]  # candidate ids counted
    not_counted: tuple[str, ...]  # ids that are not in the total anyway
    monthly_saving: Decimal
    total_now: Decimal
    total_after: Decimal

    @property
    def yearly_saving(self) -> Decimal:
        """Monthly saving × 12."""
        return self.monthly_saving * 12


def monthly_total(state: DialogueState) -> Decimal:
    """Current monthly total of DETECTED + CONFIRMED charges."""
    return monthly_breakdown(state.candidates.values()).total


def _apply(
    state: DialogueState,
    description: str,
    updates: dict[str, dict],
) -> Change:
    """Apply field updates to candidates as one undoable change.

    Args:
        state: Mutated in place.
        description: Human text for undo ("Spotify amount ₹139 → ₹199").
        updates: ``{candidate_id: {field: new_value}}``.
    """
    before = monthly_total(state)
    state.snapshot(description)
    fields: list[FieldChange] = []
    for cid, changes in updates.items():
        old = state.candidates[cid]
        for name, value in changes.items():
            fields.append(FieldChange(cid, name, str(getattr(old, name)), str(value)))
        state.candidates[cid] = old.model_copy(update=changes)
    _sync_queue(state)
    return Change(description, before, monthly_total(state), tuple(fields))


def _sync_queue(state: DialogueState) -> None:
    """Drop resolved candidates from the queue; move to SUMMARY when it empties."""
    state.queue = [cid for cid in state.queue if state.candidates[cid].status in OPEN_STATUSES]
    if state.stage is Stage.CONFIRMING and not state.queue:
        state.stage = Stage.SUMMARY


def _label(c: RecurringCandidate) -> str:
    return c.merchant + (f" ({c.plan_label})" if c.plan_label else "")


def confirm(state: DialogueState, cid: str, recurring: bool) -> Change:
    """User says the candidate is (or is not) a recurring charge."""
    status = CandidateStatus.CONFIRMED if recurring else CandidateStatus.REJECTED
    verb = "confirmed" if recurring else "marked as not recurring"
    return _apply(state, f"{_label(state.candidates[cid])} {verb}", {cid: {"status": status}})


def _confirm_if_open(state: DialogueState, cid: str) -> dict:
    """Answering the open question with a correction also confirms the candidate."""
    if state.candidates[cid].status is CandidateStatus.AMBIGUOUS:
        return {"status": CandidateStatus.CONFIRMED}
    return {}


def set_frequency(state: DialogueState, cid: str, frequency: Frequency) -> Change:
    """Change how often a charge bills (yearly ÷ 12 etc. follows automatically)."""
    c = state.candidates[cid]
    if c.frequency is frequency:  # "it's yearly" for a charge already assumed yearly
        description = f"{_label(c)} confirmed as {frequency.value}"
    else:
        description = f"{_label(c)} frequency {c.frequency.value} → {frequency.value}"
    return _apply(
        state,
        description,
        {cid: {"frequency": frequency, **_confirm_if_open(state, cid)}},
    )


def set_amount(state: DialogueState, cid: str, amount: Decimal) -> Change:
    """Correct the price of a charge."""
    c = state.candidates[cid]
    return _apply(
        state,
        f"{_label(c)} amount {money(c.typical_amount)} → {money(amount)}",
        {cid: {"typical_amount": amount, **_confirm_if_open(state, cid)}},
    )


def cancel(state: DialogueState, cids: tuple[str, ...]) -> Change:
    """User says they cancelled these charges; they leave the monthly total."""
    names = join_names([_label(state.candidates[c]) for c in cids])
    return _apply(
        state, f"cancelled {names}", {cid: {"status": CandidateStatus.CANCELLED} for cid in cids}
    )


def undo(state: DialogueState) -> Change | None:
    """Revert the most recent change; None if there is nothing to undo."""
    if not state.undo_stack:
        return None
    before = monthly_total(state)
    entry = state.undo_stack.pop()
    state.restore(entry)
    return Change(f'undid "{entry.description}"', before, monthly_total(state))


def what_if(state: DialogueState, cids: tuple[str, ...]) -> WhatIf:
    """Savings if these charges were cancelled. The state is left untouched."""
    counted = [
        c
        for c in cids
        if state.candidates[c].status in (CandidateStatus.DETECTED, CandidateStatus.CONFIRMED)
    ]
    saving = sum(
        (
            monthly_equivalent(state.candidates[c].typical_amount, state.candidates[c].frequency)
            for c in counted
        ),
        Decimal("0.00"),
    )
    total = monthly_total(state)
    return WhatIf(
        tuple(counted), tuple(c for c in cids if c not in counted), saving, total, total - saving
    )
