"""Deterministic response templates and the number-safe LLM rephrase (owner: M3).

Rule: **templates carry every number.** An LLM may optionally rephrase a template so it
reads more naturally, but ``safe_rephrase`` only accepts the rephrased text if it contains
exactly the same set of numbers as the template. Otherwise the template is used. So a
model can never change ₹1,499 into ₹1,449, invent a saving, or drop a total.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Protocol

from recurtrack.detection.monthly import MonthlyBreakdown, monthly_equivalent
from recurtrack.dialogue.corrections import Change, WhatIf
from recurtrack.formatting import join_names, money, plural
from recurtrack.schemas import AmbiguityReason, CandidateStatus, RecurringCandidate

logger = logging.getLogger(__name__)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


# --------------------------------------------------------------------------- types
@dataclass(frozen=True)
class Attachment:
    """A file the UI offers for download (FR8)."""

    filename: str
    mime: str
    content: str


@dataclass(frozen=True)
class BotReply:
    """Everything the UI needs to render one assistant turn."""

    text: str
    table: list[dict[str, str]] | None = None
    attachment: Attachment | None = None
    rephrasable: bool = False  # only plain conversational text is offered to the LLM
    options: tuple[str, ...] = field(default=())  # numbered choices shown to the user


class TextLLM(Protocol):
    """What rephrasing needs from an LLM provider (implemented by M4)."""

    def generate_text(self, system: str, user: str) -> str: ...


# ------------------------------------------------------------------------ formatting
def label(c: RecurringCandidate) -> str:
    """Display name, with the plan when there is one."""
    return c.merchant + (f" ({c.plan_label})" if c.plan_label else "")


def per(c: RecurringCandidate) -> str:
    """``₹139/month`` style price."""
    unit = {"weekly": "week", "monthly": "month", "quarterly": "quarter", "yearly": "year"}
    return f"{money(c.typical_amount)}/{unit.get(c.frequency.value, c.frequency.value)}"


def numbered(ids: tuple[str, ...] | list[str], cands: dict[str, RecurringCandidate]) -> str:
    """``1. Jio (₹449 plan), ₹449/month`` lines for a choice list."""
    return "\n".join(f"{i}. {label(cands[c])}, {per(cands[c])}" for i, c in enumerate(ids, 1))


def candidate_rows(cands: list[RecurringCandidate]) -> list[dict[str, str]]:
    """Table rows for the UI (strings only, already formatted)."""
    return [
        {
            "Charge": label(c),
            "Frequency": c.frequency.value,
            "Amount": money(c.typical_amount),
            "Per month": money(monthly_equivalent(c.typical_amount, c.frequency)),
            "Status": c.status.value,
            "Confidence": f"{c.confidence:.0%}",
        }
        for c in cands
    ]


# ------------------------------------------------------------------------- templates
def question_for(c: RecurringCandidate) -> str:
    """The confirmation question for one ambiguous candidate (FR3)."""
    ev = c.evidence
    reasons = set(c.reasons)
    if AmbiguityReason.SINGLE_OCCURRENCE in reasons:
        plan = f", which matches the {c.plan_label} price" if c.plan_label else ""
        return (
            f"I saw one {c.merchant} charge of {money(c.typical_amount)} on {ev.dates[0]}"
            f"{plan}. Is it a recurring payment? I assumed it is {c.frequency.value}."
        )
    if AmbiguityReason.MULTIPLE_PLANS in reasons:
        return (
            f"{c.merchant} has more than one regular charge. Is the {per(c)} one a plan "
            "you pay for?"
        )
    if AmbiguityReason.MIXED_MERCHANT in reasons:
        return (
            f"{c.merchant} has a regular {per(c)} charge alongside other one-off spending. "
            "Is that regular charge a subscription or membership?"
        )
    if AmbiguityReason.PRICE_CHANGE in reasons:
        return (
            f"{c.merchant}'s price changed during the statement ({money(ev.amounts[0])} → "
            f"{money(c.typical_amount)}). Is it still active at {per(c)}?"
        )
    if AmbiguityReason.VARIABLE_AMOUNT in reasons:
        return (
            f"{c.merchant} varies between {money(min(ev.amounts))} and "
            f"{money(max(ev.amounts))}. Shall I count it as {c.frequency.value} at about "
            f"{money(c.typical_amount)}?"
        )
    if AmbiguityReason.FEW_OCCURRENCES in reasons:
        return (
            f"{c.merchant} appears only twice ({money(c.typical_amount)}). "
            f"Is it a {c.frequency.value} payment?"
        )
    if AmbiguityReason.IRREGULAR_INTERVAL in reasons:
        return (
            f"{c.merchant} looks {c.frequency.value} at {money(c.typical_amount)}, but some "
            "charges seem to be missing. Is it still active?"
        )
    return f"Is {label(c)} at {per(c)} a recurring charge?"


ANSWER_HINT = (
    '(Reply yes or no. You can also give the frequency, e.g. "it\'s yearly", '
    "or the correct amount.)"
)


def analysis_reply(
    name: str,
    cands: list[RecurringCandidate],
    n_txns: int,
    n_errors: int,
    first_question: RecurringCandidate | None,
) -> BotReply:
    """Reply after a statement is loaded and analysed (UC1)."""
    confident = [c for c in cands if c.status is CandidateStatus.DETECTED]
    ambiguous = [c for c in cands if c.status is CandidateStatus.AMBIGUOUS]
    text = (
        f"Loaded **{name}**: {n_txns} transactions"
        + (f" ({n_errors} invalid rows skipped)" if n_errors else "")
        + f". I found {plural(len(cands), 'possible recurring charge')}: "
        f"{len(confident)} clear and {len(ambiguous)} that need your confirmation."
    )
    if first_question is not None:
        text += (
            f"\n\nLet's confirm them one at a time. {question_for(first_question)}\n{ANSWER_HINT}"
        )
    elif not cands:
        text += " Nothing in this statement repeats regularly."
    return BotReply(text, table=candidate_rows(cands))


def change_reply(
    change: Change, next_question: RecurringCandidate | None, queue_left: int
) -> BotReply:
    """Report a correction / confirmation (old → new) and continue the queue (FR5)."""
    text = f"Done: {change.description}."
    if change.total_before != change.total_after:
        text += f" Monthly total {money(change.total_before)} → {money(change.total_after)}."
    if next_question is not None:
        text += f"\n\nNext ({queue_left} left): {question_for(next_question)}"
    elif change.total_before == change.total_after:
        text += f" Monthly total stays {money(change.total_after)}."
    return BotReply(text, rephrasable=next_question is None)


def all_confirmed_suffix(total: Decimal) -> str:
    """Appended when the confirmation queue becomes empty."""
    return (
        f"\n\nAll charges are confirmed. Your recurring total is {money(total)} a month. "
        'Say "summary" for the breakdown or "export as csv".'
    )


def what_if_reply(result: WhatIf, cands: dict[str, RecurringCandidate]) -> BotReply:
    """Hypothetical savings (UC6); states that nothing was changed."""
    names = join_names([label(cands[c]) for c in result.cancelled]) or "nothing in your total"
    text = (
        f"If you cancelled {names}, you would save {money(result.monthly_saving)} a month "
        f"({money(result.yearly_saving)} a year). Your monthly total would go from "
        f"{money(result.total_now)} to {money(result.total_after)}."
    )
    if result.not_counted:
        skipped = join_names([label(cands[c]) for c in result.not_counted])
        verb = "is" if len(result.not_counted) == 1 else "are"
        text += f" ({skipped} {verb} not in your total yet, so it saves nothing.)"
    text += " I have not changed anything."
    return BotReply(text, rephrasable=True)


def summary_reply(
    breakdown: MonthlyBreakdown,
    pending: list[RecurringCandidate],
    cancelled: list[RecurringCandidate],
) -> BotReply:
    """Final summary (FR8): breakdown, totals, savings, pending items."""
    rows = [
        {
            "Charge": line.merchant + (f" ({line.plan_label})" if line.plan_label else ""),
            "Frequency": line.frequency.value,
            "Amount": money(line.amount),
            "Per month": money(line.monthly),
        }
        for line in breakdown.lines
    ]
    text = (
        f"You have {plural(len(breakdown.lines), 'recurring charge')} totalling "
        f"**{money(breakdown.total)} a month** ({money(breakdown.yearly_total)} a year)."
    )
    if cancelled:
        saved = sum(
            (monthly_equivalent(c.typical_amount, c.frequency) for c in cancelled), Decimal("0.00")
        )
        text += (
            f" Cancelled so far: {join_names([label(c) for c in cancelled])}, saving "
            f"{money(saved)} a month."
        )
    if breakdown.lines:
        top = breakdown.lines[0]
        text += (
            f" The largest is {top.merchant} at {money(top.monthly)} a month; review it "
            "first if you want to save more."
        )
    if pending:
        needs, is_ = ("needs", "is") if len(pending) == 1 else ("need", "are")
        text += (
            f" {plural(len(pending), 'charge')} still {needs} confirmation and {is_} not counted."
        )
    return BotReply(text, table=rows)


def spend_reply(
    c: RecurringCandidate | None, year: int, month: int, amount: Decimal, txn_ids: list[str]
) -> BotReply:
    """Answer "how much did X cost in <month>" from evidence (FR6)."""
    when = f"{MONTH_NAMES[month - 1]} {year}"
    who = label(c) if c else "your recurring charges"
    if not txn_ids:
        return BotReply(f"There was no charge for {who} in {when}.")
    noun = "transaction" if len(txn_ids) == 1 else "transactions"
    subject = who[0].upper() + who[1:]
    return BotReply(f"{subject} cost {money(amount)} in {when} ({noun} {', '.join(txn_ids)}).")


def export_attachment(breakdown: MonthlyBreakdown, fmt: str, statement: str) -> Attachment:
    """CSV or Markdown export of the confirmed breakdown with totals (FR8)."""
    header = ["merchant", "plan", "frequency", "amount_inr", "monthly_inr"]
    rows = [
        [
            line.merchant,
            line.plan_label or "",
            line.frequency.value,
            f"{line.amount:.2f}",
            f"{line.monthly:.2f}",
        ]
        for line in breakdown.lines
    ]
    totals = [
        ["TOTAL (monthly)", "", "", "", f"{breakdown.total:.2f}"],
        ["TOTAL (yearly)", "", "", "", f"{breakdown.yearly_total:.2f}"],
    ]
    if fmt == "markdown":
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(r) + " |" for r in rows + totals]
        return Attachment(f"recurring_{statement}.md", "text/markdown", "\n".join(lines) + "\n")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows([header, *rows, *totals])
    return Attachment(f"recurring_{statement}.csv", "text/csv", buffer.getvalue())


HELP_TEXT = (
    "I find recurring charges (subscriptions, bills, EMIs) in a bank statement and work out "
    "what you pay each month. Try:\n"
    '- "load the salaried sample" (or student / family, or upload a CSV)\n'
    '- "yes" / "no, that\'s food" / "it\'s yearly" when I ask about a charge\n'
    '- "Spotify is actually ₹199", "I cancelled the gym", "undo"\n'
    '- "why did you flag it?", "how much was Netflix in August?"\n'
    '- "what if I cancel Netflix and Spotify?", "summary", "export as csv"'
)


# ------------------------------------------------------------------------- rephrase
def numbers_in(text: str) -> set[Decimal]:
    """All numbers in a text, normalised (``₹1,499.00`` and ``1499`` are equal)."""
    found: set[Decimal] = set()
    for raw in _NUMBER.findall(text):
        try:
            found.add(Decimal(raw.replace(",", "")).normalize())
        except InvalidOperation:
            continue
    return found


REPHRASE_SYSTEM = (
    "Rewrite the assistant message to sound friendly and natural, in at most two sentences "
    "more than the original. Keep every number, amount and name exactly as written. "
    "Do not add any new numbers, advice or facts. Return only the rewritten message."
)


def safe_rephrase(reply: BotReply, llm: TextLLM | None) -> tuple[BotReply, str]:
    """Optionally rephrase ``reply.text`` with an LLM, keeping every number.

    Returns:
        (reply to show, outcome) where outcome is ``template`` (not attempted),
        ``rephrased``, ``rejected_numbers`` or ``llm_error``. Never raises.
    """
    if llm is None or not reply.rephrasable:
        return reply, "template"
    try:
        candidate = llm.generate_text(REPHRASE_SYSTEM, reply.text).strip()
    except Exception as exc:  # boundary: any provider failure keeps the template
        logger.warning("rephrase failed (%s); using template", type(exc).__name__)
        return reply, "llm_error"
    if not candidate or numbers_in(candidate) != numbers_in(reply.text):
        logger.info("rephrase rejected: numbers differ from template")
        return reply, "rejected_numbers"
    return BotReply(
        candidate, reply.table, reply.attachment, reply.rephrasable, reply.options
    ), "rephrased"
