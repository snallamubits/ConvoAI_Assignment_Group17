"""Evidence objects and plain-language explanations for detection decisions (owner: M2).

Every candidate carries an ``Evidence`` record (transaction ids, dates, amounts, interval
statistics). "Why did you flag it?" (FR6, UC5) is answered from that record only, so
the answer is reproducible and cannot be invented by an LLM.
"""

from __future__ import annotations

from recurtrack.detection.recurrence import IntervalStats
from recurtrack.formatting import money, plural
from recurtrack.schemas import AmbiguityReason, Evidence, RecurringCandidate, Transaction

REASON_TEXT: dict[AmbiguityReason, str] = {
    AmbiguityReason.MIXED_MERCHANT: "the same merchant also has other, non-recurring spending",
    AmbiguityReason.VARIABLE_AMOUNT: "the amount changes from charge to charge",
    AmbiguityReason.PRICE_CHANGE: "the price changed during the statement period",
    AmbiguityReason.FEW_OCCURRENCES: "it appears only twice, so the pattern is not proven",
    AmbiguityReason.SINGLE_OCCURRENCE: "it appears only once, so I cannot see how often it repeats",
    AmbiguityReason.MULTIPLE_PLANS: "this merchant has more than one regular charge (plans)",
    AmbiguityReason.IRREGULAR_INTERVAL: "the gaps between charges are uneven",
}


def build_evidence(
    txns: tuple[Transaction, ...], stats: IntervalStats | None, cv: float, notes: list[str]
) -> Evidence:
    """Assemble the evidence record for one series."""
    return Evidence(
        txn_ids=tuple(t.txn_id for t in txns),
        dates=tuple(t.date for t in txns),
        amounts=tuple(t.amount for t in txns),
        interval_median_days=None if stats is None else round(stats.median, 1),
        interval_std_days=None if stats is None else round(stats.std, 1),
        amount_cv=round(cv, 4),
        notes=tuple(notes),
    )


def explain_candidate(candidate: RecurringCandidate, max_rows: int = 6) -> list[str]:
    """Plain-language explanation lines, built only from the candidate's evidence.

    Args:
        candidate: The candidate to explain.
        max_rows: How many individual charges to list (most recent last).

    Returns:
        Lines such as ``"6 charges from 2026-06-06 to 2026-11-06"``. The UI or dialogue
        joins them. No LLM is involved.
    """
    ev = candidate.evidence
    label = candidate.merchant + (f" ({candidate.plan_label})" if candidate.plan_label else "")
    lines = [
        f"{label}: {plural(len(ev.txn_ids), 'charge')} from {ev.dates[0]} to {ev.dates[-1]}, "
        f"looks {candidate.frequency.value} at {money(candidate.typical_amount)} "
        f"(confidence {candidate.confidence:.0%})."
    ]
    if ev.interval_median_days is not None:
        lines.append(
            f"Gap between charges: median {ev.interval_median_days:g} days, "
            f"std {ev.interval_std_days:g} days."
        )
    if ev.amount_cv:
        lines.append(f"Amount variation (CV): {ev.amount_cv:.1%}.")
    lines += [f"Needs confirmation because {REASON_TEXT[r]}." for r in candidate.reasons]
    lines += list(ev.notes)
    shown = list(zip(ev.txn_ids, ev.dates, ev.amounts, strict=True))[-max_rows:]
    lines += [f"  {tid}  {d}  {money(a)}" for tid, d, a in shown]
    if len(ev.txn_ids) > max_rows:
        lines.append(f"  ... and {len(ev.txn_ids) - max_rows} earlier charge(s)")
    return lines
