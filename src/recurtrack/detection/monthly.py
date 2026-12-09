"""Normalise recurring charges to a monthly figure and total them (owner: M2, FR4).

All arithmetic is ``Decimal`` and rounded half-up to the paisa only at the end of each
line, so the breakdown always adds up to the total shown to the user.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from recurtrack.schemas import CandidateStatus, Evidence, Frequency, RecurringCandidate

PAISA = Decimal("0.01")
MONTHLY_FACTOR: dict[Frequency, Decimal] = {
    Frequency.WEEKLY: Decimal(52) / Decimal(12),
    Frequency.MONTHLY: Decimal(1),
    Frequency.QUARTERLY: Decimal(1) / Decimal(3),
    Frequency.YEARLY: Decimal(1) / Decimal(12),
}
# Statuses that count towards "what you pay every month".
ACTIVE_STATUSES = frozenset({CandidateStatus.DETECTED, CandidateStatus.CONFIRMED})


def to_paisa(value: Decimal) -> Decimal:
    """Round to two decimals, half-up."""
    return value.quantize(PAISA, rounding=ROUND_HALF_UP)


def monthly_equivalent(amount: Decimal, frequency: Frequency) -> Decimal:
    """Monthly cost of a charge: yearly ÷ 12, quarterly ÷ 3, weekly × 52/12.

    Raises:
        ValueError: for ``IRREGULAR``, which has no defined monthly rate.
    """
    if frequency not in MONTHLY_FACTOR:
        raise ValueError(f"no monthly equivalent for frequency {frequency.value!r}")
    return to_paisa(amount * MONTHLY_FACTOR[frequency])


@dataclass(frozen=True)
class MonthlyLine:
    """One row of the monthly breakdown table."""

    candidate_id: str
    merchant: str
    plan_label: str | None
    frequency: Frequency
    amount: Decimal
    monthly: Decimal


@dataclass(frozen=True)
class MonthlyBreakdown:
    """Breakdown rows plus totals; ``total`` is exactly the sum of the rows."""

    lines: tuple[MonthlyLine, ...]
    total: Decimal

    @property
    def yearly_total(self) -> Decimal:
        """Monthly total × 12."""
        return to_paisa(self.total * 12)


def monthly_breakdown(
    candidates: Iterable[RecurringCandidate], statuses: frozenset = ACTIVE_STATUSES
) -> MonthlyBreakdown:
    """Monthly figure for every candidate whose status is in ``statuses``.

    Irregular candidates are skipped: they cannot be normalised and the dialogue asks
    the user for a frequency first. Lines are sorted by monthly cost, highest first.
    """
    lines = [
        MonthlyLine(
            candidate_id=c.candidate_id,
            merchant=c.merchant,
            plan_label=c.plan_label,
            frequency=c.frequency,
            amount=c.typical_amount,
            monthly=monthly_equivalent(c.typical_amount, c.frequency),
        )
        for c in candidates
        if c.status in statuses and c.frequency in MONTHLY_FACTOR
    ]
    lines.sort(key=lambda line: (-line.monthly, line.merchant))
    return MonthlyBreakdown(tuple(lines), sum((line.monthly for line in lines), Decimal("0.00")))


def spend_in_month(evidence: Evidence, year: int, month: int) -> Decimal:
    """Actual amount charged in a calendar month, from the evidence (FR6).

    Returns ``Decimal("0.00")`` when nothing was charged that month.
    """
    return sum(
        (
            a
            for d, a in zip(evidence.dates, evidence.amounts, strict=True)
            if (d.year, d.month) == (year, month)
        ),
        Decimal("0.00"),
    )


def statement_months(evidence: Evidence) -> list[tuple[int, int]]:
    """Distinct (year, month) pairs present in the evidence, ascending."""
    return sorted({(d.year, d.month) for d in evidence.dates})
