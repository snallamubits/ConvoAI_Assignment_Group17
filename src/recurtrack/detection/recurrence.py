"""Pure statistics for recurrence: intervals, frequency bands, amount stability (owner: M2).

Everything here is a pure function of dates/amounts, so it is easy to unit-test and to
explain in the "why did you flag it?" answer.

Frequency bands are in days between consecutive charges. "Monthly" is 26-35 days so
that 28-day telecom plans and 31-day months both count; a calendar-month bucket would
mislabel a 28-day plan that drifts through the month.
"""

from __future__ import annotations

import datetime as dt
import statistics
from dataclasses import dataclass
from decimal import Decimal

from recurtrack.schemas import Frequency

FREQUENCY_BANDS: dict[Frequency, tuple[int, int]] = {
    Frequency.WEEKLY: (6, 8),
    Frequency.MONTHLY: (26, 35),
    Frequency.QUARTERLY: (84, 98),
    Frequency.YEARLY: (350, 380),
}
# Regularity tolerances (days). Tuned with the stress evaluation in
# scripts/evaluate_detection.py (missed payments, ±5 day posting delays); see docs/dev_log.md.
TYPICAL_DEVIATION = (2.0, 0.10)  # MAD of intervals <= max(2 days, 10 % of the period)
WORST_DEVIATION = (4.0, 0.35)  # every interval within max(4 days, 35 % of the period)
MAX_GAP_MULTIPLE = 3  # a gap of up to 3 periods = up to 2 missed payments in a row
VARIABLE_AMOUNT_CV = 0.02  # amount CV above this = "variable bill"
SIMILAR_AMOUNT_TOLERANCE = Decimal("0.02")  # 2 % for two-occurrence series


@dataclass(frozen=True)
class IntervalStats:
    """Interval summary in days.

    Gaps that span several periods (a missed payment) are compared with the matching
    multiple of the median, so one missing month does not make a series irregular.
    """

    median: float
    std: float
    max_deviation: float  # largest |gap - k * median| (k = periods the gap spans)
    mad: float  # median of those deviations
    missed_periods: int  # sum of (k - 1) over all gaps
    max_multiple: int  # largest k seen


def interval_days(dates: list[dt.date]) -> list[int]:
    """Days between consecutive dates (input must be sorted)."""
    return [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]


def interval_stats(dates: list[dt.date]) -> IntervalStats | None:
    """Interval statistics; None if fewer than two dates or the median gap is 0 days."""
    gaps = interval_days(dates)
    if not gaps:
        return None
    median = float(statistics.median(gaps))
    if median <= 0:
        return None
    multiples = [max(1, round(g / median)) for g in gaps]
    deviations = [abs(g - k * median) for g, k in zip(gaps, multiples, strict=True)]
    per_period = [g / k for g, k in zip(gaps, multiples, strict=True)]
    return IntervalStats(
        median=median,
        std=float(statistics.pstdev(per_period)) if len(gaps) > 1 else 0.0,
        max_deviation=max(deviations),
        mad=float(statistics.median(deviations)),
        missed_periods=sum(k - 1 for k in multiples),
        max_multiple=max(multiples),
    )


def classify_frequency(median_days: float) -> Frequency:
    """Map a median interval to a frequency band, or IRREGULAR if it fits none."""
    for frequency, (low, high) in FREQUENCY_BANDS.items():
        if low <= median_days <= high:
            return frequency
    return Frequency.IRREGULAR


def _tolerance(rule: tuple[float, float], median_days: float) -> float:
    floor, fraction = rule
    return max(floor, fraction * median_days)


def is_regular(dates: list[dt.date]) -> bool:
    """True if charges follow a known frequency band.

    Conditions: the median gap is in a band; typical (MAD) and worst deviations are within
    tolerance; no gap spans more than ``MAX_GAP_MULTIPLE`` periods; and at most one in
    three gaps hides a missed payment (otherwise the "period" itself is in doubt).
    """
    stats = interval_stats(dates)
    if stats is None or classify_frequency(stats.median) is Frequency.IRREGULAR:
        return False
    n_gaps = len(dates) - 1
    return (
        stats.mad <= _tolerance(TYPICAL_DEVIATION, stats.median)
        and stats.max_deviation <= _tolerance(WORST_DEVIATION, stats.median)
        and stats.max_multiple <= MAX_GAP_MULTIPLE
        and stats.missed_periods <= max(1, n_gaps // 3)
    )


def amount_cv(amounts: list[Decimal]) -> float:
    """Coefficient of variation (population std / mean); 0.0 for a single amount."""
    if len(amounts) < 2:
        return 0.0
    values = [float(a) for a in amounts]
    return statistics.pstdev(values) / statistics.fmean(values)


def detect_price_change(amounts: list[Decimal]) -> tuple[Decimal, Decimal] | None:
    """Detect one step change: a constant run followed by a different constant run.

    ``[119, 119, 119, 139, 139, 139]`` -> ``(119, 139)``. Needs at least 3 charges.
    Returns None for constant, noisy or multi-step series.
    """
    if len(amounts) < 3:
        return None
    runs: list[Decimal] = [amounts[0]]
    for a in amounts[1:]:
        if a != runs[-1]:
            runs.append(a)
    return (runs[0], runs[1]) if len(runs) == 2 else None


def similar_amounts(amounts: list[Decimal]) -> bool:
    """True if all amounts are within ``SIMILAR_AMOUNT_TOLERANCE`` of the largest."""
    top = max(amounts)
    return all((top - a) / top <= SIMILAR_AMOUNT_TOLERANCE for a in amounts)


def confidence_score(stats: IntervalStats | None, cv: float, n: int, price_change: bool) -> float:
    """Evidence-based confidence in [0, 1] that a series is a real recurring charge.

    Weights: interval regularity 0.4, amount stability 0.3, number of occurrences 0.3.
    A clean price step counts as fairly stable (0.8) instead of being penalised as noise.
    Single occurrences (no interval) get a fixed low regularity of 0.2. Each missed
    payment costs 0.15 regularity.
    """
    if stats is None:
        regularity = 0.2
    else:
        regularity = 1 - min(stats.mad / stats.median + 0.15 * stats.missed_periods, 1.0)
    stability = 0.8 if price_change else 1 - min(cv * 5, 1.0)
    occurrences = min(n / 4, 1.0)
    return round(0.4 * regularity + 0.3 * stability + 0.3 * occurrences, 2)
