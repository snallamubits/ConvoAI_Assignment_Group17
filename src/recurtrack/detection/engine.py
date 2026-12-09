"""Detection pipeline: transactions -> scored ``RecurringCandidate`` list (owner: M2).

    transactions ─▶ group_debits ─▶ segment_group ─▶ analyse_series ─▶ candidates
                    (M1 normaliser)   (plans/mixed)    (freq, amount, confidence)

Deterministic: the same transactions always give the same candidates in the same order.
No LLM is involved anywhere in this module.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from decimal import Decimal

from recurtrack.detection.explain import build_evidence
from recurtrack.detection.grouping import Series, group_debits, segment_group
from recurtrack.detection.monthly import to_paisa
from recurtrack.detection.recurrence import (
    VARIABLE_AMOUNT_CV,
    amount_cv,
    classify_frequency,
    confidence_score,
    detect_price_change,
    interval_stats,
    similar_amounts,
)
from recurtrack.formatting import money
from recurtrack.nlu.merchant_normaliser import MerchantNormaliser, default_normaliser
from recurtrack.schemas import (
    AmbiguityReason,
    CandidateStatus,
    Frequency,
    RecurringCandidate,
    Transaction,
)

SINGLE_DEFAULT_FREQUENCY = Frequency.YEARLY  # best guess for a lone subscription charge


@dataclass(frozen=True)
class DetectionResult:
    """Candidates plus the counts the UI shows ("116 transactions, 24 merchants")."""

    candidates: tuple[RecurringCandidate, ...]
    n_transactions: int
    n_debits: int
    n_merchants: int

    @property
    def ambiguous(self) -> tuple[RecurringCandidate, ...]:
        """Candidates the user must confirm, in display order."""
        return tuple(c for c in self.candidates if c.status is CandidateStatus.AMBIGUOUS)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def analyse_series(series: Series, candidate_id: str) -> RecurringCandidate | None:
    """Score one series and turn it into a candidate, or None if it is not recurring.

    Rules:
        * 1 charge: only reached for subscription-capable merchants (see grouping);
          frequency from the plan catalogue, else assumed yearly; always ambiguous.
        * 2 charges: kept only if the amounts are within 2 %; ambiguous (few occurrences).
        * 3+ charges: price step -> PRICE_CHANGE (typical = latest price);
          CV > 2 % -> VARIABLE_AMOUNT (typical = mean).
    """
    txns = series.transactions
    dates = [t.date for t in txns]
    amounts = [t.amount for t in txns]
    reasons = set(series.reasons)
    notes: list[str] = []

    stats = interval_stats(dates)
    if stats is None:
        frequency = series.frequency_hint or SINGLE_DEFAULT_FREQUENCY
        notes.append(
            f"Frequency taken from the {series.plan_label} list price."
            if series.frequency_hint
            else f"Frequency assumed {frequency.value}; please confirm."
        )
    else:
        frequency = classify_frequency(stats.median)
        if frequency is Frequency.IRREGULAR:
            return None
        if stats.missed_periods:
            reasons.add(AmbiguityReason.IRREGULAR_INTERVAL)
            notes.append(f"{stats.missed_periods} expected charge(s) appear to be missing.")

    if len(txns) == 2:
        if not similar_amounts(amounts):
            return None
        reasons.add(AmbiguityReason.FEW_OCCURRENCES)

    cv = amount_cv(amounts)
    step = detect_price_change(amounts)
    if step is not None:
        reasons.add(AmbiguityReason.PRICE_CHANGE)
        typical = amounts[-1]
        notes.append(f"Price changed from {money(step[0])} to {money(step[1])}.")
    elif cv > VARIABLE_AMOUNT_CV:
        reasons.add(AmbiguityReason.VARIABLE_AMOUNT)
        typical = to_paisa(Decimal(str(statistics.fmean(float(a) for a in amounts))))
        notes.append(
            f"Amount varies ({money(min(amounts))} to {money(max(amounts))}); using the average."
        )
    else:
        typical = amounts[-1]

    ordered_reasons = tuple(r for r in AmbiguityReason if r in reasons)  # stable order
    return RecurringCandidate(
        candidate_id=candidate_id,
        merchant=series.merchant,
        plan_label=series.plan_label,
        frequency=frequency,
        typical_amount=typical,
        confidence=confidence_score(stats, cv, len(txns), price_change=step is not None),
        status=CandidateStatus.AMBIGUOUS if ordered_reasons else CandidateStatus.DETECTED,
        reasons=ordered_reasons,
        evidence=build_evidence(txns, stats, cv, notes),
    )


def detect_recurring(
    transactions: tuple[Transaction, ...] | list[Transaction],
    normaliser: MerchantNormaliser | None = None,
) -> DetectionResult:
    """Run the full detection pipeline.

    Args:
        transactions: Validated transactions (from ``detection.ingest``).
        normaliser: Merchant normaliser (M1). Defaults to the bundled alias table.

    Returns:
        ``DetectionResult``: confident candidates first, then ambiguous ones, each block
        sorted by merchant name. Candidate ids are stable slugs (``netflix``,
        ``jio-749-plan``) so the dialogue and tests can refer to them.
    """
    normaliser = normaliser or default_normaliser()
    groups = group_debits(transactions, normaliser)
    candidates: list[RecurringCandidate] = []
    used_ids: set[str] = set()
    for group in groups:
        for series in segment_group(group, normaliser):
            base = _slug(series.merchant + (f" {series.plan_label}" if series.plan_label else ""))
            cid, k = base, 2
            while cid in used_ids:
                cid, k = f"{base}-{k}", k + 1
            candidate = analyse_series(series, cid)
            if candidate is not None:
                used_ids.add(cid)
                candidates.append(candidate)

    candidates.sort(
        key=lambda c: (c.status is CandidateStatus.AMBIGUOUS, c.merchant, c.candidate_id)
    )
    n_debits = sum(1 for t in transactions if t.type.value == "debit")
    return DetectionResult(tuple(candidates), len(transactions), n_debits, len(groups))
