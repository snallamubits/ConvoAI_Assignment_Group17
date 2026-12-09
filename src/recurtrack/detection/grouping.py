"""Group debits by merchant, then split each group into charge *series* (owner: M2).

A merchant group is not always one series:

* **Mixed merchant**: Swiggy One (₹149 every month) + random food orders, same descriptor.
* **Multiple plans**: Jio ₹449 and ₹749 on one bill name; Google One + YouTube Premium.
* **Hidden plan charge**: one ₹1,499 Amazon Prime charge among shopping orders.

Segmentation rule (see ``segment_group``):

1. If the whole group is regular (one charge per period), it is one series. Price
   changes and variable bills are handled later by amount analysis, not by splitting.
2. Otherwise, look for sub-series of *identical* amounts that are regular on their own.
   Subscriptions bill exact amounts. Random spending almost never repeats to the paisa.
3. Remaining charges matching a published plan price become single-occurrence series.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from recurtrack.detection.recurrence import is_regular
from recurtrack.formatting import indian_grouping
from recurtrack.nlu.merchant_normaliser import MerchantNormaliser
from recurtrack.schemas import AmbiguityReason, Frequency, Transaction, TxnType


@dataclass(frozen=True)
class MerchantGroup:
    """All debits for one canonical merchant, sorted by date."""

    merchant: str
    category: str | None
    subscription_capable: bool
    transactions: tuple[Transaction, ...]


@dataclass(frozen=True)
class Series:
    """A candidate charge stream inside one merchant group."""

    merchant: str
    category: str | None
    transactions: tuple[Transaction, ...]
    plan_label: str | None = None
    reasons: frozenset[AmbiguityReason] = field(default_factory=frozenset)
    frequency_hint: Frequency | None = None  # from a plan-price catalogue match


def group_debits(
    transactions: tuple[Transaction, ...] | list[Transaction], normaliser: MerchantNormaliser
) -> list[MerchantGroup]:
    """Normalise every debit descriptor and group by canonical merchant.

    Credits (salary, refunds, transfers in) are dropped: they may be regular, but they
    are not charges. Groups are returned in merchant-name order for determinism.
    """
    buckets: dict[str, list[Transaction]] = {}
    meta: dict[str, tuple[str | None, bool]] = {}
    for txn in transactions:
        if txn.type is not TxnType.DEBIT:
            continue
        match = normaliser.normalise(txn.description)
        buckets.setdefault(match.canonical, []).append(txn)
        meta.setdefault(match.canonical, (match.category, match.subscription_capable))
    return [
        MerchantGroup(
            name,
            meta[name][0],
            meta[name][1],
            tuple(sorted(txns, key=lambda t: (t.date, t.txn_id))),
        )
        for name, txns in sorted(buckets.items())
    ]


def _dates(txns: list[Transaction] | tuple[Transaction, ...]) -> list:
    return [t.date for t in txns]


def exact_amount_clusters(txns: tuple[Transaction, ...]) -> dict[Decimal, list[Transaction]]:
    """Transactions grouped by identical amount (to the paisa), in date order."""
    clusters: dict[Decimal, list[Transaction]] = {}
    for txn in txns:
        clusters.setdefault(txn.amount, []).append(txn)
    return clusters


def overlaps(a: list[Transaction], b: list[Transaction]) -> bool:
    """True if the date ranges of two series overlap (they run at the same time)."""
    return a[0].date <= b[-1].date and b[0].date <= a[-1].date


def segment_group(group: MerchantGroup, normaliser: MerchantNormaliser) -> list[Series]:
    """Split one merchant group into series (possibly none).

    Args:
        group: Debits of one merchant.
        normaliser: Gives access to the merchant's plan-price catalogue.

    Returns:
        Series with structural ambiguity reasons already set (single occurrence, mixed
        merchant, multiple plans). Amount-based reasons are added by the engine.
    """
    txns = group.transactions
    base = {"merchant": group.merchant, "category": group.category}

    if len(txns) == 1:
        if not group.subscription_capable:
            return []
        return [_plan_or_single(group, txns[0], normaliser, mixed=False)]

    if is_regular(_dates(txns)):
        return [Series(transactions=txns, **base)]

    clusters = [
        c for c in exact_amount_clusters(txns).values() if len(c) >= 2 and is_regular(_dates(c))
    ]
    in_clusters = {t.txn_id for c in clusters for t in c}
    residual = [t for t in txns if t.txn_id not in in_clusters]

    reasons: set[AmbiguityReason] = set()
    if residual:
        reasons.add(AmbiguityReason.MIXED_MERCHANT)
    concurrent = any(overlaps(a, b) for i, a in enumerate(clusters) for b in clusters[i + 1 :])
    if concurrent:
        reasons.add(AmbiguityReason.MULTIPLE_PLANS)

    series = [
        Series(
            transactions=tuple(c),
            plan_label=f"₹{_short_amount(c[0].amount)} plan" if concurrent else None,
            reasons=frozenset(reasons),
            **base,
        )
        for c in clusters
    ]
    if group.subscription_capable:
        series += [
            _plan_or_single(group, t, normaliser, mixed=True)
            for t in residual
            if _plan_for(group.merchant, t.amount, normaliser) is not None
        ]
    return series


def _short_amount(amount: Decimal) -> str:
    """``Decimal('749.00')`` -> ``'749'``; ``Decimal('129.50')`` -> ``'129.50'``."""
    text = indian_grouping(amount)
    return text[:-3] if text.endswith(".00") else text


def _plan_for(merchant: str, amount: Decimal, normaliser: MerchantNormaliser):
    """Catalogue plan whose list price equals ``amount`` exactly, or None."""
    info = normaliser.info(merchant)
    if info is None:
        return None
    return next((p for p in info.plans if p.amount == amount), None)


def _plan_or_single(
    group: MerchantGroup, txn: Transaction, normaliser: MerchantNormaliser, mixed: bool
) -> Series:
    """A one-charge series, labelled with the catalogue plan if the price matches."""
    plan = _plan_for(group.merchant, txn.amount, normaliser)
    reasons = {AmbiguityReason.SINGLE_OCCURRENCE}
    if mixed:
        reasons.add(AmbiguityReason.MIXED_MERCHANT)
    return Series(
        merchant=group.merchant,
        category=group.category,
        transactions=(txn,),
        plan_label=plan.name if plan else None,
        reasons=frozenset(reasons),
        frequency_hint=Frequency(plan.frequency) if plan else None,
    )
