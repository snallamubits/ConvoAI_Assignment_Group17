"""Shared data-contract tests (recurtrack.schemas)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from recurtrack.schemas import (
    CandidateStatus,
    Evidence,
    Frequency,
    RecurringCandidate,
    Transaction,
    TxnType,
)


def make_txn(**overrides) -> Transaction:
    data = {
        "txn_id": "T-1",
        "date": "2026-06-01",
        "description": "NETFLIX.COM 1",
        "amount": "649.00",
        "type": "debit",
    } | overrides
    return Transaction.model_validate(data)


def make_evidence() -> Evidence:
    return Evidence(txn_ids=("T-1",), dates=(dt.date(2026, 6, 1),), amounts=(Decimal("649"),))


def test_transaction_parses_strings_to_typed_values():
    txn = make_txn()
    assert txn.date == dt.date(2026, 6, 1)
    assert txn.amount == Decimal("649.00")
    assert txn.type is TxnType.DEBIT


@pytest.mark.parametrize(
    "bad",
    [
        {"amount": "0"},
        {"amount": "-5"},
        {"amount": "1.234"},
        {"type": "refund"},
        {"description": ""},
        {"date": "2026-13-01"},
    ],
)
def test_transaction_rejects_invalid_rows(bad):
    with pytest.raises(ValidationError):
        make_txn(**bad)


def test_models_are_immutable_and_reject_unknown_fields():
    txn = make_txn()
    with pytest.raises(ValidationError):
        txn.amount = Decimal("1")  # type: ignore[misc]
    with pytest.raises(ValidationError):
        make_txn(category="food")


def test_candidate_confidence_bounds():
    base = dict(
        candidate_id="c1",
        merchant="Netflix",
        frequency=Frequency.MONTHLY,
        typical_amount=Decimal("649"),
        status=CandidateStatus.DETECTED,
        evidence=make_evidence(),
    )
    assert RecurringCandidate(confidence=0.9, **base).confidence == 0.9
    with pytest.raises(ValidationError):
        RecurringCandidate(confidence=1.5, **base)
