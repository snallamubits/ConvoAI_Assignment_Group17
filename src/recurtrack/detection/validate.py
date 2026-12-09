"""Row- and header-level validation for uploaded statements (owner: M2).

Why a separate module: ingestion (reading bytes) and validation (deciding what a good
row is) change for different reasons. Each validation failure gets a stable error code,
so the UI can explain it and tests can assert on it (FR1, edge case E1).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from recurtrack.schemas import Transaction, TxnType

REQUIRED_COLUMNS: frozenset[str] = frozenset({"date", "description", "amount", "txn_id", "type"})
MAX_DESCRIPTION_CHARS = 200
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_AMOUNT_NOISE = re.compile(r"[₹,\s]|^(?:rs\.?|inr)", re.IGNORECASE)


class RowErrorCode(StrEnum):
    """Why a row was rejected. Values match ``ground_truth.json`` edge labels."""

    INVALID_DATE = "invalid_date"
    INVALID_AMOUNT = "invalid_amount"
    NON_POSITIVE_AMOUNT = "non_positive_amount"
    MISSING_DESCRIPTION = "missing_description"
    MISSING_TXN_ID = "missing_txn_id"
    DUPLICATE_TXN_ID = "duplicate_txn_id"
    INVALID_TYPE = "invalid_type"


@dataclass(frozen=True)
class RowError:
    """A rejected row: 1-based file line number (header is line 1), code and detail."""

    line: int
    code: RowErrorCode
    detail: str


def missing_columns(fieldnames: list[str] | None) -> list[str]:
    """Return required columns absent from the header, sorted (empty list = header OK).

    Header names are compared case-insensitively after stripping whitespace.
    """
    present = {name.strip().lower() for name in (fieldnames or [])}
    return sorted(REQUIRED_COLUMNS - present)


def clean_description(raw: str) -> str:
    """Strip control characters and cap length.

    Descriptors are untrusted text (they may contain prompt-injection attempts). We never
    interpret them; we only make them safe to display and bounded in size.
    """
    return _CONTROL_CHARS.sub(" ", raw).strip()[:MAX_DESCRIPTION_CHARS]


def parse_amount(raw: str) -> Decimal | None:
    """Parse ``"1,499.00"``, ``"₹649"`` or ``"Rs. 99"`` into Decimal; None if not a number."""
    text = _AMOUNT_NOISE.sub("", raw.strip())
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def parse_date(raw: str) -> dt.date | None:
    """Parse ISO dates (``YYYY-MM-DD``) or ``DD/MM/YYYY``; None if invalid."""
    raw = raw.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return dt.datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def validate_row(row: dict[str, str], line: int, seen_ids: set[str]) -> Transaction | RowError:
    """Validate one CSV row and convert it to a ``Transaction``.

    Args:
        row: Mapping of lower-cased column name to raw string value.
        line: 1-based line number in the file, used in error messages.
        seen_ids: Transaction ids already accepted. Updated in place on success.

    Returns:
        A ``Transaction`` or the first ``RowError`` found (checks run in a fixed order,
        so the same bad row always gives the same error).
    """
    txn_id = (row.get("txn_id") or "").strip()
    if not txn_id:
        return RowError(line, RowErrorCode.MISSING_TXN_ID, "txn_id is empty")

    date = parse_date(row.get("date") or "")
    if date is None:
        return RowError(line, RowErrorCode.INVALID_DATE, f"cannot read date {row.get('date')!r}")

    amount = parse_amount(row.get("amount") or "")
    if amount is None:
        return RowError(
            line, RowErrorCode.INVALID_AMOUNT, f"cannot read amount {row.get('amount')!r}"
        )
    if amount <= 0:
        return RowError(line, RowErrorCode.NON_POSITIVE_AMOUNT, f"amount {amount} is not > 0")

    description = clean_description(row.get("description") or "")
    if not description:
        return RowError(line, RowErrorCode.MISSING_DESCRIPTION, "description is empty")

    txn_type = (row.get("type") or "").strip().lower()
    if txn_type not in {t.value for t in TxnType}:
        return RowError(
            line, RowErrorCode.INVALID_TYPE, f"type {row.get('type')!r} is not debit/credit"
        )

    if txn_id in seen_ids:
        return RowError(line, RowErrorCode.DUPLICATE_TXN_ID, f"txn_id {txn_id} repeats")

    seen_ids.add(txn_id)
    return Transaction(
        txn_id=txn_id,
        date=date,
        description=description,
        amount=amount.quantize(Decimal("0.01")),
        type=TxnType(txn_type),
    )
