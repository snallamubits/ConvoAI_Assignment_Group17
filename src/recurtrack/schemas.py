"""Shared data contracts between the four modules.

Why a shared module: M1 (NLU), M2 (detection), M3 (dialogue) and M4 (UI/integration)
are built and committed by different people. Fixing the data shapes up front lets
them work in parallel and makes every hand-over point explicit and validated.

Rules for these models:

* Money is ``Decimal`` (never float) so totals are exact to the paisa.
* All models are immutable (``frozen=True``); a correction creates a new object,
  which makes the dialogue manager's undo / old -> new diff straightforward.
* No business logic lives here, only shape and range validation.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Frozen(BaseModel):
    """Base class: immutable, rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Statement data (produced by M2 ingest)
# --------------------------------------------------------------------------- #
class TxnType(StrEnum):
    """Direction of money flow on the statement."""

    DEBIT = "debit"
    CREDIT = "credit"


class Transaction(_Frozen):
    """One validated statement row.

    Attributes:
        txn_id: Unique id within a statement (e.g. ``SAL-00042``).
        date: Posting date.
        description: Raw bank descriptor, untrusted text (may contain injection attempts).
        amount: Positive amount in INR; direction is carried by ``type``.
        type: Debit or credit.
    """

    txn_id: str = Field(min_length=1, max_length=64)
    date: dt.date
    description: str = Field(min_length=1, max_length=512)
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    type: TxnType


# --------------------------------------------------------------------------- #
# Merchant normalisation (produced by M1, consumed by M2)
# --------------------------------------------------------------------------- #
class MatchMethod(StrEnum):
    """How a raw descriptor was mapped to a canonical merchant."""

    EXACT = "exact"
    ALIAS = "alias"
    FUZZY = "fuzzy"
    UNKNOWN = "unknown"


class MerchantMatch(_Frozen):
    """Result of normalising a raw descriptor such as ``NETFLIX.COM 845912``.

    ``canonical`` is a stable merchant key (``"Netflix"``). For UNKNOWN matches it is
    a cleaned version of the descriptor so that grouping still works.
    """

    raw: str
    canonical: str = Field(min_length=1)
    method: MatchMethod
    score: float = Field(ge=0.0, le=100.0)
    category: str | None = None
    subscription_capable: bool = False


# --------------------------------------------------------------------------- #
# Detection output (produced by M2, consumed by M3/M4)
# --------------------------------------------------------------------------- #
class Frequency(StrEnum):
    """Billing frequency of a recurring charge."""

    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    IRREGULAR = "irregular"


class AmbiguityReason(StrEnum):
    """Why a candidate needs the user to confirm it (FR3)."""

    MIXED_MERCHANT = "mixed_merchant"  # e.g. Swiggy One plus food orders, same descriptor
    VARIABLE_AMOUNT = "variable_amount"  # e.g. electricity bill
    PRICE_CHANGE = "price_change"  # e.g. Spotify 119 -> 139
    FEW_OCCURRENCES = "few_occurrences"  # only 2 charges in the window
    SINGLE_OCCURRENCE = "single_occurrence"  # one charge from a subscription-type merchant
    MULTIPLE_PLANS = "multiple_plans"  # same merchant, two distinct regular amounts
    IRREGULAR_INTERVAL = "irregular_interval"


class CandidateStatus(StrEnum):
    """Lifecycle of a candidate inside the dialogue."""

    DETECTED = "detected"  # confident, no question needed
    AMBIGUOUS = "ambiguous"  # must be confirmed by the user
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"  # user said they cancelled it


class Evidence(_Frozen):
    """Everything needed to answer "why did you flag it?" (FR6)."""

    txn_ids: tuple[str, ...] = Field(min_length=1)
    dates: tuple[dt.date, ...] = Field(min_length=1)
    amounts: tuple[Decimal, ...] = Field(min_length=1)
    interval_median_days: float | None = None
    interval_std_days: float | None = None
    amount_cv: float | None = Field(default=None, ge=0.0)  # coefficient of variation
    notes: tuple[str, ...] = ()

    @field_validator("amounts")
    @classmethod
    def _amounts_positive(cls, v: tuple[Decimal, ...]) -> tuple[Decimal, ...]:
        if any(a <= 0 for a in v):
            raise ValueError("evidence amounts must be positive")
        return v


class RecurringCandidate(_Frozen):
    """A possible recurring charge for one merchant (and plan)."""

    candidate_id: str = Field(min_length=1)
    merchant: str = Field(min_length=1)
    plan_label: str | None = None
    frequency: Frequency
    typical_amount: Decimal = Field(gt=0)
    confidence: float = Field(ge=0.0, le=1.0)
    status: CandidateStatus
    reasons: tuple[AmbiguityReason, ...] = ()
    evidence: Evidence
