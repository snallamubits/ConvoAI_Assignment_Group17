"""Rule-based entity extraction and text normalisation (owner: M1).

Why rules and not a learned NER model: amounts, months, frequencies and ordinals follow a
few fixed patterns ("₹199", "rs 199", "March", "every 3 months", "the second one").
Regexes are exact, explainable, need no training data, and run in microseconds. Merchant
names use fuzzy matching (``MerchantNormaliser.find_in_text``) because users misspell them.

``mask_entities`` also feeds the intent classifier: "Spotify is actually ₹199" becomes
"<merchant> is actually <amount>", so the classifier learns the *shape* of a correction,
not specific merchants or numbers.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from recurtrack.nlu.intents import Entities
from recurtrack.nlu.merchant_normaliser import MerchantNormaliser
from recurtrack.schemas import Frequency

MAX_INPUT_CHARS = 500

MONTHS: dict[str, int] = {
    name: i
    for i, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}
_MONTH_RE = re.compile(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

_FREQUENCY_PATTERNS: list[tuple[Frequency, re.Pattern[str]]] = [
    (Frequency.WEEKLY, re.compile(r"\b(weekly|every week|per week|a week|each week)\b")),
    (
        Frequency.QUARTERLY,
        re.compile(r"\b(quarterly|every (3|three) months|per quarter|each quarter|a quarter)\b"),
    ),
    (
        Frequency.YEARLY,
        re.compile(
            r"\b(yearly|annual|annually|every year|per year|a year|each year"
            r"|per annum|once a year)\b"
        ),
    ),
    (Frequency.MONTHLY, re.compile(r"\b(monthly|every month|per month|a month|each month)\b")),
]

# Currency-marked amounts first ("₹199", "rs. 1,499", "199 rupees", "INR 99").
_CURRENCY_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d{1,2})?)"
    r"|(\d[\d,]*(?:\.\d{1,2})?)\s*(?:rupees|rs\b|inr\b|/-)"
)
_BARE_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d{1,2})?)(?![\w.])")

_ORDINALS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "last": -1,
}
_ORDINAL_RE = re.compile(r"\b(" + "|".join(_ORDINALS) + r")\b(?:\s+(?:one|charge|item|plan))?")
_REFERENCE_RE = re.compile(r"\b(it|its|that|thats|this|that one|this one|the same|those|them)\b")
_EXPORT_RE = re.compile(r"\b(csv|markdown|md|excel|spreadsheet)\b")
_STATEMENT_RE = re.compile(r"\b(student|salaried|family)\b")


def normalise_text(text: str) -> str:
    """Unicode-normalise, drop control characters, collapse spaces, cap the length.

    The cap protects the classifier and the LLM prompt from very long inputs (FR9).
    ``₹`` is kept because it marks amounts.
    """
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()[:MAX_INPUT_CHARS]


def _to_decimal(raw: str) -> Decimal | None:
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None
    return value if value > 0 else None


def extract_amount(text: str) -> Decimal | None:
    """First currency amount; if none, a bare number that is not a year or a day.

    ``"spotify is actually 199"`` -> 199; ``"in march 2026"`` -> None;
    ``"the 2nd one"`` -> None (ordinal).
    """
    lowered = text.lower()
    match = _CURRENCY_AMOUNT.search(lowered)
    if match:
        return _to_decimal(match.group(1) or match.group(2))
    without_dates = _YEAR_RE.sub(" ", _MONTH_RE.sub(" ", lowered))
    for m in _BARE_NUMBER.finditer(without_dates):
        value = _to_decimal(m.group(1))
        if value is not None:
            return value
    return None


def extract_frequency(text: str) -> Frequency | None:
    """Frequency word or phrase, if any (checked from most to least specific)."""
    lowered = text.lower()
    for frequency, pattern in _FREQUENCY_PATTERNS:
        if pattern.search(lowered):
            return frequency
    return None


def extract_month(text: str) -> tuple[int | None, int | None]:
    """(month, year) mentioned in the text; either may be None.

    "may" is a common English word ("may I export"), so it only counts as a month when
    followed by a year or preceded by "in"/"for"/"during".
    """
    lowered = text.lower()
    year_match = _YEAR_RE.search(lowered)
    year = int(year_match.group(1)) if year_match else None
    for m in _MONTH_RE.finditer(lowered):
        word = m.group(1)
        if word == "may":
            before = lowered[: m.start()].split()[-1:] or [""]
            if before[0] not in {"in", "for", "during", "of"} and year is None:
                continue
        return MONTHS[word], year
    return None, year


def extract_ordinal(text: str) -> int | None:
    """``"the second one"`` -> 2, ``"the last one"`` -> -1."""
    m = _ORDINAL_RE.search(text.lower())
    return _ORDINALS[m.group(1)] if m else None


def extract_export_format(text: str) -> str | None:
    """``csv`` or ``markdown`` (``excel``/``spreadsheet`` map to csv)."""
    m = _EXPORT_RE.search(text.lower())
    if not m:
        return None
    return "markdown" if m.group(1) in {"markdown", "md"} else "csv"


def extract_entities(
    text: str, normaliser: MerchantNormaliser, known_merchants: set[str] | None = None
) -> Entities:
    """All rule-based slots for one utterance.

    Args:
        text: Normalised user text.
        normaliser: Merchant matcher (alias + fuzzy).
        known_merchants: Merchants in the loaded statement. When given, only these can
            be recognised, which removes most false merchant matches.
    """
    lowered = text.lower()
    month, year = extract_month(text)
    statement = _STATEMENT_RE.search(lowered)
    return Entities(
        merchants=tuple(normaliser.find_in_text(text, allowed=known_merchants)),
        amount=extract_amount(text),
        frequency=extract_frequency(text),
        month=month,
        year=year,
        ordinal=extract_ordinal(text),
        has_reference=bool(_REFERENCE_RE.search(lowered)),
        export_format=extract_export_format(text),
        statement=statement.group(1) if statement else None,
    )


def _mask_month(m: re.Match[str]) -> str:
    """Mask a month name, except "may" used as a verb (same rule as ``extract_month``)."""
    if m.group(1) != "may":
        return " zmonth "
    before = m.string[: m.start()].split()[-1:] or [""]
    return " zmonth " if before[0] in {"in", "for", "during", "of"} else m.group(0)


def mask_entities(text: str, normaliser: MerchantNormaliser) -> str:
    """Replace slot values with placeholder tokens for the intent classifier.

    Order matters: amounts before bare numbers, months before merchants ("may").
    """
    masked = text.lower()
    masked = _CURRENCY_AMOUNT.sub(" zamount ", masked)
    masked = _MONTH_RE.sub(_mask_month, masked)
    masked = _YEAR_RE.sub(" zyear ", masked)
    masked = _BARE_NUMBER.sub(" zamount ", masked)
    for name in normaliser.find_in_text(masked):
        info = normaliser.info(name)
        if info is None:
            continue
        for alias in sorted((*info.aliases, *info.keywords), key=len, reverse=True):
            masked = re.sub(rf"\b{re.escape(alias.lower())}\b", " zmerchant ", masked)
    return re.sub(r"\s+", " ", masked).strip()
