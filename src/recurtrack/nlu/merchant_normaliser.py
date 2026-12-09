"""Map noisy bank descriptors and user mentions to canonical merchants (owner: M1).

Two jobs, one alias table (``data/merchant_aliases.json``):

1. ``normalise(descriptor)``: used by M2 to group transactions.
   ``"UPI-SWIGGY-SWIGGY@ICICI-482913"`` -> ``Swiggy``.
2. ``find_in_text(user_text)``: used by NLU entity extraction.
   ``"what if I cancel netflx and the gym"`` -> ``["Netflix", "Cult.fit"]``.

Matching strategy, most to least precise:

* **alias**: an alias appears as a whole-token sequence in the cleaned text. Longest
  alias wins, so ``JIOHOTSTAR`` never matches ``JIO``. Token matching (not substring)
  stops ``ACT`` matching inside ``ACTUALLY``.
* **fuzzy**: RapidFuzz ratio between an n-gram of the text and an alias, for aliases of
  at least ``MIN_FUZZY_LEN`` characters only (short aliases like ``LIC`` give too many
  false hits). This handles typos such as ``NETFLX`` / ``spotfy``.
* **unknown**: a cleaned descriptor (reference numbers removed) still groups repeat
  charges from merchants not in the table.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from recurtrack.schemas import MatchMethod, MerchantMatch

DEFAULT_ALIAS_PATH = Path(__file__).resolve().parents[3] / "data" / "merchant_aliases.json"
FUZZY_CUTOFF = 85.0
MIN_FUZZY_LEN = 5

# Reference numbers and payment-rail noise that carry no merchant identity.
_REF_TOKEN = re.compile(r"^(?:[A-Z]{0,2}\d{4,}[A-Z0-9]*|\d+)$")
_NOISE_TOKENS = frozenset(
    {
        "UPI",
        "POS",
        "BBPS",
        "NEFT",
        "IMPS",
        "RTGS",
        "ECS",
        "NACH",
        "ACH",
        "CR",
        "DR",
        "SI",
        "DI",
        "TXN",
        "REF",
        "PAYMENT",
        "PAYMENTS",
        "COM",
        "IN",
        "WWW",
        "ORDER",
        "BILL",
        "SUBS",
        "HTTPS",
        "HTTP",
        "LTD",
        "PVT",
        "THE",
        "ICICI",
        "MKTP",
        "HELP",
        "TRIP",
    }
)


@dataclass(frozen=True)
class PlanPrice:
    """A public list price for a merchant plan (e.g. Amazon Prime, ₹1,499, yearly)."""

    name: str
    amount: Decimal
    frequency: str


@dataclass(frozen=True)
class MerchantInfo:
    """One alias-table entry."""

    canonical: str
    aliases: tuple[str, ...]
    keywords: tuple[str, ...]
    category: str
    subscription_capable: bool
    plans: tuple[PlanPrice, ...]


def tokens(text: str) -> list[str]:
    """Upper-case, split on anything that is not a letter or digit."""
    return [t for t in re.split(r"[^A-Z0-9]+", text.upper()) if t]


def clean_descriptor(descriptor: str) -> list[str]:
    """Tokens of a bank descriptor with reference numbers and rail noise removed."""
    return [t for t in tokens(descriptor) if not _REF_TOKEN.match(t) and t not in _NOISE_TOKENS]


def _contains_sequence(haystack: list[str], needle: list[str]) -> int:
    """Index of the first occurrence of token list ``needle`` in ``haystack``, or -1."""
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i
    return -1


class MerchantNormaliser:
    """Alias-table backed merchant matcher. Stateless after construction, safe to share."""

    def __init__(self, merchants: list[MerchantInfo]) -> None:
        self.merchants = {m.canonical: m for m in merchants}
        # (alias tokens, canonical, is_keyword), longest first so specific aliases win.
        entries: list[tuple[list[str], str, bool]] = []
        for m in merchants:
            entries += [(tokens(a), m.canonical, False) for a in m.aliases]
            entries += [(tokens(k), m.canonical, True) for k in m.keywords]
        self._entries = sorted(entries, key=lambda e: -sum(len(t) for t in e[0]))

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_json(cls, path: Path = DEFAULT_ALIAS_PATH) -> MerchantNormaliser:
        """Load the alias table.

        Raises:
            FileNotFoundError / json.JSONDecodeError / KeyError: on a broken table. This
            is a deployment error, so it is not swallowed.
        """
        raw = json.loads(path.read_text(encoding="utf-8"))["merchants"]
        merchants = [
            MerchantInfo(
                canonical=name,
                aliases=tuple(entry["aliases"]),
                keywords=tuple(entry.get("keywords", [])),
                category=entry["category"],
                subscription_capable=bool(entry["subscription_capable"]),
                plans=tuple(
                    PlanPrice(p["name"], Decimal(p["amount"]), p["frequency"])
                    for p in entry.get("plans", [])
                ),
            )
            for name, entry in raw.items()
        ]
        return cls(merchants)

    def info(self, canonical: str) -> MerchantInfo | None:
        """Alias-table entry for a canonical merchant, or None for unknown merchants."""
        return self.merchants.get(canonical)

    # ------------------------------------------------------------- descriptors
    def normalise(self, descriptor: str) -> MerchantMatch:
        """Map a raw bank descriptor to a ``MerchantMatch``. Never raises."""
        cleaned = clean_descriptor(descriptor)
        for alias_tokens, canonical, is_keyword in self._entries:
            if not is_keyword and _contains_sequence(cleaned, alias_tokens) >= 0:
                return self._match(descriptor, canonical, MatchMethod.ALIAS, 100.0)

        best = self._best_fuzzy(cleaned, include_keywords=False)
        if best is not None:
            canonical, score = best
            return self._match(descriptor, canonical, MatchMethod.FUZZY, score)

        fallback = " ".join(cleaned[:3]).title() or descriptor.strip()[:40] or "Unknown"
        return MerchantMatch(
            raw=descriptor, canonical=fallback, method=MatchMethod.UNKNOWN, score=0.0
        )

    def _match(self, raw: str, canonical: str, method: MatchMethod, score: float) -> MerchantMatch:
        info = self.merchants[canonical]
        return MerchantMatch(
            raw=raw,
            canonical=canonical,
            method=method,
            score=score,
            category=info.category,
            subscription_capable=info.subscription_capable,
        )

    def _best_fuzzy(
        self, text_tokens: list[str], include_keywords: bool, allowed: set[str] | None = None
    ) -> tuple[str, float] | None:
        """Best fuzzy (canonical, score) over 1-3 token n-grams, or None below cutoff."""
        best: tuple[str, float] | None = None
        for alias_tokens, canonical, is_keyword in self._entries:
            if (is_keyword and not include_keywords) or (allowed and canonical not in allowed):
                continue
            alias = " ".join(alias_tokens)
            if len(alias) < MIN_FUZZY_LEN:
                continue
            n = len(alias_tokens)
            for i in range(len(text_tokens) - n + 1):
                score = fuzz.ratio(" ".join(text_tokens[i : i + n]), alias)
                if score >= FUZZY_CUTOFF and (best is None or score > best[1]):
                    best = (canonical, score)
        return best

    # --------------------------------------------------------------- user text
    def find_in_text(self, text: str, allowed: set[str] | None = None) -> list[str]:
        """Canonical merchants mentioned in user text, in order of first mention.

        Args:
            text: The user's utterance.
            allowed: If given, only these merchants can match (the merchants in the
                loaded statement). This stops "emi" matching a loan the user doesn't have.

        Returns:
            Distinct canonical names. Exact alias/keyword matches first; each token span
            is used by one alias only, but a shared keyword ("emi" for two loans) returns
            every merchant it names so the dialogue can ask which one (FR7). Leftover
            tokens are fuzzy-matched for typos.
        """
        text_tokens = tokens(text)
        used = [False] * len(text_tokens)
        claimed: dict[tuple[int, int], list[str]] = {}  # span -> alias tokens that took it
        found: list[tuple[int, str]] = []
        for alias_tokens, canonical, _ in self._entries:
            if allowed is not None and canonical not in allowed:
                continue
            n = len(alias_tokens)
            for i in range(len(text_tokens) - n + 1):
                if text_tokens[i : i + n] != alias_tokens:
                    continue
                same_alias = claimed.get((i, n)) == alias_tokens
                if same_alias or not any(used[i : i + n]):
                    used[i : i + n] = [True] * n
                    claimed[(i, n)] = alias_tokens
                    found.append((i, canonical))

        for i, tok in enumerate(text_tokens):
            if used[i] or len(tok) < MIN_FUZZY_LEN:
                continue
            best = self._best_fuzzy([tok], include_keywords=True, allowed=allowed)
            if best is not None:
                used[i] = True
                found.append((i, best[0]))

        ordered: list[str] = []
        for _, canonical in sorted(found):
            if canonical not in ordered:
                ordered.append(canonical)
        return ordered


@lru_cache(maxsize=1)
def default_normaliser() -> MerchantNormaliser:
    """Process-wide normaliser built from the bundled alias table."""
    return MerchantNormaliser.from_json()
