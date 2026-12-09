"""Shared INR formatting so every module shows money the same way (shared utility).

Lives outside the member packages because detection (M2) explanations and dialogue (M3)
replies must agree: "₹1,92,672.72" in one place and "₹192,672.72" in another would make
the number-consistency check and the transcripts confusing.
"""

from __future__ import annotations

from decimal import Decimal


def indian_grouping(value: Decimal) -> str:
    """``192672.72`` -> ``1,92,672.72`` (Indian lakh/crore digit grouping, 2 decimals)."""
    sign = "-" if value < 0 else ""
    whole, _, paise = f"{abs(value):.2f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return sign + ",".join([*groups, tail]) + "." + paise


def money(value: Decimal) -> str:
    """``₹1,499`` for whole rupees, ``₹1,92,672.72`` otherwise."""
    text = indian_grouping(value)
    return "₹" + (text[:-3] if text.endswith(".00") else text)


def join_names(names: list[str]) -> str:
    """Readable list: "A", "A and B", "A, B and C" ("" for an empty list)."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def plural(n: int, noun: str) -> str:
    """'1 charge', '3 charges' (regular English plurals only)."""
    return f"{n} {noun}" + ("" if n == 1 else "s")
