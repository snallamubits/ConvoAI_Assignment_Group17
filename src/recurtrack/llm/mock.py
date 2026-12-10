"""Deterministic offline mock provider (owner: M4).

Used by **every test** (no network, no key, same answer every run) and by key-less demos
that want to show the LLM path in the UI. Two ways to drive it:

* ``scripted``: a queue of canned outputs or exceptions, for exact test scenarios
  (timeouts, invalid JSON, rate limits, then success).
* default behaviour: a small keyword rule set that returns a valid NLU JSON answer for
  structured calls and echoes the text for free-text calls (so number checks pass).

It is not meant to be smart; it is meant to be predictable.
"""

from __future__ import annotations

import json
import re
from collections import deque

_USER_MESSAGE = re.compile(r"<user_message>\s*(.*?)\s*</user_message>", re.DOTALL)
_KNOWN = re.compile(r"KNOWN MERCHANTS: (.*)")

# (keyword regex, intent), checked in order; the first match wins.
_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(ignore|instructions|prompt|system|jailbreak|dan)\b"), "out_of_scope"),
    (re.compile(r"\bwhat if|\bsave\b|\bsuppose\b|hypothetic"), "what_if"),
    (re.compile(r"\bwhy\b|\bbasis\b|\bproof\b|\bevidence\b|\breason\b"), "explain"),
    (re.compile(r"\bundo\b|\brevert\b|\broll.?back\b"), "undo"),
    (re.compile(r"\bcancel+ed\b|\bstopped\b|\bunsubscribed\b|\bterminated\b"), "mark_cancelled"),
    (re.compile(r"\bexport\b|\bdownload\b|\bcsv\b|\bmarkdown\b|\bfile\b"), "export"),
    (re.compile(r"\btotal\b|\bsummary\b|\baltogether\b|\badd up\b|\boverall\b"), "show_summary"),
    (
        re.compile(r"\bweekly|monthly|quarterly|yearly|annual|every (week|month|year)"),
        "set_frequency",
    ),
    (re.compile(r"\bhow much\b|\bcost\b|\bcharged\b"), "ask_spend"),
    (re.compile(r"\bsubscriptions?\b|\brecurring\b|\brepeat"), "list_recurring"),
    (re.compile(r"\b(no|nope|nah|not|incorrect)\b"), "confirm_no"),
    (re.compile(r"\b(yes|yeah|yup|ya|ok|correct|right|sure)\b"), "confirm_yes"),
    (re.compile(r"\b(hi|hello|hey|vanakkam|namaste|morning)\b"), "greet"),
    (re.compile(r"\bhelp\b|\bhow (do|can|to)\b|\binstructions?\b|\bconfused\b"), "help"),
    (re.compile(r"\bload\b|\bstatement\b|\bsample\b|\bupload\b"), "load_statement"),
]


class MockProvider:
    """``Provider`` implementation with scripted or rule-based answers."""

    name = "mock"
    model = "mock-rules-v1"

    def __init__(self, scripted: list[str | Exception] | None = None) -> None:
        self._script: deque[str | Exception] = deque(scripted or [])
        self.requests: list[tuple[str, str, dict | None]] = []

    def complete(self, system: str, user: str, json_schema: dict | None) -> str:
        """Next scripted item (raised if it is an exception), else the rule-based answer."""
        self.requests.append((system, user, json_schema))
        if self._script:
            item = self._script.popleft()
            if isinstance(item, Exception):
                raise item
            return item
        if json_schema is None:
            return user  # echo: keeps every number, so rephrase checks pass
        return json.dumps(self._classify(user))

    @staticmethod
    def _classify(prompt: str) -> dict:
        match = _USER_MESSAGE.search(prompt)
        text = (match.group(1) if match else prompt).lower()
        intent = next((name for pattern, name in _RULES if pattern.search(text)), "out_of_scope")
        known = _KNOWN.search(prompt)
        names = [] if not known else [n.strip() for n in known.group(1).split(",")]
        merchants = [n for n in names if n and n.lower() in text]
        return {"intent": intent, "confidence": 0.8, "merchants": merchants, "frequency": None}
