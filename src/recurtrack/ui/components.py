"""UI helpers with no Streamlit calls, so they are unit-testable (owner: M4).

``streamlit_app.py`` only renders what these functions return. Keeping the shaping logic
here means the "what is shown" part of the UI has ordinary pytest coverage.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd

from recurtrack.detection.monthly import monthly_breakdown
from recurtrack.dialogue.responses import BotReply, money
from recurtrack.dialogue.state import DialogueState, TurnRecord

WELCOME = (
    "Hi! I find **recurring charges** (subscriptions, bills, EMIs) in a bank statement, ask "
    "you about the unclear ones, and work out your monthly total.\n\n"
    "Pick a sample statement in the sidebar, upload your own CSV, or type "
    '"load the salaried sample". Say "help" for examples.'
)


def message(role: str, reply: BotReply | str, caption: str | None = None) -> dict[str, Any]:
    """Chat-history entry kept in ``st.session_state`` (plain data, no widgets)."""
    if isinstance(reply, str):
        return {"role": role, "text": reply, "table": None, "attachment": None, "caption": caption}
    return {
        "role": role,
        "text": reply.text,
        "table": reply.table,
        "attachment": asdict(reply.attachment) if reply.attachment else None,
        "caption": caption,
    }


def turn_caption(turn: TurnRecord) -> str:
    """Small grey line under each bot reply: how the turn was understood."""
    return (
        f"intent: {turn.intent} · source: {turn.source} · "
        f"confidence: {turn.confidence:.2f} · {turn.latency_ms:.0f} ms"
    )


def monthly_chart_frame(state: DialogueState) -> pd.DataFrame:
    """Monthly cost per counted charge, for the bar chart (empty frame if none)."""
    lines = monthly_breakdown(state.candidates.values()).lines
    return pd.DataFrame(
        {
            "Charge": [
                line.merchant + (f" ({line.plan_label})" if line.plan_label else "")
                for line in lines
            ],
            "Per month (₹)": [float(line.monthly) for line in lines],
        }
    )


def state_panel(state: DialogueState) -> dict[str, Any]:
    """Live dialogue-state summary for the sidebar (what the assistant remembers)."""
    current = state.candidates.get(state.current_question or "")
    focus = state.candidates.get(state.focus or "")
    counts: dict[str, int] = {}
    for c in state.candidates.values():
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    return {
        "stage": state.stage.value,
        "statement": state.statement,
        "monthly_total": money(monthly_breakdown(state.candidates.values()).total),
        "candidates_by_status": counts,
        "asking_about": current.merchant if current else None,
        "confirmations_left": len(state.queue),
        "focus (it/that)": focus.merchant if focus else None,
        "waiting_for": state.pending.slot.value if state.pending else None,
        "undo_steps": len(state.undo_stack),
        "turns": len(state.turns),
    }


def history_from_turns(state: DialogueState) -> list[dict[str, Any]]:
    """Rebuild the chat history of a resumed session from its stored turns."""
    history = [message("assistant", WELCOME)]
    for turn in state.turns:
        history.append(message("user", turn.user))
        history.append(message("assistant", turn.bot, turn_caption(turn)))
    return history
