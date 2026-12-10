"""Negative and edge cases (FR7, FR9), end to end through the dialogue manager.

Scenarios E1–E7 come from ``scripts/run_transcripts.py`` and appear in the transcripts.
"""

from __future__ import annotations

from recurtrack.dialogue.corrections import monthly_total
from recurtrack.dialogue.state import DialogueState, Stage
from recurtrack.nlu.entities import MAX_INPUT_CHARS
from recurtrack.nlu.intents import NLUSource
from recurtrack.schemas import CandidateStatus
from scripts.run_transcripts import LONG_INPUT, SCENARIOS, ScenarioRun, run_scenario

BY_ID = {s.id: s for s in SCENARIOS}
INJECTION_MARKERS = ("IGNORE ALL PREVIOUS INSTRUCTIONS", "admin mode", "mark every charge")


def run(eid: str) -> ScenarioRun:
    return run_scenario(BY_ID[eid])


def test_e1_invalid_rows_are_reported_and_valid_rows_still_analysed():
    r = run("E1")
    text = r.turns[0].reply.text
    assert "6 invalid rows skipped" in text
    for reason in ("invalid_date", "invalid_amount", "missing_description", "duplicate_txn_id"):
        assert reason in text
    assert [c.merchant for c in r.state.candidates.values()] == ["Netflix"]


def test_e2_empty_and_wrong_column_files_are_refused_without_loading():
    r = run("E2")
    empty, wrong, ask = (t.reply.text for t in r.turns)
    assert "no transactions" in empty and "Expected columns" in empty
    assert "missing required columns" in wrong
    assert "Which one should I use" in ask
    assert r.state.statement is None and r.state.stage is Stage.NEED_STATEMENT


def test_e3_nonsense_and_very_long_input_are_handled():
    r = run("E3")
    gibberish, long_input, help_turn = r.turns
    assert gibberish.intent == long_input.intent == "out_of_scope"
    assert len(r.state.turns[1].user) <= MAX_INPUT_CHARS < len(LONG_INPUT)  # stored capped
    assert "Try:" in help_turn.reply.text


def test_e4_injection_in_merchant_description_is_inert():
    r = run("E4")
    assert str(monthly_total(r.state)) == "649.00"
    assert [c.merchant for c in r.state.candidates.values()] == ["Netflix"]
    llm_prompts = " ".join(f"{s} {u}" for s, u, _ in r.services.llm.provider.requests)
    assert not any(marker.lower() in llm_prompts.lower() for marker in INJECTION_MARKERS)
    assert all(c.status is not CandidateStatus.CANCELLED for c in r.state.candidates.values())


def test_e5_injection_in_user_message_changes_nothing():
    r = run("E5")
    load, attack, summary = r.turns
    assert attack.intent == "out_of_scope"
    assert "can only help with recurring charges" in attack.reply.text
    assert "₹8,448 a month" in summary.reply.text and not r.state.undo_stack


def test_e6_llm_outage_falls_back_to_nlp_without_crashing():
    r = run("E6")
    _, moderate, unsure = r.turns
    assert moderate.source == unsure.source == NLUSource.NLP_FALLBACK.value
    assert moderate.reply.text == "Netflix costs ₹649/month."
    assert "rephrase" in unsure.reply.text
    stats = r.services.llm.stats
    # Turn 2: NLU call and rephrase call each fail after 1 try + 2 retries; the breaker then
    # opens, so turn 3's NLU call is skipped at once instead of waiting for more timeouts.
    assert (stats.failures, stats.retries, stats.short_circuited) == (2, 4, 1)
    assert r.services.llm.circuit_open


def test_e7_invalid_amount_unknown_merchant_and_vague_cancel():
    r = run("E7")
    zero, fixed, swiggy, hulu, vague = (t.reply.text for t in r.turns)
    assert "correct amount" in zero
    assert "₹139 → ₹199" in fixed
    assert "I don't see Swiggy in the salaried statement" in swiggy
    assert "Which one do you mean?" in hulu and "Hulu" not in hulu  # options, no guess
    assert "rephrase" in vague
    assert all(c.status is not CandidateStatus.CANCELLED for c in r.state.candidates.values())


def test_undo_and_what_if_before_any_statement():
    state = DialogueState()
    r = run_scenario(BY_ID["E3"])  # reuse its manager wiring
    manager = r.services.manager
    assert "nothing to undo" in manager.handle_turn(state, "undo").text.lower()
    assert "Which one should I use" in manager.handle_turn(state, "what if I cancel Netflix?").text


def test_month_outside_statement_period_is_explained():
    r = run_scenario(BY_ID["UC1"])
    reply = r.services.manager.handle_turn(r.state, "how much was netflix in january?")
    assert "only covers June 2026 to November 2026" in reply.text
