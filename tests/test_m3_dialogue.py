"""M3 tests: dialogue state machine, policies, corrections, responses, persistence."""

from __future__ import annotations

import csv
import io
import json
from decimal import Decimal

import pytest

from recurtrack.dialogue import corrections as corr
from recurtrack.dialogue.manager import DialogueManager
from recurtrack.dialogue.policies import amount_problem, resolve_month_year
from recurtrack.dialogue.responses import BotReply, numbers_in, safe_rephrase
from recurtrack.dialogue.state import DialogueState, Slot, Stage
from recurtrack.dialogue.store import SessionStore
from recurtrack.formatting import money
from recurtrack.nlu.hybrid import HybridNLU
from recurtrack.nlu.intents import Entities, Intent, NLUResult, NLUSource
from recurtrack.schemas import CandidateStatus


@pytest.fixture(scope="module")
def nlu():
    return HybridNLU(llm=None)


@pytest.fixture
def dm(nlu):
    return DialogueManager(nlu=nlu, store=SessionStore(":memory:"))


def loaded(dm: DialogueManager, name: str = "salaried") -> DialogueState:
    state = DialogueState()
    dm.load_named(state, name)
    return state


def say(dm: DialogueManager, state: DialogueState, *texts: str) -> BotReply:
    reply = BotReply("")
    for text in texts:
        reply = dm.handle_turn(state, text)
    return reply


# ------------------------------------------------------------- missing info (UC2)
def test_missing_statement_asks_then_resumes_original_request(dm):
    state = DialogueState()
    reply = say(dm, state, "what are my subscriptions?")
    assert state.stage is Stage.NEED_STATEMENT and state.pending.slot is Slot.STATEMENT
    assert "statement" in reply.text and not state.candidates
    reply = say(dm, state, "salaried")
    assert state.statement == "salaried" and state.stage is Stage.CONFIRMING
    assert reply.table and len(reply.table) == 10  # UC1: every candidate listed
    assert reply.text.count("Is it a") == 1  # question asked once, not repeated


# ------------------------------------------------------ confirmation loop (UC3)
def test_confirmation_loop_walks_the_queue_in_order(dm):
    state = loaded(dm)
    first, second = state.queue[0], state.queue[1]
    reply = say(dm, state, "yes")
    assert state.candidates[first].status is CandidateStatus.CONFIRMED
    assert state.current_question == second and state.focus == second
    assert "Next (" in reply.text


def test_frequency_answer_applies_to_current_question_and_confirms_it(dm):
    state = loaded(dm, "family")
    while state.candidates[state.current_question].merchant != "JioHotstar":
        say(dm, state, "yes")
    cid = state.current_question
    before = corr.monthly_total(state)
    reply = say(dm, state, "it's yearly")
    c = state.candidates[cid]
    assert c.status is CandidateStatus.CONFIRMED and c.frequency.value == "yearly"
    assert corr.monthly_total(state) - before == Decimal("124.92")  # 1499 / 12, now counted
    assert f"{money(before)} → {money(before + Decimal('124.92'))}" in reply.text


def test_no_answer_rejects_and_excludes_from_total(dm):
    state = loaded(dm)
    while state.candidates[state.current_question].merchant != "Amazon":
        say(dm, state, "yes")
    cid = state.current_question
    before = corr.monthly_total(state)
    say(dm, state, "no that's shopping")
    assert state.candidates[cid].status is CandidateStatus.REJECTED
    assert corr.monthly_total(state) == before


def test_queue_empty_moves_to_summary_with_total(dm):
    state = loaded(dm, "student")
    reply = BotReply("")
    while state.queue:
        reply = say(dm, state, "yes")
    assert state.stage is Stage.SUMMARY and "All charges are confirmed" in reply.text


def test_yes_with_nothing_open_is_handled(dm):
    state = loaded(dm, "student")
    while state.queue:
        say(dm, state, "yes")
    total = corr.monthly_total(state)
    assert "nothing waiting" in say(dm, state, "yes").text
    assert corr.monthly_total(state) == total


# ------------------------------------------------------- corrections + undo (UC4)
def test_amount_correction_reports_old_to_new_and_undo_restores(dm):
    state = loaded(dm)
    before_dict = state.to_dict()
    reply = say(dm, state, "Netflix is actually ₹499")
    assert state.candidates["netflix"].typical_amount == Decimal("499")
    assert "₹15,098 → ₹14,948" in reply.text  # 649 - 499 = 150
    reply = say(dm, state, "undo")
    assert "Undone" in reply.text and "₹14,948 → ₹15,098" in reply.text
    after = state.to_dict()
    assert (
        after["candidates"] == before_dict["candidates"] and after["queue"] == before_dict["queue"]
    )


def test_cancel_removes_from_total(dm):
    state = loaded(dm)
    reply = say(dm, state, "I cancelled the gym")
    assert state.candidates["cult-fit"].status is CandidateStatus.CANCELLED
    assert "₹15,098 → ₹13,099" in reply.text


def test_undo_with_empty_history(dm):
    assert "nothing to undo" in say(dm, loaded(dm), "undo").text


def test_invalid_amount_asks_again_then_applies(dm):
    state = loaded(dm)
    reply = say(dm, state, "Netflix is actually ₹99,99,999")
    assert "too large" in reply.text and state.pending.slot is Slot.AMOUNT
    assert state.candidates["netflix"].typical_amount == Decimal("649.00")
    say(dm, state, "499")
    assert state.candidates["netflix"].typical_amount == Decimal("499")


# ---------------------------------------------- references and follow-ups (UC5)
def test_why_did_you_flag_it_explains_the_focus(dm):
    state = loaded(dm)
    focus = state.focus
    reply = say(dm, state, "why did you flag it?")
    assert all(t in reply.text for t in state.candidates[focus].evidence.txn_ids)


def test_ambiguous_merchant_asks_which_then_ordinal_resolves(dm):
    state = loaded(dm)
    reply = say(dm, state, "explain google")
    assert state.pending.slot is Slot.CANDIDATE and len(reply.options) == 2
    second = reply.options[1]
    reply = say(dm, state, "the second one")
    assert state.focus == second == "google-149-plan" and state.pending is None
    assert "Google (₹149 plan)" in reply.text


def test_amount_in_sentence_picks_the_right_plan(dm):
    state = loaded(dm, "family")
    say(dm, state, "I cancelled the 749 jio plan")
    assert state.candidates["jio-749-plan"].status is CandidateStatus.CANCELLED
    assert state.candidates["jio-449-plan"].status is CandidateStatus.AMBIGUOUS


def test_unknown_merchant_is_not_guessed(dm):
    state = loaded(dm)
    before = state.to_dict()["candidates"]
    reply = say(dm, state, "I cancelled hotstar")
    assert "don't see JioHotstar" in reply.text
    assert state.to_dict()["candidates"] == before


def test_spend_in_month_and_month_outside_statement(dm):
    state = loaded(dm)
    reply = say(dm, state, "how much was Netflix in August?")
    assert "₹649 in August 2026" in reply.text
    reply = say(dm, state, "how much was it in March")
    assert "only covers June 2026 to November 2026" in reply.text


# ------------------------------------------------------------- what-if (UC6)
def test_what_if_reports_savings_without_changing_state(dm):
    state = loaded(dm)
    while state.candidates[state.current_question].merchant != "Spotify":
        say(dm, state, "yes")
    say(dm, state, "yes")  # confirm Spotify at ₹139
    before = json.dumps(state.to_dict()["candidates"], sort_keys=True)
    reply = say(dm, state, "what if I cancel Netflix and Spotify?")
    assert "save ₹788 a month (₹9,456 a year)" in reply.text  # 649 + 139
    assert json.dumps(state.to_dict()["candidates"], sort_keys=True) == before


# ---------------------------------------------------------- summary + export (UC7)
def test_export_matches_summary_total(dm):
    state = loaded(dm)
    summary = say(dm, state, "show my summary")
    reply = say(dm, state, "export as csv")
    rows = list(csv.reader(io.StringIO(reply.attachment.content)))
    monthly_total = next(r for r in rows if r[0] == "TOTAL (monthly)")[4]
    assert money(Decimal(monthly_total)) in summary.text
    assert sum(Decimal(r[4]) for r in rows[1:-2]) == Decimal(monthly_total)


# ------------------------------------------------------------------ robustness
class StubNLU:
    """NLU double for failure scenarios."""

    def __init__(self, result: NLUResult | None = None, error: Exception | None = None):
        self.result, self.error = result, error
        self.normaliser = HybridNLU().normaliser

    def understand(self, text, known_merchants=None, context_hint=None):
        if self.error:
            raise self.error
        return self.result


def test_internal_error_becomes_polite_message_and_turn_is_logged():
    dm = DialogueManager(nlu=StubNLU(error=RuntimeError("boom")))
    state = DialogueState()
    reply = dm.handle_turn(state, "hi")
    assert "something went wrong" in reply.text and state.turns[-1].intent == "error"


def test_low_confidence_fallback_asks_instead_of_acting(dm):
    guess = NLUResult(
        text="the cat",
        intent=Intent.MARK_CANCELLED,
        confidence=0.2,
        entities=Entities(),
        source=NLUSource.NLP_FALLBACK,
    )
    stub_dm = DialogueManager(nlu=StubNLU(result=guess))
    state = loaded(dm)
    before = state.to_dict()["candidates"]
    reply = stub_dm.handle_turn(state, "the cat")
    assert "not sure what you mean" in reply.text
    assert state.to_dict()["candidates"] == before


class _YesLLM:
    """Fake provider that reads every message as confirm_yes (the live Gemini mistake)."""

    def generate_json(self, system, user, schema):
        return schema(intent=Intent.CONFIRM_YES, confidence=0.95)


def _llm_dm(intent: Intent) -> DialogueManager:
    class _LLM:
        def generate_json(self, system, user, schema):
            return schema(intent=intent, confidence=0.95)

    return DialogueManager(nlu=HybridNLU(llm=_LLM()), store=SessionStore(":memory:"))


def test_vague_text_is_not_confirmed_even_if_the_llm_says_yes(dm):
    """End to end: M1 flags the uncued LLM guess; M3 asks yes/no and changes nothing yet."""
    state = loaded(dm)
    before = state.to_dict()
    llm_dm = DialogueManager(nlu=HybridNLU(llm=_YesLLM()), store=SessionStore(":memory:"))
    reply = llm_dm.handle_turn(state, "netflix?")
    assert reply.text.startswith("Just to check: confirm Netflix")
    after = state.to_dict()
    assert after["candidates"] == before["candidates"] and after["queue"] == before["queue"]
    assert state.pending is not None and state.pending.slot is Slot.CONFIRM_ACTION


def test_uncued_cancellation_applies_only_after_yes(dm):
    """Live test: "drop the netflix thing" (paraphrase) -> ask -> "yes" cancels it."""
    state = loaded(dm)
    llm_dm = _llm_dm(Intent.MARK_CANCELLED)
    reply = llm_dm.handle_turn(state, "that netflix thing, i'm over it")
    assert "mark Netflix" in reply.text and "cancelled" in reply.text
    reply = llm_dm.handle_turn(state, "yes")
    assert "cancel" in reply.text.lower() and state.pending is None
    assert state.candidates["netflix"].status is CandidateStatus.CANCELLED


def test_uncued_change_answered_no_changes_nothing(dm):
    state = loaded(dm)
    llm_dm = _llm_dm(Intent.MARK_CANCELLED)
    llm_dm.handle_turn(state, "that netflix thing, i'm over it")
    before = state.to_dict()
    reply = llm_dm.handle_turn(state, "no")
    assert "haven't changed anything" in reply.text and state.pending is None
    after = state.to_dict()
    assert after["candidates"] == before["candidates"]


def test_confirm_action_question_survives_session_round_trip(dm):
    state = loaded(dm)
    _llm_dm(Intent.MARK_CANCELLED).handle_turn(state, "that netflix thing, i'm over it")
    restored = DialogueState.from_dict(state.to_dict())
    assert restored.pending is not None and restored.pending.slot is Slot.CONFIRM_ACTION


def _ask_which_spotify_or_gym(dm):
    """Open a "which one: Cult.fit or Spotify?" question (the live-test situation)."""
    state = loaded(dm)
    reply = say(dm, state, "I cancelled the gym, Spotify is actually ₹199")
    assert "Which one do you mean?" in reply.text
    assert state.pending is not None and state.pending.slot is Slot.CANDIDATE
    return state


def test_new_request_is_not_taken_as_the_answer_to_which_one(dm):
    """Live test: "what if I cancel Netflix and Spotify?" applied Spotify ₹139 → ₹199."""
    state = _ask_which_spotify_or_gym(dm)
    before = state.to_dict()["candidates"]
    reply = say(dm, state, "what if I cancel Netflix and Spotify?")
    assert "If you cancelled Netflix" in reply.text and "not changed anything" in reply.text
    assert "→ ₹199" not in reply.text and state.pending is None
    assert state.to_dict()["candidates"] == before  # what-if never changes the state


@pytest.mark.parametrize("answer", ["2", "139", "Spotify", "the second one"])
def test_bare_answers_still_resolve_which_one(dm, answer):
    """Each answer must pick Spotify and apply the ₹199 from the original message.

    Live test: "2" was read as ₹2 and set ACT Fibernet (the open confirmation) to ₹2.
    """
    state = _ask_which_spotify_or_gym(dm)
    act_before = state.candidates["act-fibernet"].typical_amount
    reply = say(dm, state, answer)
    assert "Spotify amount ₹139 → ₹199" in reply.text and state.pending is None
    assert state.candidates["act-fibernet"].typical_amount == act_before


def test_out_of_range_number_reasks_and_changes_nothing(dm):
    state = _ask_which_spotify_or_gym(dm)
    before = state.to_dict()["candidates"]
    reply = say(dm, state, "7")
    assert "number from 1 to 2" in reply.text
    assert state.pending is not None and state.to_dict()["candidates"] == before


def test_bad_upload_reports_rows_and_keeps_previous_statement(dm, generated):
    out, _ = generated
    state = loaded(dm)
    reply = dm.load_upload(state, (out / "edge_wrong_columns.csv").read_bytes(), "bad.csv")
    assert "missing required columns" in reply.text and state.statement == "salaried"
    reply = dm.load_upload(state, (out / "edge_invalid_rows.csv").read_bytes(), "rows.csv")
    assert "line 3: invalid_date" in reply.text and state.statement == "rows"


# ------------------------------------------------------------------ persistence
def test_session_round_trip_and_resume(tmp_path, nlu):
    store = SessionStore(tmp_path / "s.sqlite3")
    dm1 = DialogueManager(nlu=nlu, store=store)
    state = loaded(dm1)
    say(dm1, state, "yes", "Netflix is actually ₹499")
    restored = SessionStore(tmp_path / "s.sqlite3").load(state.session_id)
    assert restored is not None and restored.to_dict() == state.to_dict()
    dm2 = DialogueManager(nlu=nlu, store=store)
    assert "Undone" in say(dm2, restored, "undo").text  # undo history survives restart


def test_corrupt_session_loads_as_none(tmp_path):
    store = SessionStore(tmp_path / "s.sqlite3")
    with store._conn:
        store._conn.execute("INSERT INTO sessions VALUES ('bad', 'now', NULL, '{oops')")
    assert store.load("bad") is None and store.load("missing") is None


# ------------------------------------------------------------ number-safe rephrase
class EchoLLM:
    def __init__(self, text=None, error=None):
        self.text, self.error = text, error

    def generate_text(self, system, user):
        if self.error:
            raise self.error
        return self.text


@pytest.mark.parametrize(
    ("llm_text", "error", "outcome"),
    [
        ("Great news: you'd save ₹788 monthly, ₹9,456 yearly.", None, "rephrased"),
        ("You'd save ₹780 monthly, ₹9,456 yearly.", None, "rejected_numbers"),  # changed
        ("You'd save ₹788 a month.", None, "rejected_numbers"),  # dropped a number
        (None, TimeoutError(), "llm_error"),
    ],
)
def test_safe_rephrase_keeps_every_number(llm_text, error, outcome):
    template = BotReply("You would save ₹788 a month (₹9,456 a year).", rephrasable=True)
    reply, result = safe_rephrase(template, EchoLLM(llm_text, error))
    assert result == outcome
    assert numbers_in(reply.text) == numbers_in(template.text)


def test_non_rephrasable_reply_is_never_sent_to_llm():
    reply, result = safe_rephrase(BotReply("SAL-00001 ₹649"), EchoLLM(error=AssertionError()))
    assert result == "template" and reply.text == "SAL-00001 ₹649"


# ------------------------------------------------------------------ pure policies
def test_policies_amount_and_month_rules():
    assert amount_problem(Decimal("199")) is None
    assert "too large" in amount_problem(Decimal("5000000"))
    import datetime as dt

    period = (dt.date(2026, 6, 1), dt.date(2026, 11, 30))
    assert resolve_month_year(8, None, period) == (2026, 8)
    assert resolve_month_year(3, None, period) is None
    assert resolve_month_year(8, 2025, period) is None


def test_money_uses_indian_grouping():
    assert money(Decimal("192672.72")) == "₹1,92,672.72"
    assert money(Decimal("12450")) == "₹12,450"
    assert money(Decimal("12345678.9")) == "₹1,23,45,678.90"
