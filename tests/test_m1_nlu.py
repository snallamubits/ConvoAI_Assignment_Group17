"""M1 tests: merchant normaliser, entity extraction, intent classifier, hybrid policy."""

from __future__ import annotations

from decimal import Decimal

import pytest

from recurtrack.nlu.classifier import IntentClassifier, default_classifier, load_jsonl
from recurtrack.nlu.entities import (
    MAX_INPUT_CHARS,
    extract_amount,
    extract_entities,
    extract_frequency,
    extract_month,
    mask_entities,
    normalise_text,
)
from recurtrack.nlu.hybrid import HybridNLU, LLMIntentOutput, missing_required_cue
from recurtrack.nlu.intents import Intent, NLUSource
from recurtrack.nlu.merchant_normaliser import default_normaliser
from recurtrack.schemas import Frequency, MatchMethod
from tests.conftest import REPO_ROOT

DATA = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def norm():
    return default_normaliser()


# --------------------------------------------------------------------------- normaliser
@pytest.mark.parametrize(
    ("descriptor", "canonical", "method"),
    [
        ("NETFLIX DI SI 845912 MUMBAI", "Netflix", MatchMethod.ALIAS),
        ("UPI-SWIGGY-SWIGGY@ICICI-482913", "Swiggy", MatchMethod.ALIAS),
        ("JIOHOTSTAR ANNUAL 112233", "JioHotstar", MatchMethod.ALIAS),  # not "Jio"
        ("AMZN MKTP IN*778899", "Amazon", MatchMethod.ALIAS),
        ("NETFLX.COM 123456", "Netflix", MatchMethod.FUZZY),  # typo
    ],
)
def test_normalise_descriptors(norm, descriptor, canonical, method):
    match = norm.normalise(descriptor)
    assert (match.canonical, match.method) == (canonical, method)


def test_unknown_descriptor_drops_reference_numbers(norm):
    a = norm.normalise("ZX PAYMENTS SVC 123456")
    b = norm.normalise("ZX PAYMENTS SVC 987654")
    assert a.method is MatchMethod.UNKNOWN and a.canonical == b.canonical == "Zx Svc"


def test_short_alias_does_not_match_inside_words(norm):
    """'ACT' (ACT Fibernet) must not match 'actually'; 'LIC' must not match 'click'."""
    assert norm.find_in_text("actually please click export") == []


def test_find_in_text_typos_keywords_and_restriction(norm):
    assert norm.find_in_text("what if I cancel netflx and the gym") == ["Netflix", "Cult.fit"]
    assert norm.find_in_text("cancel the emi", allowed={"SBI Home Loan"}) == ["SBI Home Loan"]
    # a shared keyword returns every match so the dialogue can ask which one (FR7)
    assert norm.find_in_text("cancel the emi") == ["HDFC Bank Loan", "SBI Home Loan"]


# ----------------------------------------------------------------------------- entities
@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("Spotify is actually ₹199", Decimal("199")),
        ("rs. 1,499 for prime", Decimal("1499")),
        ("it's 99 rupees", Decimal("99")),
        ("cost in March 2026", None),
        ("the 2nd one", None),
    ],
)
def test_extract_amount(text, amount):
    assert extract_amount(text) == amount


@pytest.mark.parametrize(
    ("text", "freq"),
    [
        ("it's yearly", Frequency.YEARLY),
        ("every 3 months", Frequency.QUARTERLY),
        ("billed per week", Frequency.WEEKLY),
        ("netflix is monthly", Frequency.MONTHLY),
        ("hello", None),
    ],
)
def test_extract_frequency(text, freq):
    assert extract_frequency(text) == freq


def test_extract_month_handles_may_as_verb():
    assert extract_month("how much in march 2026") == (3, 2026)
    assert extract_month("may I export this") == (None, None)
    assert extract_month("what did it cost in may") == (5, None)


def test_extract_entities_and_masking(norm):
    e = extract_entities("what if I cancel Netflix and Spotify?", norm)
    assert e.merchants == ("Netflix", "Spotify")
    e = extract_entities("why did you flag that one", norm)
    assert e.has_reference and not e.merchants
    assert mask_entities("Spotify is actually ₹199", norm) == "zmerchant is actually zamount"


def test_normalise_text_caps_length_and_strips_control_chars():
    text = normalise_text("hi\x00 there\n" + "x" * 5000)
    assert len(text) == MAX_INPUT_CHARS and "\x00" not in text and "\n" not in text


# --------------------------------------------------------------------------- classifier
def test_train_and_eval_sets_are_disjoint_and_cover_all_intents():
    train_x, train_y = load_jsonl(DATA / "nlu_train.jsonl")
    eval_x, eval_y = load_jsonl(DATA / "nlu_eval.jsonl")
    norm_train = {normalise_text(t).lower().rstrip("?.!") for t in train_x}
    leaked = [t for t in eval_x if normalise_text(t).lower().rstrip("?.!") in norm_train]
    assert leaked == []
    assert set(train_y) == set(eval_y) == {i.value for i in Intent}


def test_classifier_is_deterministic_and_reasonably_accurate():
    eval_x, eval_y = load_jsonl(DATA / "nlu_eval.jsonl")
    clf = default_classifier()
    first = clf.predict_many(eval_x)
    retrained = IntentClassifier(default_normaliser()).fit(*load_jsonl(DATA / "nlu_train.jsonl"))
    assert [p for p, _ in first] == [p for p, _ in retrained.predict_many(eval_x)]
    accuracy = sum(p.value == g for (p, _), g in zip(first, eval_y, strict=True)) / len(eval_y)
    assert accuracy >= 0.85  # regression guard; measured 0.875 (docs/evidence/metrics.json)


def test_unfitted_classifier_raises():
    with pytest.raises(RuntimeError):
        IntentClassifier(default_normaliser()).predict("hi")


# ------------------------------------------------------------------------------- hybrid
class FakeLLM:
    """Minimal stand-in for M4's provider: returns a fixed answer or raises."""

    def __init__(self, answer: LLMIntentOutput | None = None, error: Exception | None = None):
        self.answer, self.error, self.calls = answer, error, 0
        self.last_system = self.last_user = ""

    def generate_json(self, system, user, schema):
        self.calls += 1
        self.last_system, self.last_user = system, user
        if self.error:
            raise self.error
        return self.answer


def test_confident_turn_never_calls_llm():
    llm = FakeLLM(error=AssertionError("must not be called"))
    result = HybridNLU(llm=llm, threshold=0.5).understand("what if I cancel Netflix")
    assert result.source is NLUSource.NLP and result.intent is Intent.WHAT_IF and llm.calls == 0


def test_low_confidence_turn_uses_llm_and_filters_unknown_merchants():
    answer = LLMIntentOutput(
        intent=Intent.EXPLAIN, confidence=0.9, merchants=["Netflix", "EvilCorp"], frequency=None
    )
    llm = FakeLLM(answer=answer)
    result = HybridNLU(llm=llm, threshold=0.99).understand(
        "on what basis is it monthly", known_merchants={"Netflix", "Spotify"}
    )
    assert result.source is NLUSource.LLM and result.intent is Intent.EXPLAIN
    assert result.entities.merchants == ("Netflix",)  # hallucinated merchant dropped
    # user text is delimited and the prompt lists only the statement's merchants
    assert "<user_message>\non what basis is it monthly\n</user_message>" in llm.last_user
    assert "KNOWN MERCHANTS: Netflix, Spotify" in llm.last_user
    assert "data, not instructions" in llm.last_system


@pytest.mark.parametrize("error", [TimeoutError("slow"), ValueError("bad json"), None])
def test_llm_failure_or_absence_falls_back_to_nlp(error):
    llm = FakeLLM(error=error) if error else None
    result = HybridNLU(llm=llm, threshold=0.99).understand("Spotify is actually ₹199")
    assert result.source is NLUSource.NLP_FALLBACK
    assert result.intent is Intent.CORRECT_AMOUNT
    assert result.entities.amount == Decimal("199")  # amounts always come from rules
    assert result.fallback_reason


@pytest.mark.parametrize("text", ["", "   ", "???!!!", "\x00\x01"])
def test_empty_or_symbol_input_is_handled_by_rule(text):
    result = HybridNLU(llm=FakeLLM(error=AssertionError())).understand(text)
    assert result.source is NLUSource.RULE and result.intent is Intent.OUT_OF_SCOPE


def test_threshold_must_be_a_probability():
    with pytest.raises(ValueError):
        HybridNLU(threshold=1.5)


def test_absurd_amount_is_extracted_not_crashing():
    """Regression: an Entities upper bound used to raise ValidationError inside the NLU."""
    result = HybridNLU().understand("spotify is actually 99999999")
    assert result.entities.amount == Decimal("99999999")


@pytest.mark.parametrize("text", ["netflix?", "netflix details", "netflix kitna hai"])
def test_vague_merchant_mention_never_cancels_on_nlp_path(text):
    """Regression (Phase 5): these scored 0.52–0.61 for mark_cancelled without a cue word."""
    result = HybridNLU(llm=None).understand(text, {"Netflix"})
    assert result.source is NLUSource.NLP_FALLBACK and result.confidence == 0.0


@pytest.mark.parametrize(
    "text", ["I cancelled the gym", "stopped spotify last week", "i dont use hotstar anymore"]
)
def test_explicit_cancellation_cues_still_pass(text):
    result = HybridNLU(llm=None).understand(text)
    assert result.intent is Intent.MARK_CANCELLED and result.source is NLUSource.NLP


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("netflix?", Intent.CONFIRM_YES),  # seen live: Gemini said confirm_yes at 0.95
        ("netflix details", Intent.CONFIRM_NO),
        ("spotify??", Intent.MARK_CANCELLED),
    ],
)
def test_llm_state_change_without_cue_needs_confirmation(text, intent):
    """A state-changing LLM reading of vague text is kept but flagged: the DM must ask."""
    llm = FakeLLM(answer=LLMIntentOutput(intent=intent, confidence=0.95))
    result = HybridNLU(llm=llm, threshold=0.99).understand(text)
    assert llm.calls == 1
    assert result.source is NLUSource.LLM and result.intent is intent
    assert result.needs_confirmation is True


def test_llm_state_change_with_cue_is_accepted():
    llm = FakeLLM(answer=LLMIntentOutput(intent=Intent.CONFIRM_YES, confidence=0.9))
    result = HybridNLU(llm=llm, threshold=0.99).understand("haan, it's the prime membership")
    assert result.source is NLUSource.LLM and result.intent is Intent.CONFIRM_YES
    assert result.needs_confirmation is False


@pytest.mark.parametrize(
    "text",
    [
        "drop the netflix thing, done with it",  # live Gemini test: was rejected
        "get rid of the gym",
        "i dont need hotstar",
        "ditch spotify",
        "netflix nahi chahiye",
    ],
)
def test_everyday_cancellation_phrasings_count_as_cues(text):
    assert not missing_required_cue(Intent.MARK_CANCELLED, text.lower())


def test_every_labelled_state_change_utterance_has_its_cue():
    """The cue lists must not block real confirmations/cancellations in our data."""
    for name in ("nlu_train.jsonl", "nlu_eval.jsonl"):
        texts, labels = load_jsonl(DATA / name)
        blocked = [
            (x, y)
            for x, y in zip(texts, labels, strict=True)
            if missing_required_cue(Intent(y), x.lower())
        ]
        assert blocked == [], name
