"""M4 tests: repository hygiene and secrets (integration tests are added in Phase 4)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.check_secrets import (
    GOOGLE_KEY_PATTERN,
    committable_files,
    find_key_like_strings,
)
from tests.conftest import REPO_ROOT

# Built at runtime so this test file itself never contains a key-shaped literal.
FAKE_KEY = "AIza" + "X" * 35


def test_key_pattern_matches_google_key_shape():
    assert GOOGLE_KEY_PATTERN.search(f"GOOGLE_API_KEY={FAKE_KEY}")
    assert not GOOGLE_KEY_PATTERN.search("GOOGLE_API_KEY=your-google-api-key-here")


def test_scanner_reports_location_not_value(tmp_path: Path):
    leaked = tmp_path / "leak.py"
    leaked.write_text(f"ok = 1\nkey = '{FAKE_KEY}'\n", encoding="utf-8")
    assert find_key_like_strings([leaked]) == [(leaked, 2)]


def test_no_key_like_strings_in_committable_files():
    assert find_key_like_strings(committable_files()) == []


def test_env_is_git_ignored_and_example_is_not():
    def ignored(name: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", name], cwd=REPO_ROOT).returncode == 0

    assert ignored(".env")
    assert not ignored(".env.example")
    assert (REPO_ROOT / ".env.example").is_file()


# =========================================================================== #
# Phase 4: config, LLM layer, service wiring, API, Streamlit UI
# =========================================================================== #
import json  # noqa: E402
import logging  # noqa: E402

import httpx  # noqa: E402
import httpx2  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402

from recurtrack.config import (  # noqa: E402
    PINNED_GEMINI_MODEL,
    Provider,
    SecretRedactingFilter,
    detect_provider,
    load_settings,
    with_api_key,
)
from recurtrack.dialogue.state import DialogueState  # noqa: E402
from recurtrack.dialogue.store import SessionStore  # noqa: E402
from recurtrack.llm.client import (  # noqa: E402
    LLMCircuitOpenError,
    LLMClient,
    LLMOutputError,
    LLMPermanentError,
    LLMTimeoutError,
    LLMTransientError,
)
from recurtrack.llm.mock import MockProvider  # noqa: E402
from recurtrack.llm.providers import GeminiProvider  # noqa: E402
from recurtrack.nlu.hybrid import LLMIntentOutput  # noqa: E402
from recurtrack.nlu.intents import Intent, NLUSource  # noqa: E402
from recurtrack.service import build_services  # noqa: E402
from recurtrack.ui import components as ui  # noqa: E402

EXAMPLE_ENV = REPO_ROOT / ".env.example"


# --- configuration ------------------------------------------------------------ #
def test_env_example_parses_with_pinned_model_and_degrades_without_key():
    s = load_settings(EXAMPLE_ENV, environ={})
    assert s.gemini_model == PINNED_GEMINI_MODEL == "gemini-3.1-flash-lite"
    assert s.llm_temperature == 0 and s.nlu_confidence_threshold == 0.50
    assert s.llm_provider is Provider.NONE and "GOOGLE_API_KEY" in s.degraded_reason


def test_environment_overrides_file_and_key_never_in_repr():
    s = load_settings(EXAMPLE_ENV, environ={"GOOGLE_API_KEY": FAKE_KEY, "LLM_TIMEOUT_SECONDS": "5"})
    assert s.llm_provider is Provider.GEMINI and s.llm_timeout_seconds == 5
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in s.model_label
    assert s.google_api_key.get_secret_value() == FAKE_KEY


def test_invalid_setting_names_the_field_not_the_key():
    with pytest.raises(ValueError, match="llm_timeout_seconds") as exc:
        load_settings(None, environ={"LLM_TIMEOUT_SECONDS": "-1", "GOOGLE_API_KEY": FAKE_KEY})
    assert FAKE_KEY not in str(exc.value)


def test_log_filter_redacts_keys():
    record = logging.LogRecord("x", logging.INFO, "f", 1, "key=%s", (FAKE_KEY,), None)
    SecretRedactingFilter().filter(record)
    assert FAKE_KEY not in record.getMessage() and "REDACTED" in record.getMessage()


# --- LLM client: retries, validation, stats --------------------------------- #
VALID = json.dumps({"intent": "explain", "confidence": 0.9, "merchants": [], "frequency": None})


def client(script):
    return LLMClient(MockProvider(script), max_retries=2, sleep=lambda s: None)


def test_transient_errors_are_retried_then_succeed():
    c = client([LLMTimeoutError("t"), LLMTransientError("429"), VALID])
    out = c.generate_json("sys", "user", LLMIntentOutput)
    assert out.intent is Intent.EXPLAIN
    assert (c.stats.calls, c.stats.retries, c.stats.failures) == (1, 2, 0)


def test_retries_are_bounded():
    c = client([LLMTimeoutError("t")] * 3)
    with pytest.raises(LLMTimeoutError):
        c.generate_json("sys", "user", LLMIntentOutput)
    assert c.stats.retries == 2 and c.stats.failures == 1


def test_permanent_errors_are_not_retried():
    c = client([LLMPermanentError("401"), VALID])
    with pytest.raises(LLMPermanentError):
        c.generate_text("sys", "user")
    assert c.stats.retries == 0


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"intent": "fly_to_moon", "confidence": 1}',
        '{"intent": "undo", "confidence": 0.9, "extra": 1}',
    ],
)
def test_invalid_llm_output_raises_output_error(raw):
    c = client([raw])
    with pytest.raises(LLMOutputError):
        c.generate_json("sys", "user", LLMIntentOutput)
    assert c.stats.invalid_outputs == 1


def test_code_fenced_json_is_accepted():
    out = client([f"```json\n{VALID}\n```"]).generate_json("s", "u", LLMIntentOutput)
    assert out.intent is Intent.EXPLAIN


# --- Gemini provider (no network: fake SDK client) --------------------------- #
class FakeModels:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        if isinstance(self.outcome, Exception):
            raise self.outcome

        class Response:
            text = self.outcome

        return Response()


class FakeGenaiClient:
    def __init__(self, outcome):
        self.models = FakeModels(outcome)


def test_gemini_request_is_pinned_json_mode_temperature_and_ms_timeout():
    fake = FakeGenaiClient(VALID)
    provider = GeminiProvider("k", PINNED_GEMINI_MODEL, 0.0, timeout_seconds=15, client=fake)
    schema = LLMIntentOutput.model_json_schema()
    assert provider.complete("system prompt", "user text", schema) == VALID
    model, contents, config = fake.models.calls[0]
    assert model == "gemini-3.1-flash-lite" and contents == "user text"
    assert config.temperature == 0.0 and config.system_instruction == "system prompt"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema
    assert config.http_options.timeout == 15000  # SDK expects milliseconds


def _api_error(code):
    return genai_errors.APIError(code, {"error": {"code": code, "message": "m", "status": "S"}})


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (httpx.ReadTimeout("slow"), LLMTimeoutError),
        (httpx.ConnectError("down"), LLMTransientError),
        (httpx2.ReadTimeout("slow"), LLMTimeoutError),  # what google-genai 3.x really raises
        (httpx2.ConnectError("down"), LLMTransientError),
        (_api_error(429), LLMTransientError),
        (_api_error(503), LLMTransientError),
        (_api_error(400), LLMPermanentError),
        (_api_error(403), LLMPermanentError),
        ("", LLMPermanentError),  # empty / blocked answer
    ],
)
def test_gemini_errors_map_to_our_error_types(outcome, expected):
    provider = GeminiProvider("k", PINNED_GEMINI_MODEL, client=FakeGenaiClient(outcome))
    with pytest.raises(expected):
        provider.complete("s", "u", None)


# --- service wiring: hybrid NLU uses the LLM only when unsure (FR9) ---------- #
def services(provider: str, **env):
    settings = load_settings(None, environ={"LLM_PROVIDER": provider, **env})
    return build_services(settings, store=SessionStore(":memory:"))


def test_mock_llm_is_used_only_for_low_confidence_turns():
    svc = services("mock")
    state = DialogueState()
    svc.manager.handle_turn(state, "load the salaried sample")
    svc.manager.handle_turn(state, "on what basis is netflix monthly")
    sources = [t.source for t in state.turns]
    assert sources == [NLUSource.NLP.value, NLUSource.LLM.value]
    assert svc.llm.stats.calls == 1


def test_llm_outage_falls_back_to_nlp_and_conversation_continues():
    svc = services("mock")
    svc.llm.provider._script.extend([LLMTimeoutError("t")] * 3)
    svc.llm._sleep = lambda s: None
    state = DialogueState()
    svc.manager.handle_turn(state, "load the salaried sample")
    reply = svc.manager.handle_turn(state, "on what basis is netflix monthly")
    assert state.turns[-1].source == NLUSource.NLP_FALLBACK.value
    assert reply.text and svc.llm.stats.failures == 1


def test_toggle_off_builds_offline_stack_and_rephrase_is_number_safe():
    settings = load_settings(None, environ={"LLM_PROVIDER": "mock", "LLM_REPHRASE": "true"})
    offline = build_services(settings, use_llm=False, store=SessionStore(":memory:"))
    assert offline.llm is None and offline.llm_label == "none (offline NLP)"
    online = build_services(settings, store=SessionStore(":memory:"))
    assert online.manager.rephraser is online.llm


# --- FastAPI ------------------------------------------------------------------ #
@pytest.fixture
def api(monkeypatch, tmp_path):
    from recurtrack import api as api_module

    svc = services("none", SESSION_DB=str(tmp_path / "api.sqlite3"))
    monkeypatch.setattr(api_module, "services", lambda: svc)
    return TestClient(api_module.app)


def test_api_chat_session_flow(api):
    assert api.get("/health").json() == {"status": "ok", "llm": "none (offline NLP)"}
    first = api.post("/chat", json={"message": "load the family sample"}).json()
    sid = first["session_id"]
    assert first["state"]["stage"] == "confirming" and len(first["table"]) == 10
    second = api.post("/chat", json={"message": "yes", "session_id": sid}).json()
    assert second["state"]["confirmations_left"] == first["state"]["confirmations_left"] - 1
    export = api.post("/chat", json={"message": "export as csv", "session_id": sid}).json()
    assert export["attachment"]["filename"] == "recurring_family.csv"


def test_api_validates_input(api):
    assert api.post("/chat", json={"message": ""}).status_code == 422
    assert api.post("/chat", json={"message": "x" * 2001}).status_code == 422
    assert api.post("/chat", json={"message": "hi", "session_id": "nope"}).status_code == 404


# --- Streamlit UI ------------------------------------------------------------- #
def test_ui_components_shape_state():
    svc = services("none")
    state = DialogueState()
    svc.manager.load_named(state, "salaried")
    panel = ui.state_panel(state)
    assert panel["stage"] == "confirming" and panel["monthly_total"] == "₹15,098"
    frame = ui.monthly_chart_frame(state)
    assert list(frame.columns) == ["Charge", "Per month (₹)"] and len(frame) == 3
    svc.manager.handle_turn(state, "yes")
    history = ui.history_from_turns(state)
    assert history[1]["text"] == "yes" and "source: nlp" in history[2]["caption"]


def test_streamlit_app_runs_a_conversation_headless(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "ui.sqlite3"))
    app = AppTest.from_file(
        str(REPO_ROOT / "src/recurtrack/ui/streamlit_app.py"), default_timeout=60
    ).run()
    assert not app.exception
    for text in ("what are my subscriptions?", "salaried", "yes", "export as csv"):
        app.chat_input[0].set_value(text).run()
        assert not app.exception
    assert "Here is your summary as CSV" in app.chat_message[-1].markdown[0].value
    assert len(app.get("download_button")) == 1
    assert '"stage": "confirming"' in app.sidebar.json[0].value
    sidebar_text = " ".join(c.value for c in app.sidebar.caption)
    assert "none (offline NLP)" in sidebar_text and "AIza" not in sidebar_text


# Right prefixes, but far too short to be key-shaped: the secret scan stays clean.
FAKE_UI_KEY = "AIza-ui-test-key"
FAKE_GROQ_KEY = "gsk_ui-test-key"


def test_ui_key_overrides_env_for_the_session_and_never_leaks():
    base = load_settings(None, environ={"LLM_PROVIDER": "gemini"})  # no key: degraded
    assert base.llm_provider is Provider.NONE and base.degraded_reason
    s = with_api_key(base, f"  {FAKE_UI_KEY}\n")
    assert s.llm_provider is Provider.GEMINI and s.degraded_reason is None
    assert s.google_api_key.get_secret_value() == FAKE_UI_KEY
    assert FAKE_UI_KEY not in repr(s) and FAKE_UI_KEY not in str(s.model_dump())
    assert base.google_api_key is None  # the app-wide settings are untouched


@pytest.mark.parametrize("typed", [None, "", "   ", "your-google-api-key-here"])
def test_blank_or_placeholder_ui_key_keeps_settings(typed):
    base = load_settings(None, environ={"LLM_PROVIDER": "none"})
    assert with_api_key(base, typed) is base


def test_ui_key_with_inner_spaces_is_rejected_without_echoing_it():
    with pytest.raises(ValueError) as err:
        with_api_key(load_settings(None, environ={}), "AIza def-secret")
    assert "def-secret" not in str(err.value)


@pytest.mark.parametrize(
    ("key", "provider"), [(FAKE_UI_KEY, Provider.GEMINI), (FAKE_GROQ_KEY, Provider.GROQ)]
)
def test_either_key_selects_its_provider(key, provider):
    s = with_api_key(load_settings(None, environ={"LLM_PROVIDER": "none"}), key)
    assert detect_provider(key) is provider and s.llm_provider is provider
    assert key not in repr(s)
    expected = "groq / openai/gpt-oss-20b" if provider is Provider.GROQ else "gemini / "
    assert s.model_label.startswith(expected)


def test_unknown_key_prefix_is_rejected_without_echoing_it():
    with pytest.raises(ValueError, match="start with 'AIza'") as err:
        with_api_key(load_settings(None, environ={}), "sk-not-a-gemini-or-groq-key")
    assert "not-a-gemini" not in str(err.value)


def test_env_with_only_a_groq_key_uses_groq():
    s = load_settings(None, environ={"LLM_PROVIDER": "gemini", "GROQ_API_KEY": FAKE_GROQ_KEY})
    assert s.llm_provider is Provider.GROQ and s.degraded_reason is None
    none = load_settings(None, environ={"LLM_PROVIDER": "groq"})
    assert none.llm_provider is Provider.NONE and "GROQ_API_KEY" in none.degraded_reason


def test_log_filter_redacts_groq_keys():
    record = logging.LogRecord("t", logging.INFO, "f", 1, "key gsk_" + "a" * 52, (), None)
    SecretRedactingFilter().filter(record)
    assert "a" * 52 not in record.getMessage() and "gsk_***REDACTED***" in record.getMessage()


# --- Groq provider (fake HTTP server: offline, no key) ------------------------------ #
def _groq(handler):
    from recurtrack.llm.groq_provider import GroqProvider

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqProvider(api_key=FAKE_GROQ_KEY, model="openai/gpt-oss-20b", client=client)


def test_groq_provider_sends_json_mode_and_returns_the_answer():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})

    out = _groq(handler).complete("sys", "hello", {"type": "object"})
    body = seen["body"]
    assert out == '{"a": 1}' and seen["auth"] == f"Bearer {FAKE_GROQ_KEY}"
    assert body["model"] == "openai/gpt-oss-20b" and body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_effort"] == "low" and "JSON schema" in body["messages"][0]["content"]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(429), LLMTransientError),
        (httpx.Response(503), LLMTransientError),
        (httpx.Response(401), LLMPermanentError),
        (httpx.Response(200, json={"choices": []}), LLMPermanentError),
        (httpx.Response(200, json={"choices": [{"message": {"content": ""}}]}), LLMPermanentError),
    ],
)
def test_groq_provider_maps_http_errors(response, error):
    with pytest.raises(error) as err:
        _groq(lambda request: response).complete("s", "u", None)
    assert FAKE_GROQ_KEY not in str(err.value)


def test_groq_provider_maps_timeouts_and_network_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def down(request):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMTimeoutError):
        _groq(timeout).complete("s", "u", None)
    with pytest.raises(LLMTransientError):
        _groq(down).complete("s", "u", None)


def test_build_llm_uses_groq_for_a_groq_key():
    from recurtrack.llm.groq_provider import GroqProvider
    from recurtrack.service import build_llm

    client = build_llm(with_api_key(load_settings(None, environ={}), FAKE_GROQ_KEY))
    assert isinstance(client.provider, GroqProvider)


@pytest.mark.parametrize(
    ("key", "provider", "model"),
    [
        (FAKE_UI_KEY, "Gemini", "gemini-3.1-flash-lite"),
        (FAKE_GROQ_KEY, "Groq", "openai/gpt-oss-20b"),
    ],
)
def test_streamlit_key_field_masks_and_clears_the_key(monkeypatch, tmp_path, key, provider, model):
    """Typed key: password field, emptied at once; the prefix picks the provider and model,
    which the confirmation shows, and the key itself is never shown."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "ui.sqlite3"))
    app = AppTest.from_file(
        str(REPO_ROOT / "src/recurtrack/ui/streamlit_app.py"), default_timeout=60
    ).run()
    field = app.sidebar.text_input(key="api_key_field")
    assert field.proto.type == field.proto.PASSWORD
    field.set_value(key).run()
    assert not app.exception
    confirmation = app.sidebar.success[0].value
    assert f"{provider} key set" in confirmation and model in confirmation
    assert app.session_state["api_key_field"] == ""
    shown = " ".join(
        str(getattr(e, "value", "")) for e in (*app.sidebar.caption, *app.sidebar.success)
    )
    assert key not in shown and f"{provider.lower()} / {model}" in shown
    assert key not in app.sidebar.json[0].value
    app.sidebar.button[1].click().run()  # "Forget key" (after "Load sample")
    assert not app.exception and "_api_key" not in app.session_state


def test_circuit_breaker_opens_after_repeated_failures_and_recovers():
    now = [0.0]
    c = LLMClient(
        MockProvider([LLMPermanentError("down"), LLMPermanentError("down"), VALID]),
        max_retries=0,
        breaker_threshold=2,
        breaker_cooldown_seconds=60,
        sleep=lambda s: None,
        clock=lambda: now[0],
    )
    for _ in range(2):
        with pytest.raises(LLMPermanentError):
            c.generate_text("s", "u")
    assert c.circuit_open
    with pytest.raises(LLMCircuitOpenError):  # skipped, provider not contacted
        c.generate_text("s", "u")
    assert len(c.provider.requests) == 2 and c.stats.short_circuited == 1
    now[0] = 61.0  # cool-down over: the next call is a trial and succeeds
    assert c.generate_json("s", "u", LLMIntentOutput).intent is Intent.EXPLAIN
    assert not c.circuit_open


# --- evidence builder ----------------------------------------------------------- #
def test_evidence_builder_reads_junit_and_marks_failures(tmp_path):
    from scripts.build_evidence import _llm_latency_row, parse_junit, scenario_rows

    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite name="pytest">'
        '<testcase classname="tests.test_use_cases" name="test_uc1_load_lists"/>'
        '<testcase classname="tests.test_use_cases" name="test_uc2_missing">'
        '<failure message="boom"/></testcase>'
        "</testsuite></testsuites>"
    )
    results = parse_junit(junit)
    assert [(r.file, r.status) for r in results] == [
        ("test_use_cases", "passed"),
        ("test_use_cases", "failed"),
    ]
    rows = scenario_rows(results)
    assert rows[0].startswith("| UC1 |") and "| PASS |" in rows[0]
    assert "| FAIL |" in rows[1]  # failed test
    assert "| FAIL |" in rows[-1]  # no test found counts as a failure, never a pass
    assert "pending" in _llm_latency_row(None)


def test_run_transcripts_writes_outside_the_repo(tmp_path: Path, capsys) -> None:
    """--out may point anywhere (found by the clean-copy check: it used to crash)."""
    from scripts.run_transcripts import main

    out = tmp_path / "transcripts.md"
    main(["--out", str(out)])
    assert out.read_text(encoding="utf-8").count("## ") >= 14
    assert str(out.resolve()) in capsys.readouterr().out


def test_evidence_reports_gemini_first_then_groq():
    """The LLM row names the measured model; Gemini wins if both runs exist."""
    from scripts.build_evidence import measured_llm

    assert measured_llm({}) is None
    groq = {"model": "openai/gpt-oss-20b"}
    assert measured_llm({"nlu_llm_groq": groq}) is groq
    gemini = {"model": "gemini-3.1-flash-lite"}
    assert measured_llm({"nlu_llm": gemini, "nlu_llm_groq": groq}) is gemini
