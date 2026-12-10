"""Streamlit chat UI for RecurTrack (owner: M4).

Run:  ``streamlit run src/recurtrack/ui/streamlit_app.py``  (or ./run_app.sh)

Layout
* Sidebar: statement picker and CSV upload; optional Gemini or Groq key field (masked, kept only
  in this browser session's memory, overrides ``.env``); LLM on/off toggle with provider
  and model (never the key); live dialogue-state panel; session controls (new / resume).
* Main: chat history (``st.chat_message``), tables, download buttons, a monthly-cost
  chart, and ``st.chat_input``.

All conversation logic lives in ``DialogueManager`` (M3). This file only renders.
"""

from __future__ import annotations

import streamlit as st

from recurtrack.config import Provider, configure_logging, load_settings, with_api_key
from recurtrack.dialogue.responses import BotReply
from recurtrack.dialogue.state import DialogueState
from recurtrack.dialogue.store import SessionStore
from recurtrack.service import Services, build_services
from recurtrack.ui import components as ui

st.set_page_config(page_title="RecurTrack", page_icon="💳", layout="wide")


# ----------------------------------------------------------------- resources
@st.cache_resource
def _settings():
    settings = load_settings()
    configure_logging(settings.log_level)
    return settings


@st.cache_resource
def _store() -> SessionStore:
    return SessionStore(_settings().session_db)


@st.cache_resource
def _services(use_llm: bool) -> Services:
    return build_services(_settings(), use_llm=use_llm, store=_store())


# --------------------------------------------------------- API key (session only)
# The key typed in the sidebar lives only in st.session_state (this browser tab's memory on
# the server). It is never written to disk, .env or the session database, never logged, and
# never shown again: once entered, the field is cleared and only "key set" is displayed.
_KEY_FIELD, _KEY_HELD, _KEY_ERROR = "api_key_field", "_api_key", "_api_key_error"
_KEY_LABEL = "_api_key_label"  # e.g. "groq / openai/gpt-oss-20b", detected from the prefix


def _take_key() -> None:
    """on_change: move the typed key out of the visible field into session memory."""
    typed = st.session_state.get(_KEY_FIELD, "")
    st.session_state[_KEY_FIELD] = ""  # the field never keeps (or re-shows) the key
    st.session_state.pop(_KEY_ERROR, None)
    try:
        checked = with_api_key(_settings(), typed)  # validation + provider detection only
    except ValueError as exc:
        st.session_state[_KEY_ERROR] = str(exc)
        return
    if typed.strip():
        st.session_state[_KEY_HELD] = typed.strip()
        st.session_state[_KEY_LABEL] = checked.model_label  # provider + model, never the key
        st.session_state.pop("_key_services", None)


def _forget_key() -> None:
    st.session_state.pop(_KEY_HELD, None)
    st.session_state.pop(_KEY_LABEL, None)
    st.session_state.pop("_key_services", None)


def _session_services(use_llm: bool) -> Services:
    """Services for this browser session: its own Gemini client when a key was typed."""
    key = st.session_state.get(_KEY_HELD)
    if not key:
        return _services(use_llm)
    cached = st.session_state.get("_key_services")
    if cached is None or cached[0] != use_llm:
        settings = with_api_key(_settings(), key)
        cached = (use_llm, build_services(settings, use_llm=use_llm, store=_store()))
        st.session_state["_key_services"] = cached
    return cached[1]


def _key_controls() -> bool:
    """Masked key field; returns True when this session holds a typed key."""
    held = bool(st.session_state.get(_KEY_HELD))
    if held:
        label = st.session_state.get(_KEY_LABEL, "LLM")
        provider, _, model = label.partition(" / ")
        st.success(f"{provider.capitalize()} key set (••••••••) · model **{model or label}**")
        st.button("Forget key", on_click=_forget_key, width="stretch")
    else:
        st.text_input(
            "Gemini or Groq API key (optional)",
            type="password",
            key=_KEY_FIELD,
            on_change=_take_key,
            autocomplete="off",
            placeholder="Paste and press Enter (uses .env if empty)",
            help="Kept only in this browser session's memory: never saved to disk, "
            ".env or the session database, never logged or shown.",
        )
    if st.session_state.get(_KEY_ERROR):
        st.error(st.session_state[_KEY_ERROR])
    return held


def _session() -> tuple[DialogueState, list[dict]]:
    if "dialogue" not in st.session_state:
        st.session_state.dialogue = DialogueState()
        st.session_state.messages = [ui.message("assistant", ui.WELCOME)]
    return st.session_state.dialogue, st.session_state.messages


def _add_bot(reply: BotReply, state: DialogueState, with_caption: bool = True) -> None:
    caption = ui.turn_caption(state.turns[-1]) if with_caption and state.turns else None
    st.session_state.messages.append(ui.message("assistant", reply, caption))


# ------------------------------------------------------------------- sidebar
def sidebar(state: DialogueState) -> Services:
    settings = _settings()
    with st.sidebar:
        st.header("Statement")
        services_offline = _services(False)
        names = services_offline.manager.available_statements()
        default = names.index("salaried") if "salaried" in names else 0
        choice = st.selectbox("Bundled sample", names, index=default)
        if st.button("Load sample", width="stretch"):
            reply = services_offline.manager.load_named(state, choice)
            st.session_state.messages.append(ui.message("user", f"(load sample: {choice})"))
            _add_bot(reply, state, with_caption=False)
        upload = st.file_uploader("…or upload a CSV", type=["csv"])
        if upload is not None and st.session_state.get("last_upload") != upload.file_id:
            st.session_state.last_upload = upload.file_id
            reply = services_offline.manager.load_upload(state, upload.getvalue(), upload.name)
            st.session_state.messages.append(ui.message("user", f"(uploaded {upload.name})"))
            _add_bot(reply, state, with_caption=False)
        st.caption("Columns: date, description, amount, txn_id, type (debit/credit)")

        st.header("Language model")
        has_typed_key = _key_controls()
        available = has_typed_key or settings.llm_provider is not Provider.NONE
        use_llm = st.toggle("Use LLM for unclear messages", value=available, disabled=not available)
        services = _session_services(use_llm and available)
        st.caption(
            f"Provider: **{services.llm_label}** · temperature "
            f"{settings.llm_temperature} · NLU threshold "
            f"{settings.nlu_confidence_threshold}"
        )
        if settings.degraded_reason and not has_typed_key:
            st.info(settings.degraded_reason + " (or paste a key above)")
        if services.llm:
            s = services.llm.stats
            st.caption(
                f"LLM calls {s.calls} · failures {s.failures} · retries {s.retries} · "
                f"skipped {s.short_circuited} · mean {s.mean_latency_ms:.0f} ms"
            )
            if services.llm.circuit_open:
                st.warning("LLM unavailable: answering from the offline NLP path for now.")

        st.header("Dialogue state")
        st.json(ui.state_panel(state), expanded=False)

        st.header("Session")
        st.caption(f"id: `{state.session_id}`")
        if st.button("New session", width="stretch"):
            st.session_state.dialogue = DialogueState()
            st.session_state.messages = [ui.message("assistant", ui.WELCOME)]
            st.rerun()
        previous = [s for s in _store().list_sessions() if s[0] != state.session_id][:10]
        if previous:
            labels = {f"{sid} · {stmt or '-'} · {when}": sid for sid, when, stmt in previous}
            picked = st.selectbox("Resume a saved session", list(labels))
            if st.button("Resume", width="stretch"):
                restored = _store().load(labels[picked])
                if restored is not None:
                    st.session_state.dialogue = restored
                    st.session_state.messages = ui.history_from_turns(restored)
                    st.rerun()
    return services


# ---------------------------------------------------------------------- main
def render_messages(messages: list[dict]) -> None:
    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg["table"]:
                st.dataframe(msg["table"], hide_index=True, width="stretch")
            if msg["attachment"]:
                a = msg["attachment"]
                st.download_button(
                    f"Download {a['filename']}",
                    a["content"],
                    file_name=a["filename"],
                    mime=a["mime"],
                    key=f"dl-{i}",
                )
            if msg["caption"]:
                st.caption(msg["caption"])


def main() -> None:
    state, messages = _session()
    services = sidebar(state)
    st.title("RecurTrack 💳")
    st.caption("Find, confirm and total your recurring payments. Synthetic data only.")

    chart = ui.monthly_chart_frame(state)
    if not chart.empty:
        with st.expander("Monthly cost of counted charges", expanded=False):
            st.bar_chart(chart, x="Charge", y="Per month (₹)", horizontal=True)

    render_messages(messages)
    prompt = st.chat_input("Ask about your recurring charges…", max_chars=2000)
    if prompt:
        messages.append(ui.message("user", prompt))
        reply = services.manager.handle_turn(state, prompt)
        _add_bot(reply, state)
        st.rerun()


main()
