# M4 Shweta Gaur (2025aa05644): Streamlit UI, LLM provider layer and integration

## 1. What I built

**In plain words:** I built everything the user sees and everything that connects the
parts: the chat app in the browser, the settings that come from the `.env` file, and the
layer that talks to Google Gemini. That layer tries again when Gemini is slow, gives up
safely when it is down so the app still answers, and never shows or logs the API key. I also
built the HTTP API, the scripts that run every use case end to end and produce the
transcripts and test report, and the end-to-end tests.

**Technically:** a Streamlit 1.68 chat UI with a sidebar (statement picker/uploader, LLM
toggle, provider/model label, LLM statistics, live dialogue-state panel, session
new/resume), a provider-independent `LLMClient` (retry on transient errors only with
exponential backoff, Pydantic validation of JSON output, statistics, circuit breaker), a
`GeminiProvider` on `google-genai` (temperature 0, JSON mode with a response schema,
millisecond timeout, error mapping) and a deterministic `MockProvider`; `config.py` with
`SecretStr` and log redaction; service wiring; a FastAPI wrapper; and the scenario runner,
evidence builder and end-to-end tests.

## 2. My files, classes and functions

*Table M4-1. Files owned by M4.*

| File | Class / function | One-line purpose |
|---|---|---|
| `src/recurtrack/config.py` | `Settings`, `Provider`, `load_settings` | Validated settings from `.env` + environment; missing key → offline mode with a reason |
| | `SecretRedactingFilter`, `configure_logging` | Logs with any key-shaped string masked |
| `src/recurtrack/llm/client.py` | `LLMClient.generate_json`, `generate_text`, `_call` | Retries, JSON validation, statistics, circuit breaker |
| | `LLMError`, `LLMTransientError`, `LLMTimeoutError`, `LLMPermanentError`, `LLMOutputError`, `LLMCircuitOpenError`, `LLMStats` | One error vocabulary for the whole app |
| `src/recurtrack/llm/providers.py` | `GeminiProvider.complete`, `build_config` | Gemini request (model, temperature 0, JSON schema, timeout in ms) and error mapping |
| `src/recurtrack/llm/mock.py` | `MockProvider` | Offline deterministic provider: scripted answers/errors or keyword rules |
| `src/recurtrack/service.py` | `build_llm`, `build_services`, `Services` | Wires settings, LLM, NLU, store and dialogue manager |
| `src/recurtrack/ui/components.py` | `message`, `turn_caption`, `monthly_chart_frame`, `state_panel`, `history_from_turns` | UI shaping logic with no Streamlit calls (unit-tested) |
| `src/recurtrack/ui/streamlit_app.py` | sidebar, chat loop, table/chart/download rendering | The app |
| `src/recurtrack/api.py` | `/health`, `/chat`, `/sessions/{id}/statement`, `/sessions/{id}` | Callable API sharing the UI's session store |
| `scripts/run_transcripts.py` | `SCENARIOS`, `run_scenario`, `render` | UC1–UC7 + E1–E7 end to end → `docs/05_transcripts.md` |
| `scripts/build_evidence.py` | `run_pytest`, `parse_junit`, `write_versions`, `latency_benchmark`, `write_testing_doc` | pytest log, junit.xml, versions, latency → `docs/04_testing_and_results.md` |
| `scripts/check_secrets.py` | `find_key_like_strings` | Fails if anything that looks like a Google key is committable |
| `run_app.sh`, `run_app.command`, `.env.example` | | One-click start; configuration template |
| `tests/test_m4_integration.py`, `test_use_cases.py`, `test_edge_cases.py` | 57 + 21 + 9 tests | Config, LLM layer, Gemini mapping, wiring, API, UI; every use case and edge case |

## 3. How it fits the architecture

- **Implements** M1's `StructuredLLM` (`generate_json`) and M3's `TextLLM`
  (`generate_text`) protocols, so M1 and M3 never import an SDK.
- **Calls** M3's `DialogueManager.handle_turn`, `load_upload`, `load_named` and
  `SessionStore`; renders `BotReply` text, tables and attachments.
- **Builds** the whole stack in `build_services(settings, use_llm)`: the UI toggle simply
  rebuilds it with or without the LLM.
- **Configuration flow:** `.env` → `load_settings` → `Settings` (key in `SecretStr`) →
  `GeminiProvider`. The UI shows only `gemini / gemini-3.1-flash-lite`.

## 4. Key design decision

**Decision:** one provider-independent client that owns retries, validation, statistics and
the circuit breaker, with thin providers behind it and a mock for every test.

| Alternative | Why not |
|---|---|
| Call the Gemini SDK directly from NLU and responses | Retry logic and error handling duplicated; SDK errors leak everywhere; tests need network and a key |
| Retry every error | Bad keys and bad requests would be retried pointlessly; invalid JSON at temperature 0 usually repeats |
| LangChain or a similar framework | A large dependency for two calls; harder to explain and test; our protocol is 2 methods |

Because of the mock provider, all 245 tests run offline in about 3 seconds with no key, so
the instructor can run them without our credentials.

## 5. Technical challenge and how I solved it

**The Gemini timeout unit.** `LLM_TIMEOUT_SECONDS=15` is in seconds, but the `google-genai`
`HttpOptions.timeout` is in **milliseconds**. Passing 15 directly would have given a 15 ms
timeout: every live call would time out and silently fall back to NLP, so the hybrid would
look like it worked while the LLM was never used. `GeminiProvider` converts to ms, and a test
with a fake SDK client asserts the request carries `timeout == 15000`, temperature 0, JSON
mode and the response schema.

**Second challenge (Phase 5): slow turns when the LLM is down.** The E6 scenario showed one
turn could make two LLM calls (NLU and rephrase), each with 3 attempts. At a 15 s timeout
that is up to about 90 s per turn. I added a circuit breaker to `LLMClient`: after 2
consecutive failed calls it skips the provider for 60 s (raising `LLMCircuitOpenError` at
once), so the NLP fallback answers immediately; the next call after the cool-down is a
trial. The sidebar shows a warning while it is open. Tested with an injected clock.

## 6. How to run and test my module

```bash
pytest tests/test_m4_integration.py tests/test_use_cases.py tests/test_edge_cases.py -q
# expected: 65 passed

./run_app.sh                                    # or: streamlit run src/recurtrack/ui/streamlit_app.py
# expected: browser opens at http://localhost:8501; sidebar shows provider/model, never the key

uvicorn recurtrack.api:app --port 8000          # then open http://localhost:8000/docs
curl -s localhost:8000/health
# expected: {"status":"ok","llm":"none (offline NLP)"} without a key, or "gemini / gemini-3.1-flash-lite"

python -m scripts.run_transcripts               # expected: wrote 14 scenarios to docs/05_transcripts.md
python -m scripts.build_evidence                # expected: pytest exit 0: 195/195, wrote docs/04_testing_and_results.md
python -m scripts.check_secrets                 # expected: no key-like strings in committable files
```

## 7. My 3.5-minute video script (11:30–15:00)

| Time | Show | Say |
|---|---|---|
| 11:30 | Face/name card | "I'm Shweta Gaur, 2025aa05644. I built the Streamlit UI, the Gemini provider layer and the integration." |
| 11:45 | `llm/`, `config.py`, `ui/` files; `.env.example` (never `.env`) | "Settings come from .env; the key is a secret string, never shown or logged. Without a key the app runs offline." |
| 12:10 | App sidebar | "Provider and model, the LLM toggle, call statistics, and the live dialogue state." |
| 12:30 | Salaried sample → confirm all → "summary" → "export as csv"; open the CSV | "The summary and the CSV carry the same total, ₹18,830.92 a month (UC7)." |
| 13:00 | Stop the network or set a wrong model id; send a low-confidence message | "Gemini fails; the client retries, then the NLU falls back to the classifier: the caption says nlp_fallback, and after two failures the circuit breaker skips Gemini for 60 seconds (E6)." |
| 13:35 | `providers.py` at `timeout_ms`; `client.py` at `_call` | "Design decision: one client owns retries, validation and the breaker; providers are thin and the mock makes all tests offline. Challenge: the SDK timeout is in milliseconds; 15 would have meant 15 ms." |
| 14:10 | `uvicorn recurtrack.api:app`, `/docs`, POST `/chat` | "The same assistant as an HTTP API with the same session store." |
| 14:35 | `pytest tests/test_m4_integration.py tests/test_use_cases.py tests/test_edge_cases.py -q` | "87 tests pass, including one per use case." |
| 14:55 | — | "Back to the team for the wrap-up." |

## 8. Likely viva questions

1. **Where does the key live and how do you keep it out of the repo?** Only in `.env`, which is git-ignored from the first commit; `.env.example` has placeholders; `check_secrets.py` and a test fail if a key-shaped string is committable; logs are redacted.
2. **What happens with no key?** `LLM_PROVIDER=gemini` without a key becomes `none`, the sidebar explains why, and everything runs on the NLP path. The user can also paste a key into the sidebar's masked field.
3. **Can the app use another LLM?** Yes: `GroqProvider` (`llm/groq_provider.py`) calls Groq's OpenAI-compatible API over `httpx` (no new SDK) with JSON mode, temperature 0 and `openai/gpt-oss-20b` pinned. `config.detect_provider` picks Gemini or Groq from the key's prefix, so the same retry, circuit-breaker and NLP-fallback contract applies to both. Tested offline with `httpx.MockTransport`.
4. **How is a key typed in the UI kept safe?** It is a password field; on Enter the value moves into `st.session_state` (server memory for that browser session) and the field is cleared, so only "Gemini key set: ••••••••" is shown. `config.with_api_key` wraps it in a `SecretStr`. It is never written to disk, `.env` or SQLite, never logged, and "Forget key" removes it. Tested headless with `AppTest`.
3. **Which errors are retried?** Timeouts, network errors, 408/429/5xx, with exponential backoff (0.5 s, 1 s), at most 2 retries. 400/401/403/404 and empty answers fail at once.
4. **Why not retry invalid JSON?** At temperature 0 the same prompt tends to give the same output; the caller falls back to NLP instead.
5. **What is the circuit breaker?** After 2 consecutive failed calls the client stops calling the provider for 60 s and fails immediately, so users don't wait for timeouts; the first call after the cool-down is a trial.
6. **Why temperature 0 and JSON mode with a schema?** Reproducible, parseable answers; Pydantic still validates them because the model can still return something unexpected.
7. **How are tests deterministic and offline?** `MockProvider` gives scripted answers or errors (timeouts, rate limits) or keyword rules; the Gemini provider is tested with a fake SDK client.
8. **How do you test the Streamlit app?** `streamlit.testing.v1.AppTest` runs the app headless and drives the chat input; shaping logic is in `components.py` with normal unit tests.
9. **How does the UI toggle work?** It rebuilds the services with or without the LLM (cached per setting); the session state is unaffected.
10. **Why a FastAPI wrapper?** Evidence of a callable API and a second client for the same dialogue manager; sessions are shared through SQLite.
11. **How are the transcripts and test table kept honest?** They are generated from the same `SCENARIOS` the tests assert, and the result column comes from `junit.xml`.
12. **What does the latency benchmark measure?** `handle_turn` end to end on the offline path over every scenario turn, 5 repetitions: p95 3.2 ms on the development Mac (to be re-measured on Prayogshala).

## 9. My commits

- Branch: `feat/m4-shweta` [TODO: link]
- Pull request: [TODO: link]
- Commits: [TODO: code commit] · [TODO: tests commit] · [TODO: docs commit] · [TODO: my own improvement]
