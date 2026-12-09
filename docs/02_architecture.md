# 2. Architecture and Design (D2)

This document describes the code as it is at tag `assignment-1`. Every box in the diagrams is
a real file, and every arrow is a real call. The Mermaid sources below render on GitHub; the
exported figures used in the report are in `docs/diagrams/` (SVG + PNG).

## 2.1 High-level architecture

*Figure 1. High-level architecture and module ownership (`docs/diagrams/fig1_architecture.svg`).*

```mermaid
flowchart LR
    U([User]) -->|chat turn / upload| UI["Streamlit UI<br/>ui/streamlit_app.py<br/><b>M4</b>"]
    API["FastAPI<br/>api.py <b>M4</b>"] --> DM
    UI --> DM["Dialogue manager<br/>dialogue/manager.py<br/><b>M3</b>"]
    SVC["service.py + config.py<br/>wiring, .env <b>M4</b>"] -.builds.-> DM
    DM -->|text, known merchants,<br/>context hint| NLU["Hybrid NLU<br/>nlu/hybrid.py<br/><b>M1</b>"]
    NLU -->|NLUResult| DM
    NLU -. confidence < 0.50 only .-> LLM["LLM client<br/>llm/client.py<br/>retries, validation,<br/>circuit breaker <b>M4</b>"]
    LLM -.-> G[(Google Gemini<br/>gemini-3.1-flash-lite)]
    LLM -.-> MOCK[(Mock provider<br/>tests, demos)]
    DM -->|CSV bytes / path| DET["Detection engine<br/>detection/*<br/><b>M2</b>"]
    DET -->|descriptor| MN["Merchant normaliser<br/>nlu/merchant_normaliser.py<br/><b>M1</b>"]
    DET -->|RecurringCandidate + Evidence| DM
    DM --> RG["Responses<br/>dialogue/responses.py<br/><b>M3</b>"]
    RG -. optional rephrase,<br/>numbers checked .-> LLM
    DM <--> ST[(SessionStore<br/>SQLite <b>M3</b>)]
    CSV[(data/statements/*.csv)] --> DET
```

**Design principles**

1. **Numbers are deterministic.** Detection, monthly normalisation, totals, diffs and exports
   are plain Python with `Decimal`. The LLM can classify intent or reword a reply, but it never
   produces a number the user sees: `safe_rephrase` compares every number in the LLM's text
   with the template's numbers and falls back to the template on any mismatch.
2. **The LLM is optional.** Everything works with `LLM_PROVIDER=none`. The LLM is called only
   when the classifier's confidence is below 0.50 (about 26 % of turns on the eval set). If it
   fails, the NLP result is used (`source = nlp_fallback`); after 2 failed calls a circuit
   breaker skips it for 60 s.
3. **Untrusted data stays out of prompts.** Merchant descriptors and transaction rows are never
   put into an LLM prompt. The LLM sees the user's message (inside `<user_message>` delimiters),
   the list of canonical merchant names and a short context hint. This blocks prompt
   injection from statement data (E4) and limits what data leaves the machine.
4. **The conversation never crashes.** `DialogueManager.handle_turn` catches everything at one
   boundary, logs it and returns a polite message with the data unchanged.

## 2.2 User-to-response pipeline (one turn)

*Figure 2. One conversational turn (`docs/diagrams/fig2_turn_sequence.svg`).*

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (M4)
    participant DM as DialogueManager (M3)
    participant NLU as HybridNLU (M1)
    participant LLM as LLMClient (M4)
    participant COR as corrections + detection.monthly (M3, M2)
    participant ST as SessionStore (M3)
    User->>UI: "it's yearly"
    UI->>DM: handle_turn(state, text)
    DM->>NLU: understand(text, known_merchants, context_hint)
    NLU->>NLU: normalise_text, extract_entities (regex + RapidFuzz), TF-IDF + LR predict
    alt confidence < 0.50 and LLM enabled
        NLU->>LLM: generate_json(SYSTEM_PROMPT, user prompt, LLMIntentOutput)
        LLM-->>NLU: validated intent (or LLMError → NLP fallback)
    end
    NLU-->>DM: NLUResult(set_frequency, frequency=yearly, source)
    DM->>DM: pending slot? → resolve_targets ("it" → current question / focus)
    DM->>COR: set_frequency(state, id, yearly) → Change(old → new, totals)
    COR-->>DM: monthly total ₹16,434.75 → ₹16,559.67
    DM->>DM: change_reply template (+ safe_rephrase if enabled)
    DM->>ST: save(state)
    DM-->>UI: BotReply(text, table, attachment)
    UI-->>User: message, caption (intent · source · confidence · ms), state panel
```

## 2.3 Dialogue state machine

*Figure 3. Dialogue stages (`dialogue/state.py`, `docs/diagrams/fig3_state_machine.svg`).*

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> NEED_STATEMENT: asks about charges, no statement
    NEED_STATEMENT --> CONFIRMING: statement given, ambiguous charges
    NEED_STATEMENT --> SUMMARY: statement given, nothing ambiguous
    IDLE --> CONFIRMING: load OK, ambiguous charges
    IDLE --> SUMMARY: load OK, nothing ambiguous
    IDLE --> IDLE: invalid / empty CSV (error shown)
    CONFIRMING --> CONFIRMING: yes / no / frequency / amount (next in queue)
    CONFIRMING --> SUMMARY: queue empty
    CONFIRMING --> CONFIRMING: correction / follow-up / what-if (queue kept)
    SUMMARY --> SUMMARY: correction / undo / what-if / follow-up / export
    SUMMARY --> CONFIRMING: load another statement
```

Corrections, follow-ups, what-if and undo are **global intents**: they are accepted in any
stage once a statement is loaded and do not lose the confirmation-queue position.

**`DialogueState` (dataclass, `dialogue/state.py`)**

| Field | Purpose |
|---|---|
| `session_id`, `statement`, `period` | Which statement is loaded and the months it covers |
| `candidates: dict[id, RecurringCandidate]` | Current truth per charge (immutable objects, replaced on change) |
| `queue`, `stage` | Charges still to confirm, in order; current stage |
| `focus` | Charge that "it/that" refers to (last discussed) |
| `last_listed` | Last numbered list shown, for "the second one" |
| `pending: Pending(slot, intent, entities, options)` | An open clarification question (missing statement, amount, which charge) |
| `undo_stack: list[UndoEntry]` | Snapshots before each change, for undo and old → new reporting |
| `turns: list[TurnRecord]` | User text, bot text, intent, NLU source, confidence, latency |

The whole state is saved to SQLite after every turn (`to_dict` / `from_dict`), so a session
(including its undo history) can be resumed after a restart.

## 2.4 Module interfaces

*Table 1. Interfaces between modules.*

| Producer → Consumer | Interface | Type |
|---|---|---|
| M2 ingest → M2/M3 | `load_statement_path(path)`, `load_statement_bytes(data, name)` → `IngestResult(transactions, errors)` | Pydantic `Transaction` (frozen, `Decimal`) |
| M1 → M2 | `MerchantNormaliser.normalise(descriptor) -> MerchantMatch` | Pydantic |
| M2 → M3 | `detect_recurring(transactions, normaliser) -> DetectionResult` of `RecurringCandidate` + `Evidence` | Pydantic, frozen |
| M2 → M3 | `monthly_breakdown(candidates)`, `spend_in_month(evidence, y, m)`, `explain_candidate(c)` | `Decimal`, `list[str]` |
| M1 → M3 | `HybridNLU.understand(text, known_merchants, context_hint) -> NLUResult` | Pydantic (`intent`, `entities`, `confidence`, `source`) |
| M4 → M1 | `StructuredLLM.generate_json(system, user, schema)` | Protocol, implemented by `LLMClient` |
| M4 → M3 | `TextLLM.generate_text(system, user)` (rephrase) | Protocol, implemented by `LLMClient` |
| M3 → M4 | `DialogueManager.handle_turn(state, text) -> BotReply`, `load_upload`, `load_named` | dataclass |
| M3 → M4 | `SessionStore.save(state)`, `load(session_id)`, `list_sessions()` | SQLite |
| M4 | `load_settings() -> Settings`, `build_services(settings, use_llm) -> Services` | Pydantic, dataclass |

## 2.5 Data

*Figure 4. Detection data flow, from statement rows to recurring candidates (M2, `docs/diagrams/fig4_detection_flow.svg`).*

![Detection data flow](diagrams/fig4_detection_flow.svg)

| Asset | Producer | Content |
|---|---|---|
| `data/statements/{student,salaried,family}.csv` | `scripts/generate_statements.py` (seed 17) | 80 / 116 / 133 rows, Jun–Nov 2026, columns `date,description,amount,txn_id,type` |
| `data/statements/edge_*.csv` | same | invalid rows, empty file, wrong columns, prompt injection |
| `data/statements/ground_truth.json` | same | per series: txn ids, recurring flag, frequency, expected ambiguity reasons |
| `data/merchant_aliases.json` | M1 | canonical merchant → aliases, keywords, category, subscription flag, plan prices |
| `data/nlu_train.jsonl` (640) / `nlu_eval.jsonl` (128) | M1 | templated training utterances / hand-written eval utterances, 16 intents, disjoint |
| `data/sessions/sessions.sqlite3` | runtime (git-ignored) | saved dialogue states |

**Scenario coverage in the synthetic data**

| Scenario | Example (profile) |
|---|---|
| Clear monthly subscription | Netflix (all), Cult.fit (salaried) |
| 28-day "monthly" plan | Jio prepaid (student) |
| Price change | Spotify 119 → 139 (salaried), 59 → 69 (student) |
| Variable bill | BESCOM electricity, Airtel postpaid, weekly milk |
| Mixed merchant | Swiggy One + food orders; Amazon Prime + shopping |
| Single occurrence (yearly) | Amazon Prime, JioHotstar, LIC |
| Few occurrences (quarterly) | ACT Fibernet, school fees |
| Same merchant, two plans | Google One + YouTube Premium; Jio ₹449 + ₹749 |
| Look-alike one-offs | Uber, Zomato, DMart, BigBasket, Amazon shopping |
| Recurring **credits** (must be ignored) | Salary, parent transfer |

## 2.6 Technology decision table

*Table 2. Technology choices.*

| Concern | Choice | Alternatives considered | Why |
|---|---|---|---|
| Language / runtime | Python 3.12 | 3.13 | Course standard; every pinned dependency has 3.12 wheels |
| UI | Streamlit 1.68 (`st.chat_message`, `st.chat_input`) | Gradio, React | Chat, tables, charts and downloads in one Python process; headless `AppTest` for tests |
| Intent classifier | TF-IDF (word 1–2 + char 2–5) + Logistic Regression (scikit-learn) | Fine-tuned BERT, LLM-only | 0.07 ms per turn, offline, probabilities to compare with a threshold, explainable |
| Entities | Regex rules + RapidFuzz | spaCy NER | Amounts, months, frequencies and ordinals follow fixed patterns; fuzzy matching handles merchant typos |
| LLM | Google Gemini `gemini-3.1-flash-lite` via `google-genai` 3.8.0, temperature 0, JSON mode + schema | A larger Gemini model, local Ollama | Lowest cost and latency in the family; only low-confidence turns use it. Pinned for reproducibility |
| Validation | Pydantic v2 | dataclasses + manual checks | Typed, immutable contracts; validates LLM JSON output |
| Money | `decimal.Decimal` | float | Exact paisa arithmetic for totals and diffs |
| Persistence | SQLite (stdlib) | Redis, JSON files | No extra service; atomic writes; sessions can be resumed |
| Callable API | FastAPI | Flask | Typed request/response and automatic `/docs` |
| Tests / lint | pytest 9, ruff | unittest, flake8 | Fixtures/parametrisation; one fast linter + formatter |

## 2.7 Ownership (25 % each)

| Member | Module | Technical challenge (actual, see `dev_log.md`) |
|---|---|---|
| M1 Bharath M | Hybrid NLU, merchant normaliser, NLU data and evaluation | Choosing the threshold without tuning on the test set (train-CV picked 0.20; split-half picked 0.50); blocking cancellations from vague text |
| M2 Rakeshkumar Pudi | Ingestion, validation, detection, explanations, data generator, detection evaluation | Separating two plans and mixed spending under one merchant; staying regular when a payment is missed (recall 0.31 → 1.00) |
| M3 Saravanan Nallamuthu | Dialogue state machine, policies, corrections/undo, what-if, persistence, responses | Reference resolution ("it", "the second one", "and in October?") and exact undo without corrupting the queue |
| M4 Shweta Gaur | LLM provider layer (Gemini + mock, retries, circuit breaker), config, Streamlit UI, API, transcripts, evidence | Gemini timeout unit (ms, not s) and keeping turns fast and safe when the LLM is down |
