# M3 Saravanan Nallamuthu (2025ab05285): Dialogue manager

## 1. What I built

**In plain words:** I built the "brain" of the conversation. It remembers what has been
said, asks about unclear charges one at a time, understands "it", "that" and "the second
one", asks a targeted question when something is missing, applies corrections like
"Spotify is actually ₹199" and shows old → new totals, can undo, answers "what if I cancel
Netflix?" without changing anything, and saves the session so it can be resumed.

**Technically:** a state-machine dialogue manager with a `DialogueState` dataclass (stage,
candidates, confirmation queue, focus, last numbered list, pending clarification slot, undo
stack of snapshots, turn history), slot filling and reference-resolution policies, a
correction layer that returns typed `Change` diffs, deterministic response templates with a
number-preservation check on any LLM rephrasing, and SQLite persistence.

## 2. My files, classes and functions

*Table M3-1. Files owned by M3.*

| File | Class / function | One-line purpose |
|---|---|---|
| `src/recurtrack/dialogue/state.py` | `Stage`, `Slot`, `Pending`, `UndoEntry`, `TurnRecord` | Stages (IDLE, NEED_STATEMENT, CONFIRMING, SUMMARY), open questions, undo snapshots, turn log |
| | `DialogueState` (`snapshot`, `restore`, `with_status`, `known_merchants`, `to_dict`, `from_dict`) | Everything the assistant remembers, serialisable |
| `src/recurtrack/dialogue/policies.py` | `resolve_targets`, `Resolution` | Which charge(s) the user means: name → ordinal → open question → focus → ask |
| | `candidates_for_merchant`, `narrow_by_amount`, `default_options`, `pick_from_options` | Disambiguation helpers ("the ₹149 one", "2") |
| | `continues_previous` | Elliptical follow-ups ("and in October?") |
| | `missing_slot`, `amount_problem`, `resolve_month_year`, `NEEDS_STATEMENT`, `MULTI_TARGET` | Slot-filling and validation rules |
| `src/recurtrack/dialogue/corrections.py` | `confirm`, `set_frequency`, `set_amount`, `cancel` | Apply a change, snapshot first, return `Change(old → new, totals)` |
| | `undo`, `what_if`, `monthly_total`, `Change`, `WhatIf` | Exact undo; hypothetical savings without mutation |
| `src/recurtrack/dialogue/responses.py` | `analysis_reply`, `question_for`, `change_reply`, `summary_reply`, `spend_reply`, `what_if_reply` | Deterministic templates that carry every number |
| | `export_attachment` | CSV/Markdown export with monthly and yearly totals |
| | `numbers_in`, `safe_rephrase` | Accept LLM rewording only if the set of numbers is identical |
| `src/recurtrack/dialogue/store.py` | `SessionStore` (`save`, `load`, `list_sessions`, `delete`) | SQLite persistence; corrupt rows load as `None` |
| `src/recurtrack/dialogue/manager.py` | `DialogueManager.handle_turn` | One turn end to end; never raises |
| | `load_upload`, `load_named`, `_dispatch`, `_run`, `_try_resume` | Loading, routing, slot resumption |
| | `_correct_amount`, `_ask_spend`, `_explain`, `_export`, `_undo`, … | One handler per intent |
| `tests/test_m3_dialogue.py` | 39 tests | Confirmation loop, corrections, undo, references, slots, persistence, rephrase check |

## 3. How it fits the architecture

- **Called by M4:** `handle_turn(state, text) -> BotReply(text, table, attachment, options)`;
  `load_upload` / `load_named` from the sidebar; `SessionStore` for new/resume.
- **Calls M1:** `HybridNLU.understand(text, known_merchants, context_hint)`. I pass the
  merchants in the statement and a hint about the open question, so short answers like "yes"
  are understood in context.
- **Calls M2:** `detect_recurring` on load; `monthly_breakdown`, `spend_in_month`,
  `explain_candidate` for answers.
- **Optional M4 LLM:** `TextLLM.generate_text` for rephrasing, guarded by `safe_rephrase`.

## 4. Key design decision

**Decision:** an explicit state with a confirmation queue and global intents, instead of a
strict form-filling flow or an LLM keeping the state in its prompt.

| Alternative | Why not |
|---|---|
| Strict linear flow (must answer each question before anything else) | Users interrupt: "wait, why did you flag that?" or "actually Spotify is ₹199" in the middle of the loop. Global intents keep the queue position |
| Let the LLM hold the conversation state | State would be implicit, not testable, could drift and could be changed by injected text; numbers could be altered |
| Mutable candidates edited in place | Undo would need reverse operations; immutable objects + snapshots make undo exact and simple |

## 5. Technical challenge and how I solved it

**Knowing what "it", "that", "the second one" and "and in October?" refer to.** A single
`focus` field was not enough. I defined a fixed resolution order in `resolve_targets`: a named
merchant wins (narrowed by amount, so "the ₹149 one" picks the right Google plan); then an
ordinal over the last numbered list; then the open confirmation question; then the focus;
otherwise ask with numbered options and store a `Pending` slot so the next answer ("2",
"the second one", "₹149") completes the original request. In Phase 5 the transcripts showed
"how much was Spotify in August?" → "and in October?" answering for *all* charges, so I added
`continues_previous`: a turn that starts with "and / what about", names no merchant and has
the same intent as the previous turn reuses the focus.

**Second challenge: exact undo without corrupting the queue.** Each change first stores a
snapshot of candidates, queue, stage and focus. Candidates are immutable, so a snapshot is a
cheap shallow copy, and undo restores the exact previous total (UC4: ₹16,891.92 →
₹16,831.92). The undo history is saved with the session, so it survives a restart.

## 6. How to run and test my module

```bash
pytest tests/test_m3_dialogue.py -q
# expected: 30 passed

pytest tests/test_use_cases.py -k "uc2 or uc3 or uc4 or uc6" -q
# expected: 8 passed (UC2, UC3, UC4, UC6 criterion tests + their no-crash runs)

python - <<'PY'
from recurtrack.config import load_settings
from recurtrack.service import build_services
from recurtrack.dialogue.state import DialogueState
svc = build_services(load_settings(None, environ={"LLM_PROVIDER": "none"}))
s = DialogueState()
for t in ["what are my subscriptions?", "salaried", "I cancelled the gym", "undo"]:
    print(">>", t); print(svc.manager.handle_turn(s, t).text.splitlines()[0])
PY
# expected: asks which statement → loads salaried → "Done: cancelled Cult.fit. Monthly total ₹15,098 → ₹13,099." → "Undone: ..."
```

## 7. My 3.5-minute video script (08:00–11:30)

| Time | Show | Say |
|---|---|---|
| 08:00 | Face/name card | "I'm Saravanan Nallamuthu, 2025ab05285. I built the dialogue manager: state, clarifications, corrections and memory." |
| 08:15 | `dialogue/` files; Figure 3 state machine | "Four stages. Corrections, follow-ups and what-if work in any stage without losing the place in the confirmation queue." |
| 08:40 | New session: "what are my subscriptions?", then "salaried" | "No statement yet, so I ask which one, and then finish the original request (UC2). Watch the state panel: stage, waiting_for." |
| 09:05 | New session, family sample: "yes", "yes", "it's quarterly", …, "no, that's food" | "One question at a time; 'it's quarterly' applies to the charge being asked about (UC3)." |
| 09:45 | "I cancelled the gym", "Spotify is actually ₹199", "undo" | "Every correction shows old → new; undo restores the exact total (UC4)." |
| 10:10 | "what if I cancel Netflix and Spotify?", then "summary" | "Saves ₹788 a month, and the total afterwards is unchanged (UC6)." |
| 10:30 | Sidebar: New session, then Resume saved session | "The whole state, including undo history, is saved in SQLite after each turn." |
| 10:45 | `policies.py` at `resolve_targets` | "Design decision: explicit state, not an LLM holding the state. Challenge: resolving 'it', 'the second one' and 'and in October?'. Fixed resolution order plus pending slots." |
| 11:15 | `pytest tests/test_m3_dialogue.py -q` | "All 39 tests pass. Over to Shweta." |

## 8. Likely viva questions

1. **What is in `DialogueState`?** Statement and period, candidates by id, queue, stage, focus, last numbered list, pending slot, undo stack and turn history.
2. **Why a queue for confirmations?** The user is asked one charge at a time in a stable order, and can leave the loop for a correction or question and come back to the same place.
3. **How does "yes" know which charge?** If a confirmation question is open and no other charge is named, "yes" applies to it; if nothing is open, the bot says nothing is waiting for confirmation.
4. **How is "the second one" resolved?** Against `last_listed`, the last numbered list shown.
5. **What if the LLM proposes a change the user did not spell out?** M1 flags it `needs_confirmation`; I store `Pending(Slot.CONFIRM_ACTION, intent, entities, targets)` and ask "Just to check: mark Netflix as cancelled? (yes/no)". "yes" applies it to exactly those targets, "no" changes nothing, anything else drops the question.
6. **What happens when information is missing?** A `Pending(slot, intent, entities)` is stored and a targeted question asked; the next turn is tried as the answer first and the original request continues.
6. **How do you reject an invalid amount?** `amount_problem` refuses amounts above ₹10 lakh or with more than two decimals and asks again; zero is not extracted as an amount, so the bot asks for the correct amount.
7. **How does undo work?** Snapshot before each change; undo pops and restores it. Immutable candidates make snapshots cheap and exact.
8. **Why doesn't what-if change the state?** It computes the savings on the current candidates without applying anything and says so; a test compares state before and after.
9. **How do you guarantee the LLM doesn't change numbers?** `safe_rephrase` extracts all numbers from the template and from the LLM text; if the sets differ, the template is used.
10. **What if something crashes inside a turn?** `handle_turn` catches it at one boundary, logs it and returns "Sorry, something went wrong… your data is unchanged"; the turn is still recorded.
11. **How are sessions persisted?** The state is serialised to JSON (`to_dict`) in an SQLite row after every turn; a corrupt row loads as `None`.
12. **Why was the `ANALYSED` stage removed?** No code path ever stayed in it: after a load the manager moves straight to CONFIRMING or SUMMARY. We removed it so the state diagram matches the code exactly.

## 9. My commits

- Branch: `feat/m3-saravanan` [TODO: link]
- Pull request: [TODO: link]
- Commits: [TODO: code commit] · [TODO: tests commit] · [TODO: docs commit] · [TODO: my own improvement]
