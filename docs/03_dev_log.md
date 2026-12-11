# RecurTrack development log (Phase I)

Group 17 · S1-26_AIMLCZG521 Conversational AI · Assignment 1

This log records how the Phase I implementation was built, the problems our checks found and
how each was fixed. The code, tests and source files cited here have the full detail. It was
compiled on 10 December 2026 from the module owners' notes (`docs/members/M1`–`M4`), comments
in the code, evaluation output and the Git history.

## How we worked

- **Design first.** Before any code was generated we fixed the project choice, the requirements
  and use cases (`docs/01_problem_and_use_cases.md`), the 25 % module split, the technology
  constraints (hybrid NLP + LLM, deterministic numbers, offline fallback, mock LLM for tests) and
  the rules for handling secrets (`docs/02_architecture.md`).
- **AI assistance.** We used Claude, through Claude Code, to generate code, tests and
  documentation in phases (see Section 8 of the technical report). After each phase the module
  owner reviewed the output, ran the tests and evaluations, and approved the next phase. Every
  defect below was found by one of those checks (unit tests, stress evaluation, scripted
  end-to-end transcripts or a live LLM run), not by inspection alone.
- **Order of integration.** Modules were merged into `main` by pull request:
  M1 NLU (PR #1) → M2 detection (PR #2) → M3 dialogue → M4 UI and integration (PR #4),
  followed by end-to-end testing, LLM evaluation and the final documents.

## Timeline from the Git history

| Date | Member | Work merged (commit) |
|---|---|---|
| 9 Dec 2026 | M1 Bharath M | Project scaffold (5eadfc3), shared data contracts (44137a7), problem definition and architecture docs (6b2b2e5), hybrid NLU (23fec9e), NLU tests (90f3391); merged as PR #1 (045da05) |
| 9 Dec 2026 | M2 Rakeshkumar Pudi | Synthetic statement generator (7880e6d), detection engine and evaluation (00a33e0), detection tests (bdf431f), module docs (3109b29); merged as PR #2 (ac01807) |
| 9 Dec 2026 | M3 Saravanan Nallamuthu | Dialogue state, policies, corrections, undo/what-if, SQLite store (5091dcf), turn handler and number-checked templates (8294f23), dialogue tests (6bf9c19), module docs (586e78d) |
| 10 Dec 2026 | M4 Shweta Gaur | Settings and LLM client (e2fd92c), service wiring, Streamlit UI and FastAPI (2f732d9), integration, use-case and edge-case tests (1626973), module docs (0e17b6d); merged as PR #4 |
| 10 Dec 2026 | All | Full test suite run on BITS Prayogshala: 250 passed in 24.18 s (report, Figures 14–15) |

## Defects found and fixed

Each entry gives what went wrong, how we found it, the fix, and the check that now guards it.

### D1. NLU confidence threshold was over-confident (M1)

- **Problem.** Cross-validation on the 640 templated training sentences picked a threshold of
  **0.20**. Templated sentences are very similar to one another, so out-of-fold confidence was
  inflated, and on realistic hand-written text 0.20 accepts many wrong answers.
- **Found by.** `scripts/evaluate_nlu.py` on the 128 hand-written evaluation utterances.
- **Fix.** Repeated stratified split-half selection on the hand-written set (5 seeds × 2
  halves): one half picks the lowest threshold whose accepted turns reach 98 % accuracy, the
  other half measures it. The median choice is **0.50**. On unseen halves it covers
  72.7 % ± 7.6 % of turns at 96.5 % ± 4.0 % accuracy.
- **Guarded by.** `NLU_CONFIDENCE_THRESHOLD=0.50` in `.env.example`; `evaluate_nlu.py`.

### D2. A vague message cancelled a charge (M1, M3)

- **Problem.** In end-to-end testing (Phase 5), "netflix?" scored 0.61 for `mark_cancelled`,
  and the bot cancelled Netflix. The training templates had taught "merchant name alone ≈
  cancellation".
- **Fix, step 1.** `REQUIRED_CUES`: on the NLP path a cancellation needs a cue word (cancel,
  stopped, anymore, …). Without one, confidence becomes 0 and the LLM is asked; offline, the
  bot asks the user to rephrase. All 8 real cancellation sentences in the eval set still pass.
- **Follow-up (live Gemini run).** The LLM made the same mistake: "netflix?" came back as
  `confirm_yes` at 0.95 and the bot replied "Done: Netflix confirmed." The guard had only
  checked the classifier. `confirm_yes` and `confirm_no` now have cue lists too, and the guard
  also checks the LLM's answer.
- **Follow-up (opposite risk).** "drop the netflix thing, done with it" was understood by Gemini
  but rejected for lacking a cue. The cue list now includes everyday phrasings (drop, done
  with, get rid of, don't need, ditch, nahi chahiye). An LLM answer without a cue is no longer
  discarded: it is flagged `needs_confirmation`, and the dialogue manager asks "Just to check:
  mark Netflix as cancelled? (yes/no)" before changing anything.
- **Guarded by.** `test_vague_merchant_mention_never_cancels_on_nlp_path`,
  `test_llm_state_change_without_cue_needs_confirmation`,
  `test_everyday_cancellation_phrasings_count_as_cues`,
  `test_every_labelled_state_change_utterance_has_its_cue` (test_m1_nlu.py);
  `test_vague_text_is_not_confirmed_even_if_the_llm_says_yes`,
  `test_uncued_cancellation_applies_only_after_yes` (test_m3_dialogue.py);
  `test_e7_invalid_amount_unknown_merchant_and_vague_cancel` (test_edge_cases.py).

### D3. Low-confidence guesses acted on without the LLM (M3)

- **Problem.** With the LLM off, classifier guesses below 0.40 were right only about 48 % of
  the time on the evaluation set (23 turns), yet the bot acted on them (Phase 3).
- **Fix.** `LOW_CONFIDENCE_FLOOR = 0.40` in `dialogue/manager.py`: below it, the bot asks the
  user to rephrase instead of acting.
- **Guarded by.** `test_low_confidence_fallback_asks_instead_of_acting` (test_m3_dialogue.py).

### D4. One missed payment made a subscription disappear (M2)

- **Problem.** The first regularity rule required every gap to be within max(3 days, 15 %) of
  the median gap. Clean data scored F1 = 1.0, but the stress test showed recall fell to
  **0.31** with one missed payment (a 61-day gap) and **0.37** with ±5-day posting delays.
- **Found by.** `scripts/evaluate_detection.py` stress scenarios (5 seeds).
- **Fix.** In `detection/recurrence.py`, each gap is compared with the nearest multiple of the
  period (61 days = 2 × 30.5, one missed month); at most one in three gaps may hide a miss, and
  those series are flagged `irregular_interval` so the user is asked. Spread is measured with
  the median absolute deviation (≤ max(2 days, 10 %)) plus a looser cap on the worst gap
  (≤ max(4 days, 35 %)).
- **Result.** Missed-payment recall **1.00**, ±5-day jitter recall **0.66**, clean precision
  still 1.00. We stopped tuning here on purpose to avoid overfitting our own stress set; the
  remaining jitter weakness is limitation L1 in the report.
- **Guarded by.** `test_regularity_tolerates_one_missed_payment_but_not_random_gaps`
  (test_m2_detection.py); `evaluate_detection.py` output in `docs/evidence/metrics.json`.

### D5. Two plans under one merchant looked like one irregular bill (M2)

- **Problem.** Jio charges ₹449 and ₹749 on the same day. Grouped together they look like one
  irregular, variable bill.
- **Fix.** When a whole group is not regular, `segment_group` splits it into exact-amount
  clusters that are each regular and overlap in time. This gives two candidates with the
  `multiple_plans` reason, and the rest becomes one-off spending (`mixed_merchant`).
- **Guarded by.** The `test_m2_detection.py` check that every ambiguity type, including
  `multiple_plans`, appears in the generated data and is detected.

### D6. "and in October?" answered for all charges (M3)

- **Problem.** In the Phase 5 transcripts, "how much was Spotify in August?" followed by
  "and in October?" answered for all charges instead of Spotify.
- **Fix.** A fixed resolution order in `policies.resolve_targets` (named merchant, narrowed by
  amount → ordinal over the last list → open question → focus → ask with numbered options and
  a `Pending` slot), plus `continues_previous`: a turn that starts with "and" or "what about",
  names no merchant and has the same intent as the previous turn reuses the focus.
- **Guarded by.** `test_ambiguous_merchant_asks_which_then_ordinal_resolves`,
  `test_why_did_you_flag_it_explains_the_focus` (test_m3_dialogue.py);
  `test_uc5_follow_ups_resolve_references_and_show_evidence` (test_use_cases.py).

### D7. Unused dialogue stage (M3)

- **Problem.** The state machine had an `ANALYSED` stage that no code path ever stayed in:
  after a load the manager moves straight to `CONFIRMING` or `SUMMARY`. The state diagram did
  not match the code.
- **Fix.** Removed the stage. `Stage` is now `IDLE`, `NEED_STATEMENT`, `CONFIRMING`, `SUMMARY`
  (`dialogue/state.py`), and report Figure 4 matches it.

### D8. Gemini timeout passed in seconds instead of milliseconds (M4)

- **Problem.** `LLM_TIMEOUT_SECONDS=15` is in seconds, but `google-genai`
  `HttpOptions.timeout` is in milliseconds. Passing 15 directly would give a 15 ms timeout:
  every live call would time out and silently fall back to NLP, so the hybrid would look as if
  it worked while the LLM was never used.
- **Fix.** `GeminiProvider` converts the value to milliseconds.
- **Guarded by.** `test_gemini_request_is_pinned_json_mode_temperature_and_ms_timeout`
  (test_m4_integration.py) asserts `timeout == 15000`, temperature 0, JSON mode and the
  response schema, using a fake SDK client.

### D9. Very slow turns when the LLM is down (M4)

- **Problem.** The E6 scenario (Phase 5) showed one turn could make two LLM calls (NLU and
  rephrase), each with 3 attempts: up to about 90 s per turn at a 15 s timeout.
- **Fix.** A circuit breaker in `LLMClient`: after 2 consecutive failed calls it skips the
  provider for 60 s (`LLMCircuitOpenError` at once), so the NLP fallback answers immediately.
  The first call after the cool-down is a trial, and the sidebar shows a warning while the
  breaker is open.
- **Guarded by.** `test_circuit_breaker_opens_after_repeated_failures_and_recovers` (injected
  clock), `test_llm_outage_falls_back_to_nlp_and_conversation_continues`
  (test_m4_integration.py); `test_e6_llm_outage_falls_back_to_nlp_without_crashing`
  (test_edge_cases.py).

### D10. Weak test assertions (all)

- **Problem.** Review found tests that would pass without proving the behaviour they were
  named after.
- **Fix.** The use-case and dialogue tests now assert exact values: totals to ₹0.01 (UC4
  ₹18,830.92 → ₹16,831.92 → ₹16,891.92 → ₹16,831.92), cited transaction IDs, unchanged state
  after what-if, and export totals equal to the on-screen total.
- **Guarded by.** `tests/test_use_cases.py` (UC1–UC7);
  `test_breakdown_total_is_exact_sum_and_respects_status` (test_m2_detection.py);
  `test_what_if_reports_savings_without_changing_state`, `test_export_matches_summary_total`
  (test_m3_dialogue.py).

## Evaluation notes

- **Gemini free-tier quota.** During the 384-call LLM evaluation, the Gemini free tier hit its
  daily quota at call 87, so the reported LLM figures use Groq (`openai/gpt-oss-20b`, one run
  of 128 utterances: hybrid accuracy 0.945). Repeating the run with Gemini on a paid tier, and
  with `--runs 3` for both providers, is limitation L3 in the report.
- **Verification on BITS Prayogshala.** The full suite was re-run on the Prayogshala JupyterLab
  container (Linux, Python 3.12.3, pytest 9.2.0) on 10 December 2026: 250 passed in 24.18 s.
  Latency figures in the report are still from the development machine (limitation L10).
