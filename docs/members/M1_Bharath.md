# M1 Bharath M (2025aa05641): Hybrid NLU

## 1. What I built

**In plain words:** I built the part that reads what the user types and works out what
they want ("it's yearly" means "set this charge's frequency to yearly") and which charge they
mean. It works offline with a small fast classifier and asks Google Gemini only when it is
unsure. It also turns messy bank descriptors like `NETFLIX DI SI 845912 MUMBAI` into a clean
merchant name (`Netflix`).

**Technically:** a hybrid natural-language-understanding module. Text normalisation and
rule-based entity extraction (regex for amounts, months, frequencies, ordinals, export format;
token-sequence alias matching + RapidFuzz for merchants) feed a TF-IDF (word 1–2 + char 2–5
grams) + Logistic Regression intent classifier over 16 intents. A confidence threshold of
0.50, chosen by repeated split-half selection on a held-out hand-written set, decides when to
ask the LLM, whose JSON answer is validated by Pydantic. A cue-word guard stops vague text from
cancelling, confirming or rejecting a charge, whichever path (classifier or LLM) decided.

## 2. My files, classes and functions

*Table M1-1. Files owned by M1.*

| File | Class / function | One-line purpose |
|---|---|---|
| `src/recurtrack/nlu/intents.py` | `Intent`, `NLUSource`, `Entities`, `NLUResult` | The 16 intents and the typed result every turn produces |
| `src/recurtrack/nlu/entities.py` | `normalise_text` | Lower-case, clean Unicode, cap at 500 characters |
| | `extract_amount`, `extract_frequency`, `extract_month`, `extract_ordinal`, `extract_export_format` | Regex extractors (₹/Rs/INR, months incl. "may", "the second one") |
| | `extract_entities` | Runs all extractors plus merchant matching into one `Entities` |
| | `mask_entities` | Replaces merchants/amounts/months with `zmerchant`/`zamount`/`zmonth` before classification |
| `src/recurtrack/nlu/merchant_normaliser.py` | `MerchantNormaliser.normalise` | Descriptor → canonical merchant (alias, then fuzzy ≥ 85, else unknown) |
| | `MerchantNormaliser.find_in_text` | Merchants mentioned in user text (all merchants for a shared keyword like "emi") |
| | `MerchantNormaliser.from_json`, `info`, `default_normaliser` | Load `data/merchant_aliases.json`, plan prices, categories |
| `src/recurtrack/nlu/classifier.py` | `IntentClassifier.fit / predict / predict_many` | TF-IDF + Logistic Regression pipeline with probabilities |
| | `load_jsonl`, `default_classifier` | Read labelled data; train on `nlu_train.jsonl` at start-up |
| `src/recurtrack/nlu/hybrid.py` | `HybridNLU.understand` | The hybrid policy: rules + classifier, LLM if unsure, fallback if the LLM fails |
| | `SYSTEM_PROMPT`, `build_user_prompt`, `LLMIntentOutput` | Structured prompt with `<user_message>` delimiters and the JSON schema |
| | `REQUIRED_CUES`, `missing_required_cue` | Safety guard for state-changing intents |
| `scripts/build_nlu_data.py` | `build` | 640 templated training utterances (16 × 40), seed 17 |
| `scripts/evaluate_nlu.py` | `evaluate`, `split_half_selection`, `coverage_curve` | NLP-only metrics, confusion matrix, threshold selection |
| `scripts/evaluate_llm_nlu.py` | `evaluate`, `one_run`, `CachedLLM`, `evaluation_client`, `provider_failures` | LLM-only vs hybrid accuracy, 3 runs, mean/std; patient client, refuses rate-limited (invalid) runs |
| `data/merchant_aliases.json`, `data/nlu_train.jsonl`, `data/nlu_eval.jsonl` | | Merchant knowledge, training data, held-out eval set (128) |
| `tests/test_m1_nlu.py` | 59 tests | Normaliser, extractors, classifier, hybrid routing, guard, eval pipeline |

## 3. How it fits the architecture

- **Input:** raw user text, the merchants in the loaded statement and a context hint ("bot
  asked: is the ₹1,499 Amazon charge recurring?") from M3's `DialogueManager`.
- **Output:** `NLUResult(intent, entities, confidence, source)` where `source` is `nlp`,
  `llm`, `nlp_fallback` or `rule`. M3 decides what to do with it.
- **Used by M2:** `MerchantNormaliser.normalise` groups transactions by canonical merchant and
  provides plan prices (e.g. Amazon Prime ₹1,499 yearly).
- **Uses M4:** the `StructuredLLM` protocol (`generate_json`), implemented by M4's
  `LLMClient` (Gemini or mock). My code never imports the Gemini SDK.

## 4. Key design decision

**Decision:** classify with a small classical model first and call the LLM only below a
confidence threshold chosen from data.

| Alternative | Why not |
|---|---|
| LLM for every turn | ~4× more LLM calls (128 vs 33 on the eval set), network latency on every turn, and nothing works without a key |
| Classifier only | 0.875 accuracy on realistic text; the low-confidence quarter of turns is where most errors are |
| Fine-tuned BERT | Needs a GPU or slow CPU inference and more labelled data; probabilities not better calibrated for our small data |

With the threshold at 0.50 the classifier answers 74.2 % of eval turns at 0.99 accuracy and
only 33 of 128 turns go to the LLM.

## 5. Technical challenge and how I solved it

**Choosing the threshold without fooling myself.** My first approach used cross-validation
on the training set. It picked 0.20, because templated sentences are very similar to each
other, so out-of-fold confidence was inflated. On realistic hand-written text a 0.20
threshold accepts many wrong answers. I switched to **repeated stratified split-half
selection on the hand-written set**: one half chooses the lowest threshold whose accepted
turns reach 98 % accuracy, the other half measures it; repeated over 5 seeds × 2 halves. The
median choice is 0.50, and on unseen halves it covers 72.7 % ± 7.6 % of turns at
96.5 % ± 4.0 % accuracy.

**Second challenge (Phase 5): vague text cancelled a charge.** End-to-end testing showed
"netflix?" scored 0.61 for `mark_cancelled`, so the bot cancelled Netflix. The training
templates taught "merchant name alone ≈ cancellation". I added `REQUIRED_CUES`: on the NLP
path, a cancellation needs a cue word (cancel, stopped, anymore, …); otherwise confidence
becomes 0 and the LLM is asked (or, offline, the bot asks the user to rephrase). All 8 real cancellation
sentences in the eval set still pass.

**Third challenge (live Gemini test): the LLM made the same mistake.** Running the scripted
scenarios against Gemini, "netflix?" came back as `confirm_yes` at 0.95 and the bot replied
"Done: Netflix confirmed." The guard only checked the classifier. Now `confirm_yes` and
`confirm_no` have cue lists too, and the guard also checks the LLM's answer. A later live test
showed the opposite risk: "drop the netflix thing, done with it" was understood by Gemini
but rejected for lacking a cue, and the user was told to rephrase. So the cue list now has
everyday phrasings (drop, done with, get rid of, don't need, ditch, nahi chahiye), and an
uncued LLM answer is no longer thrown away: it is flagged `needs_confirmation`, and the
dialogue manager asks "Just to check: mark Netflix as cancelled? (yes/no)". A test
checks that every labelled confirm/reject/cancel utterance in our data still has its cue, so
the guard costs no accuracy (NLP-only metrics unchanged).

## 6. How to run and test my module

```bash
pytest tests/test_m1_nlu.py -q
# expected: 52 passed

python -m scripts.evaluate_nlu
# expected (key lines):
# NLP-only on eval: accuracy=0.875 macro-F1=0.871 latency=0.07 ms/turn
# threshold (median of 10 split-half selections): 0.5  [train-CV would pick 0.2]
#   at that threshold on eval: NLP answers 74.2% of turns with accuracy 0.990; 33 of 128 turns would go to the LLM

python -m scripts.evaluate_llm_nlu --llm groq --limit 10                     # 1-minute smoke test first
python -m scripts.evaluate_llm_nlu --llm groq --min-interval 4     # needs GROQ_API_KEY in .env
# (--llm gemini works the same with GOOGLE_API_KEY; prints INVALID and writes nothing
#  if any call still fails after retries)
# measured (Groq openai/gpt-oss-20b, 1 run, 128 calls, 0 failures):
#   llm_only: accuracy=0.8672, macro_f1=0.8684, latency_ms_mean=500.9, latency_ms_p95=757.0
#   hybrid:   accuracy=0.9453, macro_f1=0.9443, llm_turns=33, llm_calls_saved_pct=74.2

python -c "from recurtrack.nlu.hybrid import HybridNLU; print(HybridNLU().understand('Spotify is actually Rs 199'))"
# expected: intent=correct_amount, amount=199, merchants=['Spotify'], source=nlp
```

## 7. My 3.5-minute video script (01:00–04:30)

| Time | Show | Say |
|---|---|---|
| 01:00 | Face/name card | "I'm Bharath M, 2025aa05641. I built the hybrid NLU: how the assistant understands each message." |
| 01:15 | `src/recurtrack/nlu/` in the editor; open `hybrid.py` at `understand` | "Each turn: normalise, extract entities with rules, classify the intent with TF-IDF and logistic regression. If confidence is below 0.50, we ask Gemini for structured JSON, validated by Pydantic. If Gemini fails, we keep the classifier's answer." |
| 01:50 | App: load salaried, then "why did you flag Spotify?", "how much was it in August?", "and in October?" | "The caption under each reply shows the intent, source and confidence. 'it' resolves to Spotify because my entities carry no merchant, so the dialogue manager uses the focus." (UC5) |
| 02:30 | Type a low-confidence phrase, e.g. "on what basis is netflix monthly", with the LLM toggle on | "Confidence 0.34 is below the threshold, so this turn went to the LLM: the caption says source llm." |
| 02:55 | Terminal: `python -m scripts.evaluate_nlu` | "Design decision: classifier first, LLM only when unsure. On 128 hand-written sentences, 74 % are answered offline at 99 % accuracy; only 33 need the LLM." |
| 03:25 | `evaluate_nlu.py` docstring | "Challenge: cross-validation on templated data picked 0.20, which was over-confident. I used split-half selection on the hand-written set instead and got 0.50." |
| 03:55 | Type "netflix?" in the app; then `pytest tests/test_m1_nlu.py -q` | "Second fix: vague text used to cancel Netflix. Now a cancellation needs a cue word. All 59 of my tests pass." |
| 04:25 | — | "Over to Rakeshkumar for detection." |

## 8. Likely viva questions

1. **Why TF-IDF + Logistic Regression and not an LLM for everything?** Speed (0.07 ms/turn), it works offline, and its calibrated probabilities let us decide when the LLM is needed; the LLM is used for 26 % of turns.
2. **Why word and character n-grams?** Words capture phrases ("what if"); character 2–5 grams handle typos and morphology ("cancelled"/"canceled").
3. **What is entity masking and why?** Merchants, amounts and months are replaced with placeholders before classification, so the model learns sentence patterns, not specific merchant names.
4. **How was 0.50 chosen?** Repeated stratified split-half selection on the hand-written eval set (5 seeds × 2), lowest threshold with ≥ 98 % accepted accuracy on the dev half; median of 10 choices.
5. **Isn't choosing the threshold on the eval set data leakage?** Each choice is measured on the other half that did not choose it; we report those held-out numbers (72.7 % ± 7.6 % coverage, 96.5 % ± 4.0 % accuracy). The classifier itself never sees the eval set.
6. **How do you stop prompt injection?** The user text is wrapped in `<user_message>` delimiters with an instruction that it is data; the output must match a strict JSON schema; the LLM can only pick merchants from the known list and can never set amounts; transaction descriptions are never sent to the LLM.
6b. **Does the hybrid design actually pay off?** Yes, measured on the 128 held-out utterances (Groq `openai/gpt-oss-20b`, temperature 0, 1 run, 0 failed calls): NLP-only 0.875 accuracy, LLM-only 0.867, hybrid **0.945** (macro-F1 0.944). The hybrid asks the LLM for only 33 of 128 turns (74.2 % of calls saved), LLM p95 latency 757 ms. Each path fixes the other's mistakes: the classifier is right on confident turns, the LLM on the unclear ones.
7. **What happens when Gemini is down?** M4's client retries temporary errors, then raises; I return the classifier's answer with `source = nlp_fallback`. Below 0.40 confidence the dialogue manager asks the user to rephrase instead of guessing.
8. **How does fuzzy matching avoid false positives?** Exact alias token sequences first (longest first), fuzzy only for aliases of 5+ characters at RapidFuzz score ≥ 85.
9. **Why does "JioHotstar" not match "Jio"?** Longest alias sequence wins, and matching is on whole tokens, not substrings.
10. **What is macro-F1 and why report it?** The unweighted mean of per-intent F1; it shows whether rare intents are handled, not only frequent ones. NLP-only macro-F1 is 0.871.
11. **Why can't the LLM set amounts?** Numbers must be deterministic and traceable; amounts come only from regex on the user's own text.
12. **How many LLM calls does the evaluation make, and why reuse?** 128 per run: the hybrid run reuses the LLM-only answers for identical prompts through `CachedLLM`, so we don't pay twice.

## 9. My commits

Repository: https://github.com/snallamubits/ConvoAI_Assignment_Group17

- Scaffold (as first committer, on `main`):
  [5eadfc3](https://github.com/snallamubits/ConvoAI_Assignment_Group17/commit/5eadfc3) packaging and config ·
  [44137a7](https://github.com/snallamubits/ConvoAI_Assignment_Group17/commit/44137a7) shared data contracts ·
  [6b2b2e5](https://github.com/snallamubits/ConvoAI_Assignment_Group17/commit/6b2b2e5) problem, use cases and architecture docs
- PR 1, hybrid NLU, branch `feat/m1-bharath-nlu`:
  [pull request #1](https://github.com/snallamubits/ConvoAI_Assignment_Group17/pull/1) ·
  [23fec9e](https://github.com/snallamubits/ConvoAI_Assignment_Group17/commit/23fec9e) NLU code ·
  [90f3391](https://github.com/snallamubits/ConvoAI_Assignment_Group17/commit/90f3391) NLU tests
- PR 2, LLM evaluation and cross-module NLU tests, branch `feat/m1-bharath-llm-eval`: the pull request
  that adds this document (evaluation script, two cross-module tests, module documentation).
