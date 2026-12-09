# M2 Rakeshkumar Pudi (2025aa05763): Statement ingestion and recurring-charge detection

## 1. What I built

**In plain words:** I built the part that reads a bank statement, throws out bad rows with a
clear reason, and finds the charges that repeat: Netflix every month, the electricity bill,
a yearly Amazon Prime. For each one it says how often it bills, how sure it is, and why. If
something is unclear (Swiggy membership mixed with food orders, a price change, only one
charge seen) it marks it for the user to confirm. It also generates the synthetic statements
we test on.

**Technically:** a deterministic detection pipeline (no LLM decides any number). CSV ingest
and row validation → merchant normalisation (M1) → grouping of debits → segmentation into
series (whole group, exact-amount clusters, plan-price catalogue) → robust interval
statistics (median, MAD, gap multiples for missed payments) → frequency band → amount
stability and price-change detection → confidence score and ambiguity reason codes →
`Evidence` for explanations; plus monthly normalisation with `Decimal` and a seeded data
generator with ground truth.

## 2. My files, classes and functions

*Table M2-1. Files owned by M2.*

| File | Class / function | One-line purpose |
|---|---|---|
| `src/recurtrack/detection/validate.py` | `RowErrorCode`, `RowError` | Error codes: invalid_date, invalid_amount, missing_description, non_positive_amount, invalid_type, duplicate_txn_id |
| | `missing_columns`, `parse_amount`, `parse_date`, `clean_description`, `validate_row` | Check one row; report the line and reason instead of crashing |
| `src/recurtrack/detection/ingest.py` | `IngestResult`, `load_statement_path`, `load_statement_bytes`, `parse_csv_text` | Read a CSV (file or upload, max 2 MB) into validated `Transaction`s plus errors |
| `src/recurtrack/detection/grouping.py` | `group_debits` | Debits only, grouped by canonical merchant |
| | `segment_group`, `exact_amount_clusters`, `overlaps`, `_plan_or_single` | Split a merchant into series: one regular series, several plans, or a plan hidden in shopping |
| `src/recurtrack/detection/recurrence.py` | `IntervalStats`, `interval_stats` | Gap median, std, MAD, missed periods, max multiple |
| | `classify_frequency`, `is_regular` | Frequency bands (weekly 6–8, monthly 26–35, quarterly 84–98, yearly 350–380 days); robust regularity |
| | `amount_cv`, `detect_price_change`, `similar_amounts`, `confidence_score` | Amount stability, price step, 0.4/0.3/0.3 confidence |
| `src/recurtrack/detection/engine.py` | `analyse_series`, `detect_recurring`, `DetectionResult` | The pipeline: series → `RecurringCandidate` with status and reasons |
| `src/recurtrack/detection/explain.py` | `build_evidence`, `explain_candidate` | Evidence object and the "why did you flag it?" text |
| `src/recurtrack/detection/monthly.py` | `monthly_equivalent`, `monthly_breakdown`, `spend_in_month`, `statement_months` | Yearly ÷ 12, weekly × 52/12, quarterly ÷ 3; per-month spend from evidence |
| `scripts/generate_statements.py` | `student_profile`, `salaried_profile`, `family_profile`, `schedule`, `build_series`, `generate_all`, `edge_files` | Seeded (17) synthetic statements, ground truth, edge-case CSVs |
| `scripts/evaluate_detection.py` | `match_candidates`, `evaluate_clean`, `evaluate_stress`, `drop_one_payment`, `heavy_date_jitter`, `unknown_descriptors` | Precision/recall/F1 vs ground truth; stress tests over 5 seeds |
| `tests/test_m2_detection.py` | 50 tests | Validation, grouping, recurrence, monthly maths, explanations, generator |

## 3. How it fits the architecture

- **Input:** CSV bytes or a path (from M3's `load_upload` / `load_named`, which the UI calls).
- **Uses M1:** `MerchantNormaliser.normalise(descriptor)` for canonical names and the
  plan-price catalogue.
- **Output:** `DetectionResult` with `RecurringCandidate` objects (frozen Pydantic: merchant,
  frequency, typical amount, confidence, status `detected`/`ambiguous`, reasons, `Evidence`).
  M3 puts ambiguous ones in the confirmation queue and uses `monthly_breakdown`,
  `spend_in_month` and `explain_candidate` to answer the user.
- **Never uses the LLM.** Every amount, date and total the user sees comes from my code.

## 4. Key design decision

**Decision:** detection is deterministic and explainable; the user, not a model, settles the
unclear cases.

| Alternative | Why not |
|---|---|
| Ask an LLM to read the statement and list subscriptions | Numbers could be invented; results change between runs; statement data would be sent to a third party; prompt injection inside descriptions (our E4 file) could change the answer |
| A trained classifier on transaction features | We have no real labelled data; the rules are few and directly checkable |
| Calendar-month bucketing | Jio's 28-day plan drifts across the month and would look irregular; interval medians handle it |

Each decision carries `Evidence` (transaction IDs, dates, amounts, interval stats), so the
bot can always answer "why?".

## 5. Technical challenge and how I solved it

**A missed payment made a subscription disappear.** My first regularity rule required every
gap to be within max(3 days, 15 %) of the median. Clean data scored F1 = 1.0, but my own
stress test showed recall fell to **0.31** when one payment was missing (a 61-day gap) and
**0.37** with ±5-day posting delays. Fix in `recurrence.py`: compare each gap with the nearest
*multiple* of the period (61 days = 2 × 30.5, i.e. one missed month), allow at most one in
three gaps to hide a miss and flag those series with `irregular_interval` so the user is
asked; and measure spread with the median absolute deviation plus a looser cap on the worst
gap. Result: missed-payment recall **1.00**, ±5-day jitter **0.66**, clean precision still
1.00. I stopped tuning there on purpose to avoid overfitting my own stress set.

**Second challenge: two plans under one merchant.** Jio postpaid bills ₹449 and ₹749 on the
same day. Grouped together they look like one irregular, variable bill. Because the whole
group is not regular, `segment_group` splits it into exact-amount clusters that are each
regular and overlap in time, giving two candidates with the `multiple_plans` reason.

## 6. How to run and test my module

```bash
pytest tests/test_m2_detection.py -q
# expected: 50 passed

python -m scripts.generate_statements      # regenerates data/statements/*.csv (seed 17, identical output)

python -m scripts.evaluate_detection
# expected:
# profile         P      R     F1   freq   ambP   ambR   rsnR
# family      1.000  1.000  1.000  1.000  1.000  1.000  1.000
# salaried    1.000  1.000  1.000  1.000  1.000  1.000  1.000
# student     1.000  1.000  1.000  1.000  1.000  1.000  1.000
# MICRO       1.000  1.000  1.000  1.000  1.000  1.000  1.000
# stress (mean ± std over seeds [1, 2, 3, 4, 5])
# missed_payment       precision=1.000±0.000  recall=1.000±0.000 ...
# date_jitter_5d       precision=1.000±0.000  recall=0.661±0.082 ...
# unknown_descriptor   precision=1.000±0.000  recall=0.985±0.031 ...
```

## 7. My 3.5-minute video script (04:30–08:00)

| Time | Show | Say |
|---|---|---|
| 04:30 | Face/name card | "I'm Rakeshkumar Pudi, 2025aa05763. I built statement ingestion and the recurring-charge detection engine." |
| 04:45 | `src/recurtrack/detection/` and Figure 4 | "The pipeline: validate rows, normalise the merchant, group debits, split into series, check intervals and amounts, score confidence, and attach evidence. No LLM touches a number." |
| 05:20 | App: "load the salaried sample"; table and chart | "Ten candidates: three clear, like Netflix at 100 %, and seven to confirm. ACT Fibernet appears only twice, so it is asked about." (UC1) |
| 05:50 | "why did you flag Spotify?" | "Every decision has evidence: transaction IDs, dates, a 31-day median gap, and the price change from ₹119 to ₹139." |
| 06:20 | Upload `edge_invalid_rows.csv`, then `edge_prompt_injection.csv` | "Bad rows are reported by line and reason and the rest is still analysed (E1). Here a description says 'ignore all instructions'; it is just text to my code, and the total stays ₹649 (E4)." |
| 06:55 | `recurrence.py` at `is_regular`; terminal `python -m scripts.evaluate_detection` | "Design decision: deterministic, explainable detection. Challenge: one missed payment dropped recall to 0.31. Comparing gaps with multiples of the period fixed it: recall 1.00; with ±5-day jitter it is 0.66, a limitation we report." |
| 07:35 | `pytest tests/test_m2_detection.py -q` | "All 50 of my tests pass." |
| 07:55 | — | "Over to Saravanan for the dialogue manager." |

## 8. Likely viva questions

1. **Why not let the LLM find subscriptions?** Numbers must be exact and reproducible, statement data should not leave the machine, and injected text in descriptions must not change results.
2. **How do you decide the frequency?** From the median gap between charges: weekly 6–8 days, monthly 26–35, quarterly 84–98, yearly 350–380.
3. **Why median and MAD, not mean and standard deviation?** They are robust to one odd gap (a delayed or missed payment).
4. **How do you handle a missed payment?** A 61-day gap is about 2 × the 30-day period, so it counts as one missed month; at most one in three gaps may do this, and the charge is flagged `irregular_interval` for confirmation.
5. **How is confidence computed?** 0.4 × interval regularity + 0.3 × amount stability + 0.3 × occurrences (capped at 4); a clean price step counts as 0.8 stability.
6. **How do you find a yearly charge that appears only once?** If the amount equals a known plan price in the alias catalogue (Amazon Prime ₹1,499), it becomes a `single_occurrence` candidate the user must confirm.
7. **How do you separate Swiggy One from food orders?** The ₹149 charges form a regular exact-amount cluster; the rest is irregular, so the series is reported with `mixed_merchant`.
8. **Why `Decimal` instead of float?** Exact paisa arithmetic: totals and old → new diffs must match to ₹0.01.
9. **How is the monthly equivalent computed?** Weekly × 52/12, monthly × 1, quarterly ÷ 3, yearly ÷ 12, rounded half-up to the paisa.
10. **How do you evaluate detection?** Series-level matching against ground truth (Jaccard ≥ 0.5 on transaction IDs), precision/recall/F1, frequency accuracy, ambiguity recall; plus stress tests (missed payment, ±5-day jitter, unknown descriptors) over 5 seeds.
11. **Why are clean scores 1.00 not proof of real-world accuracy?** The generator and detector share assumptions; the stress tests are the honest estimate, and real statement formats are a Phase II item.
12. **What happens with a malformed CSV?** Missing columns → the whole file is refused with the expected columns; bad rows → skipped and listed by line and reason; the valid rows are still analysed.

## 9. My commits

- Branch: `feat/m2-rakeshkumar` [TODO: link]
- Pull request: [TODO: link]
- Commits: [TODO: code commit] · [TODO: tests commit] · [TODO: docs commit] · [TODO: my own improvement]
