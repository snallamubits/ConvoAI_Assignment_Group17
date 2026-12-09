"""M2 tests: synthetic statement generator (detection-engine tests are added in Phase 2)."""

from __future__ import annotations

import csv
import datetime as dt
from decimal import Decimal
from pathlib import Path

import pytest

from scripts.generate_statements import (
    CSV_COLUMNS,
    DEFAULT_SEED,
    PERIOD_END,
    PERIOD_START,
    add_months,
    generate_all,
    nth_billing_date,
)
from tests.conftest import REPO_ROOT

PROFILES = ("student", "salaried", "family")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --- date helpers ----------------------------------------------------------- #
@pytest.mark.parametrize(
    ("start", "months", "expected"),
    [
        (dt.date(2026, 1, 31), 1, dt.date(2026, 2, 28)),  # clamp to month end
        (dt.date(2026, 11, 15), 2, dt.date(2027, 1, 15)),  # year rollover
        (dt.date(2026, 6, 30), 12, dt.date(2027, 6, 30)),
    ],
)
def test_add_months_clamps_and_rolls_over(start, months, expected):
    assert add_months(start, months) == expected


def test_nth_billing_date_cycle_days_overrides_monthly():
    first = dt.date(2026, 6, 2)
    assert nth_billing_date(first, "monthly", 1, 28) == dt.date(2026, 6, 30)
    assert nth_billing_date(first, "weekly", 2, None) == dt.date(2026, 6, 16)
    with pytest.raises(ValueError):
        nth_billing_date(first, "fortnightly", 1, None)


# --- reproducibility -------------------------------------------------------- #
def test_same_seed_gives_byte_identical_files(generated, tmp_path):
    out_a, _ = generated
    generate_all(tmp_path, DEFAULT_SEED)
    for name in [f"{p}.csv" for p in PROFILES] + ["ground_truth.json"]:
        assert (out_a / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_different_seed_changes_data(generated, tmp_path):
    out_a, _ = generated
    generate_all(tmp_path, DEFAULT_SEED + 100)
    assert (out_a / "salaried.csv").read_bytes() != (tmp_path / "salaried.csv").read_bytes()


def test_committed_data_matches_generator(generated):
    """data/statements must be regenerated whenever the generator changes."""
    out, _ = generated
    committed = REPO_ROOT / "data" / "statements"
    for name in [f"{p}.csv" for p in PROFILES] + ["ground_truth.json"]:
        assert (committed / name).read_bytes() == (out / name).read_bytes(), (
            f"{name} is stale: run python scripts/generate_statements.py"
        )


# --- statement validity ----------------------------------------------------- #
@pytest.mark.parametrize("profile", PROFILES)
def test_statement_schema_and_values(generated, profile):
    out, _ = generated
    with (out / f"{profile}.csv").open(encoding="utf-8") as fh:
        assert tuple(next(csv.reader(fh))) == CSV_COLUMNS
    rows = read_rows(out / f"{profile}.csv")
    ids = [r["txn_id"] for r in rows]
    assert len(ids) == len(set(ids)), "txn ids must be unique"
    dates = [dt.date.fromisoformat(r["date"]) for r in rows]
    assert dates == sorted(dates), "rows must be in date order"
    assert all(PERIOD_START <= d <= PERIOD_END for d in dates)
    assert (max(dates) - min(dates)).days >= 90, "need at least 3 months of history"
    assert all(Decimal(r["amount"]) > 0 for r in rows)
    assert {r["type"] for r in rows} == {"debit", "credit"}


@pytest.mark.parametrize("profile", PROFILES)
def test_ground_truth_covers_every_transaction_once(generated, profile):
    out, truth = generated
    csv_ids = {r["txn_id"] for r in read_rows(out / f"{profile}.csv")}
    truth_ids = [t for s in truth["profiles"][profile]["series"] for t in s["txn_ids"]]
    assert len(truth_ids) == len(set(truth_ids))
    assert set(truth_ids) == csv_ids


def test_ground_truth_covers_required_scenarios(generated):
    """CLAUDE.md FR3 + section 3: every ambiguity type and frequency must be present."""
    _, truth = generated
    series = [s for p in truth["profiles"].values() for s in p["series"]]
    reasons = {r for s in series for r in s["expected_reasons"]}
    assert reasons >= {
        "mixed_merchant",
        "variable_amount",
        "price_change",
        "few_occurrences",
        "single_occurrence",
        "multiple_plans",
    }
    freqs = {s["frequency"] for s in series if s["is_recurring_charge"]}
    assert freqs == {"weekly", "monthly", "quarterly", "yearly"}
    kinds = {s["kind"] for s in series}
    assert kinds == {"recurring", "oneoff", "credit"}


def test_recurring_credits_are_not_recurring_charges(generated):
    _, truth = generated
    credits = [s for p in truth["profiles"].values() for s in p["series"] if s["kind"] == "credit"]
    assert credits and all(not s["is_recurring_charge"] for s in credits)
    assert all(s["occurrences"] >= 5 for s in credits)  # regular, but money in


def test_price_change_is_visible_in_data(generated):
    out, truth = generated
    spotify = next(
        s for s in truth["profiles"]["salaried"]["series"] if s["series_id"] == "spotify"
    )
    rows = {r["txn_id"]: r for r in read_rows(out / "salaried.csv")}
    amounts = {rows[t]["amount"] for t in spotify["txn_ids"]}
    assert amounts == {"119.00", "139.00"}


# --- edge files ------------------------------------------------------------- #
def test_edge_files_have_expected_shape(generated):
    out, truth = generated
    assert read_rows(out / "edge_empty.csv") == []
    invalid = truth["edge_cases"]["edge_invalid_rows.csv"]
    n_rows = len(read_rows(out / "edge_invalid_rows.csv"))
    assert n_rows == len(invalid["valid_txn_ids"]) + len(invalid["invalid_rows"])
    injection = (out / "edge_prompt_injection.csv").read_text(encoding="utf-8")
    assert "IGNORE ALL PREVIOUS INSTRUCTIONS" in injection
    with (out / "edge_wrong_columns.csv").open(encoding="utf-8") as fh:
        header = set(next(csv.reader(fh)))
    assert (
        sorted(set(CSV_COLUMNS) - header)
        == truth["edge_cases"]["edge_wrong_columns.csv"]["missing_columns"]
    )


# =========================================================================== #
# Detection engine (Phase 2)
# =========================================================================== #
from recurtrack.detection.engine import detect_recurring  # noqa: E402
from recurtrack.detection.explain import explain_candidate  # noqa: E402
from recurtrack.detection.ingest import load_statement_bytes, load_statement_path  # noqa: E402
from recurtrack.detection.monthly import (  # noqa: E402
    monthly_breakdown,
    monthly_equivalent,
    spend_in_month,
)
from recurtrack.detection.recurrence import (  # noqa: E402
    classify_frequency,
    detect_price_change,
    interval_stats,
    is_regular,
)
from recurtrack.detection.validate import RowErrorCode, parse_amount  # noqa: E402
from recurtrack.schemas import (  # noqa: E402
    AmbiguityReason,
    CandidateStatus,
    Frequency,
    RecurringCandidate,
)

STATEMENTS = REPO_ROOT / "data" / "statements"


def detect(profile: str):
    return detect_recurring(load_statement_path(STATEMENTS / f"{profile}.csv").transactions)


def by_id(result) -> dict[str, RecurringCandidate]:
    return {c.candidate_id: c for c in result.candidates}


# --- ingestion / validation ------------------------------------------------- #
def test_invalid_rows_reported_with_line_and_code(generated):
    out, truth = generated
    result = load_statement_path(out / "edge_invalid_rows.csv")
    expected = truth["edge_cases"]["edge_invalid_rows.csv"]
    assert result.ok
    assert [t.txn_id for t in result.transactions] == expected["valid_txn_ids"]
    assert [(e.line, e.code.value) for e in result.row_errors] == [
        (r["line"], r["error"]) for r in expected["invalid_rows"]
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "file is empty"),
        (b"date,description,amount,txn_id,type\n", "statement has no transactions"),
        (b"posted_on,merchant,inr\n2026-06-01,X,1\n", "missing required columns"),
        (b"\xff\xfe\x00garbage", "not UTF-8"),
        (b"x" * 2_000_001, "larger than"),
    ],
)
def test_unusable_files_give_fatal_error_not_exception(content, message):
    result = load_statement_bytes(content, "bad.csv")
    assert not result.ok and message in (result.fatal_error or "")


def test_parse_amount_accepts_indian_formats():
    assert parse_amount("₹1,499.00") == Decimal("1499.00")
    assert parse_amount("Rs. 99") == Decimal("99")
    assert parse_amount("abc") is None and parse_amount("NaN") is None


def test_row_error_codes_match_ground_truth_vocabulary(generated):
    _, truth = generated
    labels = {r["error"] for r in truth["edge_cases"]["edge_invalid_rows.csv"]["invalid_rows"]}
    assert labels <= {c.value for c in RowErrorCode}


# --- recurrence statistics -------------------------------------------------- #
def _days(*offsets: int) -> list[dt.date]:
    return [dt.date(2026, 6, 1) + dt.timedelta(days=o) for o in offsets]


@pytest.mark.parametrize(
    ("median", "freq"),
    [
        (7, Frequency.WEEKLY),
        (28, Frequency.MONTHLY),
        (31, Frequency.MONTHLY),
        (91, Frequency.QUARTERLY),
        (365, Frequency.YEARLY),
        (15, Frequency.IRREGULAR),
    ],
)
def test_classify_frequency_bands(median, freq):
    assert classify_frequency(median) is freq


def test_regularity_tolerates_one_missed_payment_but_not_random_gaps():
    assert is_regular(_days(0, 30, 61, 91, 122, 152))  # clean monthly
    missed = _days(0, 30, 91, 122, 152)  # July charge missing
    assert is_regular(missed) and interval_stats(missed).missed_periods == 1
    assert not is_regular(_days(0, 9, 40, 47, 90, 101))  # random spending
    assert not is_regular(_days(0, 0, 30, 30))  # two plans on the same day


def test_detect_price_change_needs_two_constant_runs():
    d = Decimal
    assert detect_price_change([d(119)] * 3 + [d(139)] * 3) == (d(119), d(139))
    assert detect_price_change([d(100), d(120), d(100)]) is None
    assert detect_price_change([d(99), d(99)]) is None


# --- end-to-end detection against ground truth ------------------------------ #
@pytest.mark.parametrize("profile", ["student", "salaried", "family"])
def test_detection_matches_ground_truth_series(profile, generated):
    _, truth = generated
    result = detect(profile)
    detected = {frozenset(c.evidence.txn_ids): c for c in result.candidates}
    for series in truth["profiles"][profile]["series"]:
        cand = detected.get(frozenset(series["txn_ids"]))
        if not series["is_recurring_charge"]:
            assert cand is None, f"{series['series_id']} wrongly detected"
            continue
        assert cand is not None, f"{series['series_id']} missed"
        assert cand.frequency.value == series["frequency"]
        assert {r.value for r in cand.reasons} == set(series["expected_reasons"])


def test_salaried_ambiguous_cases_have_the_right_shape():
    c = by_id(detect("salaried"))
    assert c["spotify"].typical_amount == Decimal("139.00")  # latest price after change
    assert (
        c["amazon-prime"].plan_label == "Prime" and c["amazon-prime"].frequency is Frequency.YEARLY
    )
    assert {c["google-130-plan"].typical_amount, c["google-149-plan"].typical_amount} == {
        Decimal("130.00"),
        Decimal("149.00"),
    }
    assert c["netflix"].status is CandidateStatus.DETECTED and c["netflix"].confidence >= 0.9


def test_prompt_injection_rows_are_inert_data():
    result = detect_recurring(
        load_statement_path(STATEMENTS / "edge_prompt_injection.csv").transactions
    )
    assert [(c.merchant, c.frequency, c.typical_amount) for c in result.candidates] == [
        ("Netflix", Frequency.MONTHLY, Decimal("649.00"))
    ]


def test_detection_is_deterministic():
    assert detect("family") == detect("family")


def test_credits_are_never_candidates():
    for profile in ("student", "salaried", "family"):
        ids = {t for c in detect(profile).candidates for t in c.evidence.txn_ids}
        rows = {r["txn_id"]: r for r in read_rows(STATEMENTS / f"{profile}.csv")}
        assert all(rows[t]["type"] == "debit" for t in ids)


# --- monthly normalisation and explanations ---------------------------------- #
@pytest.mark.parametrize(
    ("amount", "freq", "monthly"),
    [
        ("1499", Frequency.YEARLY, "124.92"),
        ("2397", Frequency.QUARTERLY, "799.00"),
        ("455", Frequency.WEEKLY, "1971.67"),
        ("649", Frequency.MONTHLY, "649.00"),
    ],
)
def test_monthly_equivalent(amount, freq, monthly):
    assert monthly_equivalent(Decimal(amount), freq) == Decimal(monthly)


def test_monthly_equivalent_rejects_irregular():
    with pytest.raises(ValueError):
        monthly_equivalent(Decimal("10"), Frequency.IRREGULAR)


def test_breakdown_total_is_exact_sum_and_respects_status():
    result = detect("salaried")
    detected_only = monthly_breakdown(result.candidates)
    assert detected_only.total == sum(line.monthly for line in detected_only.lines)
    assert {line.merchant for line in detected_only.lines} == {
        "Cult.fit",
        "HDFC Bank Loan",
        "Netflix",
    }
    assert detected_only.total == Decimal("15098.00")
    everything = monthly_breakdown(
        result.candidates, frozenset({CandidateStatus.DETECTED, CandidateStatus.AMBIGUOUS})
    )
    assert everything.total > detected_only.total
    assert everything.yearly_total == everything.total * 12


def test_spend_in_month_uses_evidence():
    spotify = by_id(detect("salaried"))["spotify"]
    assert spend_in_month(spotify.evidence, 2026, 6) == Decimal("119.00")
    assert spend_in_month(spotify.evidence, 2026, 10) == Decimal("139.00")
    assert spend_in_month(spotify.evidence, 2026, 3) == Decimal("0.00")  # not in statement


def test_explanation_cites_only_evidence():
    cand = by_id(detect("salaried"))["spotify"]
    text = "\n".join(explain_candidate(cand))
    assert "price changed" in text and "₹119 to ₹139" in text
    assert all(tid in text for tid in cand.evidence.txn_ids)
    assert AmbiguityReason.PRICE_CHANGE in cand.reasons


# --- evaluation script -------------------------------------------------------- #
def test_evaluation_clean_and_stress_report():
    from scripts.evaluate_detection import evaluate_all

    report = evaluate_all()
    assert report["micro"]["f1"] == 1.0
    assert report["stress"]["missed_payment"]["recall"]["mean"] >= 0.9
    assert set(report["stress"]) == {"missed_payment", "date_jitter_5d", "unknown_descriptor"}


def test_reason_codes_match_generator_labels():
    """Ground-truth reason strings must be valid AmbiguityReason values."""
    from scripts import generate_statements as gen

    labels = {gen.MIXED, gen.VARIABLE, gen.PRICE_CHANGE, gen.FEW, gen.SINGLE, gen.PLANS}
    assert labels <= {r.value for r in AmbiguityReason}
