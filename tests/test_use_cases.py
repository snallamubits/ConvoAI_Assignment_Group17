"""One end-to-end test per use case (UC1–UC7), offline NLP path.

Each test runs the scripted conversation from ``scripts/run_transcripts.py`` (the same script
that writes ``docs/05_transcripts.md``) and checks that use case's success criterion.
"""

from __future__ import annotations

import csv
import io
from dataclasses import replace

import pytest

from recurtrack.dialogue.corrections import monthly_total
from recurtrack.dialogue.state import Stage
from recurtrack.schemas import CandidateStatus, Frequency
from scripts.run_transcripts import SCENARIOS, ScenarioRun, run_scenario

BY_ID = {s.id: s for s in SCENARIOS}


def run(uc: str) -> ScenarioRun:
    return run_scenario(BY_ID[uc])


def texts(r: ScenarioRun) -> list[str]:
    return [t.reply.text for t in r.turns]


def by_merchant(r: ScenarioRun, merchant: str, plan: str | None = None):
    return next(
        c
        for c in r.state.candidates.values()
        if c.merchant == merchant and (plan is None or c.plan_label == plan)
    )


def test_uc1_load_lists_candidates_with_confidence():
    r = run("UC1")
    table = r.turns[0].reply.table
    assert table is not None and len(table) == 10
    assert all(row["Confidence"].endswith("%") and row["Frequency"] for row in table)
    clear = {row["Charge"] for row in table if row["Status"] == "detected"}
    assert clear == {"Netflix", "Cult.fit", "HDFC Bank Loan"}
    assert len(r.state.queue) == 7 and r.state.stage is Stage.CONFIRMING


def test_uc2_missing_statement_asks_then_completes_original_request():
    r = run("UC2")
    first, second = texts(r)
    assert "Which one should I use" in first and r.turns[0].reply.table is None
    assert "Loaded **salaried**" in second and r.turns[1].reply.table is not None
    assert second.count("Is it a quarterly payment?") == 1  # first question shown once


def test_uc3_confirmation_loop_carries_context():
    r = run("UC3")
    replies = texts(r)
    assert all("Next (" in t for t in replies[1:-1])  # one question at a time
    assert "Green Valley School confirmed as quarterly" in replies[3]
    assert "JioHotstar (Annual) confirmed as yearly" in replies[6]
    assert "Swiggy marked as not recurring" in replies[8]
    assert by_merchant(r, "Swiggy").status is CandidateStatus.REJECTED
    assert by_merchant(r, "Jio", "₹749 plan").status is CandidateStatus.REJECTED
    assert r.state.stage is Stage.SUMMARY and not r.state.queue
    assert str(monthly_total(r.state)) == "46338.78"


def test_uc4_corrections_show_old_to_new_and_undo_restores():
    r = run("UC4")
    cancel, amount, undo = texts(r)
    assert "cancelled Cult.fit" in cancel and "₹18,830.92 → ₹16,831.92" in cancel
    assert "₹139 → ₹199" in amount and "₹16,831.92 → ₹16,891.92" in amount
    assert undo.startswith("Undone:") and "₹16,891.92 → ₹16,831.92" in undo
    assert by_merchant(r, "Spotify").typical_amount == 139
    assert by_merchant(r, "Cult.fit").status is CandidateStatus.CANCELLED


def test_uc5_follow_ups_resolve_references_and_show_evidence():
    r = run("UC5")
    why, it_aug, and_oct, google, second = texts(r)
    assert "SAL-00008" in why and "median 31 days" in why and "₹119 to ₹139" in why
    assert it_aug.startswith("Spotify cost ₹119 in August 2026")
    assert and_oct.startswith("Spotify cost ₹139 in October 2026")  # ellipsis keeps focus
    assert "Which one do you mean?" in google and r.turns[3].reply.options
    assert second.startswith("Google (₹149 plan) cost ₹149 in July 2026")


def test_uc6_what_if_reports_savings_and_changes_nothing():
    r = run("UC6")
    what_if, summary = texts(r)
    assert "save ₹788 a month (₹9,456 a year)" in what_if
    assert "I have not changed anything" in what_if
    assert "₹18,830.92 a month" in summary
    baseline = run_scenario(replace(BY_ID["UC6"], turns=()))  # setup only, no what-if
    assert r.state.candidates == baseline.state.candidates
    assert len(r.state.undo_stack) == len(baseline.state.undo_stack)


def test_uc7_summary_and_exports_agree():
    r = run("UC7")
    summary, csv_turn, md_turn = r.turns
    assert "9 recurring charges" in summary.reply.text
    assert (
        "₹18,830.92 a month" in summary.reply.text and "₹2,25,971.04 a year" in summary.reply.text
    )
    rows = list(csv.reader(io.StringIO(csv_turn.reply.attachment.content)))
    assert rows[0][0] == "merchant" and len(rows) == 1 + 9 + 2
    assert rows[-2] == ["TOTAL (monthly)", "", "", "", "18830.92"]
    markdown = md_turn.reply.attachment.content
    assert markdown.startswith("| merchant |") and "18830.92" in markdown
    yearly = by_merchant(r, "Amazon")
    assert yearly.frequency is Frequency.YEARLY  # "it's yearly" from setup kept


@pytest.mark.parametrize("uc", [s.id for s in SCENARIOS])
def test_every_scenario_runs_without_internal_errors(uc):
    r = run_scenario(BY_ID[uc])
    assert all("went wrong" not in t.reply.text.lower() for t in r.turns)
    assert all(t.reply.text.strip() for t in r.turns)
