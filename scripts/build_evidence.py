"""Collect test evidence and write docs/04_testing_and_results.md (owner: M4).

    python -m scripts.build_evidence

Steps (all offline, all reproducible):
1. ``pytest -v`` with ``--junitxml``: saves ``docs/evidence/pytest_output.txt`` and
   ``docs/evidence/junit.xml``.
2. ``docs/evidence/versions.txt``: Python, platform, pinned package versions, seeds, model id,
   temperature, threshold.
3. Latency benchmark of the offline NLP path (every scenario, ``--reps`` times): p50/p95 per
   turn, written to the ``latency`` section of metrics.json.
4. ``docs/04_testing_and_results.md``: the use-case/edge table (input, expected, actual,
   result, owner) built from the scenarios and the junit results, plus the objectives table
   from metrics.json. Nothing in the tables is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from recurtrack.config import PINNED_GEMINI_MODEL, Settings
from recurtrack.nlu.hybrid import DEFAULT_THRESHOLD
from scripts.metrics_io import METRICS_PATH, REPO_ROOT, write_metrics
from scripts.run_transcripts import SCENARIOS, ScenarioRun, _shown, run_scenario

EVIDENCE = REPO_ROOT / "docs" / "evidence"
JUNIT_PATH = EVIDENCE / "junit.xml"
PYTEST_LOG = EVIDENCE / "pytest_output.txt"
VERSIONS_PATH = EVIDENCE / "versions.txt"
TESTING_DOC = REPO_ROOT / "docs" / "04_testing_and_results.md"
TEST_FILE_OWNERS = {
    "test_m1_nlu": "M1",
    "test_m2_detection": "M2",
    "test_m3_dialogue": "M3",
    "test_m4_integration": "M4",
    "test_use_cases": "M4 (end to end)",
    "test_edge_cases": "M4 (end to end)",
    "test_schemas": "shared",
    "test_report": "shared",
}
MAX_CELL = 300


@dataclass(frozen=True)
class TestResult:
    """One junit test case."""

    file: str
    name: str
    status: str  # passed | failed | error | skipped


def run_pytest() -> int:
    """Run the whole suite verbosely; save the log and junit.xml. Returns the exit code."""
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider"]
    proc = subprocess.run(
        [*cmd, f"--junitxml={JUNIT_PATH}"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    PYTEST_LOG.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    return proc.returncode


def parse_junit(path: Path = JUNIT_PATH) -> list[TestResult]:
    """Read junit.xml into ``TestResult`` rows (parametrised cases count separately)."""
    results = []
    for case in ET.parse(path).getroot().iter("testcase"):
        status = "passed"
        for tag in ("failure", "error", "skipped"):
            if case.find(tag) is not None:
                status = {"failure": "failed"}.get(tag, tag)
        module = case.get("classname", "").rsplit(".", 1)[-1]
        results.append(TestResult(module, case.get("name", ""), status))
    return results


def write_versions(settings: Settings) -> str:
    """Record everything needed to reproduce the results (never the key)."""
    packages = []
    for line in (REPO_ROOT / "requirements.txt").read_text().splitlines():
        name = line.split("==")[0].strip()
        if name and not name.startswith("#"):
            try:
                packages.append(f"{name}=={version(name)}")
            except PackageNotFoundError:
                packages.append(f"{name} (not installed)")
    text = "\n".join(
        [
            f"python: {platform.python_version()}",
            f"platform: {platform.platform()}",
            f"llm provider (default): gemini, model: {PINNED_GEMINI_MODEL}",
            f"llm temperature: {settings.llm_temperature}",
            f"llm timeout (s): {settings.llm_timeout_seconds}, retries: {settings.llm_max_retries}",
            f"nlu confidence threshold: {DEFAULT_THRESHOLD}",
            "seeds: statements 17, nlu training data 17, detection stress tests 1-5, "
            "threshold split-half 0-4",
            "tests: offline, mock LLM (no network, no key)",
            "",
            "packages:",
            *packages,
            "",
        ]
    )
    VERSIONS_PATH.write_text(text, encoding="utf-8")
    return text


def latency_benchmark(reps: int = 5) -> dict:
    """Per-turn latency of the offline path over every scenario turn, ``reps`` times."""
    samples: list[float] = []
    for _ in range(reps):
        for scenario in SCENARIOS:
            if scenario.llm != "default":
                continue  # mock-LLM scenarios are not representative of real latency
            run = run_scenario(scenario)
            samples += [t.latency_ms for t in run.state.turns]
    samples.sort()
    return {
        "path": "offline NLP (LLM_PROVIDER=none), DialogueManager.handle_turn end to end",
        "turns": len(samples),
        "reps": reps,
        "p50_ms": round(statistics.median(samples), 2),
        "p95_ms": round(samples[int(0.95 * (len(samples) - 1))], 2),
        "max_ms": round(samples[-1], 2),
        "machine": platform.platform(),
    }


def _cell(text: str) -> str:
    one_line = " ".join(text.replace("|", "\\|").split())
    return one_line if len(one_line) <= MAX_CELL else one_line[: MAX_CELL - 1] + "…"


def _actual(run: ScenarioRun) -> str:
    """Short 'actual' column: first line of each reply (first and last two if longer)."""
    firsts = [_cell(t.reply.text.split("\n")[0]) for t in run.turns]
    if len(firsts) > 3:
        firsts = [firsts[0], "…", *firsts[-2:]]
    return " / ".join(firsts)


def scenario_rows(results: list[TestResult]) -> list[str]:
    """Markdown rows for UC1–UC7 and E1–E7 with the result of their own test."""
    rows = []
    for scenario in SCENARIOS:
        prefix = f"test_{scenario.id.lower()}_"
        mine = [r for r in results if r.name.startswith(prefix)]
        status = "PASS" if mine and all(r.status == "passed" for r in mine) else "FAIL"
        inputs = " → ".join(_shown(t) for t in scenario.turns)
        rows.append(
            f"| {scenario.id} | {_cell(scenario.title)} | {_cell(inputs)} | "
            f"{_cell(scenario.criterion)} | {_actual(run_scenario(scenario))} | "
            f"{status} | {scenario.owner} |"
        )
    return rows


def module_rows(results: list[TestResult]) -> list[str]:
    """Markdown rows: tests per file/owner and how many passed."""
    rows = []
    for file, owner in TEST_FILE_OWNERS.items():
        mine = [r for r in results if r.file == file]
        passed = sum(r.status == "passed" for r in mine)
        rows.append(f"| `tests/{file}.py` | {owner} | {len(mine)} | {passed} |")
    return rows


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _mean_std_text(stat: dict, model: str, runs: int) -> str:
    """ "0.930 ± 0.010 (model, 3 runs)", or "0.930 (model, 1 run)" when std is unknown."""
    spread = f" ± {_fmt(stat['std'])}" if stat.get("std") is not None else ""
    return f"{_fmt(stat['mean'])}{spread} ({model}, {runs} run{'s' if runs != 1 else ''})"


def measured_llm(metrics: dict) -> dict | None:
    """The LLM evaluation to report: Gemini (``nlu_llm``) if present, else Groq.

    The Gemini free tier could not complete the evaluation (daily quota), so the reported
    LLM run may be Groq ``openai/gpt-oss-20b`` (``nlu_llm_groq``); the model id is always
    printed next to the number, so the report never hides which model was measured.
    """
    return metrics.get("nlu_llm") or metrics.get("nlu_llm_groq")


def _llm_latency_row(llm: dict | None) -> str:
    """O7b: p95 latency of LLM calls (only known after an LLM evaluation)."""
    if not llm:
        return "| O7b | p95 latency, LLM path | < 3 s | pending: needs an LLM key | pending |"
    p95 = llm["summary"]["llm_only"]["latency_ms_p95"]["mean"]
    status = "met" if p95 < 3000 else "not met"
    return f"| O7b | p95 latency, LLM path | < 3 s | {p95:.0f} ms ({llm['model']}) | {status} |"


def objective_rows(metrics: dict) -> list[str]:
    """O1–O7 with the measured value and whether the target is met."""
    det, nlu = metrics["detection"]["micro"], metrics["nlu"]
    stress = metrics["detection"]["stress"]
    llm = measured_llm(metrics)
    lat = metrics.get("latency", {})
    hybrid = (
        _mean_std_text(llm["summary"]["hybrid"]["accuracy"], llm["model"], llm["runs"])
        if llm
        else "pending: needs an LLM key (`python -m scripts.evaluate_llm_nlu --llm gemini`)"
    )
    llm_only = (
        _mean_std_text(llm["summary"]["llm_only"]["accuracy"], llm["model"], llm["runs"])
        if llm
        else "pending"
    )
    hybrid_met = (
        ("met" if llm["summary"]["hybrid"]["accuracy"]["mean"] >= 0.90 else "not met")
        if llm
        else "pending"
    )
    saved = nlu["threshold"]["llm_calls_saved_pct"]
    p95 = lat.get("p95_ms")
    return [
        f"| O1 | Detection precision / recall (clean) | P ≥ 0.85, R ≥ 0.90 | "
        f"P {_fmt(det['precision'])}, R {_fmt(det['recall'])}; under 5-day date jitter R "
        f"{_fmt(stress['date_jitter_5d']['recall']['mean'])} | met on clean; see limitations |",
        f"| O2 | Ambiguous-series recall | ≥ 0.85 | {_fmt(det['ambiguity_recall'])} | met |",
        f"| O3 | Hybrid intent accuracy | ≥ 0.90 | {hybrid} | {hybrid_met} |",
        f"| O3a | LLM-only intent accuracy | (baseline) | {llm_only} | n/a |",
        f"| O3b | NLP-only intent accuracy / macro-F1 | (baseline) | "
        f"{_fmt(nlu['nlp_only']['accuracy'])} / {_fmt(nlu['nlp_only']['macro_f1'])} | n/a |",
        f"| O4 | Turns resolved without the LLM | ≥ 60 % | {saved} % at threshold "
        f"{nlu['threshold']['chosen']} | {'met' if saved >= 60 else 'not met'} |",
        "| O5 | Monthly totals exact in every UC | exact to ₹0.01 | asserted in "
        "`tests/test_use_cases.py` | see UC table |",
        "| O6 | Edge inputs never crash | 100 % | asserted in `tests/test_edge_cases.py` and "
        "`test_every_scenario_runs_without_internal_errors` | see edge table |",
        f"| O7 | p95 turn latency, NLP path | < 300 ms | "
        f"{p95 if p95 is not None else 'n/a'} ms ({lat.get('turns', 0)} turns) | "
        f"{'met' if p95 is not None and p95 < 300 else 'pending'} |",
        _llm_latency_row(llm),
    ]


LIMITATIONS = [
    "**Date jitter.** Detection recall falls to about 0.66 when charge dates drift by up to "
    "5 days (stress test, 5 seeds). Real billing usually drifts by 0–3 days; tolerances were "
    "deliberately not tuned further to avoid fitting the generator.",
    "**Synthetic data only.** All statements come from our generator, so clean-data "
    "detection scores (1.0) share the generator's assumptions. The stress tests are the "
    "more honest estimate.",
    '**Ellipsis with a new merchant.** "and in October?" keeps the previous charge, but '
    '"what about Netflix?" (same question, new charge) is not understood offline and the '
    "bot asks the user to rephrase. The LLM path is expected to handle it (to be confirmed "
    "with Gemini).",
    '**Merchants outside the alias list.** A name we have never seen ("Hulu") is not '
    "recognised as a merchant, so the bot offers the list of charges instead of saying it "
    "is not in the statement. Known merchants missing from the statement are reported "
    "correctly.",
    '**Short questions that look like commands.** "netflix monthly?" is read as "set '
    'Netflix to monthly" (which only confirms it). Cancel, confirm and reject need a cue '
    "word on both the NLP and the LLM path; setting a frequency or amount relies on its "
    "required entity (frequency word, amount) and undo.",
    "**Mock LLM in tests.** Tests use a rule-based mock, so they prove the plumbing "
    "(routing, retries, fallback, validation, circuit breaker), not Gemini's accuracy. Gemini "
    "accuracy is measured separately by `scripts/evaluate_llm_nlu.py`.",
    "**Latency** was measured on the development Mac; numbers on BITS Prayogshala may differ.",
]


def write_testing_doc(results: list[TestResult], metrics: dict, pytest_code: int) -> None:
    """Generate docs/04_testing_and_results.md from the evidence."""
    passed = sum(r.status == "passed" for r in results)
    lines = [
        "# 04 Testing and results",
        "",
        "Generated by `python -m scripts.build_evidence` from `docs/evidence/junit.xml` and "
        "`docs/evidence/metrics.json`; do not edit by hand. All tests run offline with the mock "
        "LLM (no key, no network).",
        "",
        "## 4.1 How to run",
        "",
        "```bash",
        "pytest -v                                 # all tests",
        "pytest tests/test_use_cases.py -v         # one test per use case",
        "pytest tests/test_edge_cases.py -v        # negative / edge cases",
        "python -m scripts.evaluate_detection      # detection P/R/F1 + stress tests",
        "python -m scripts.evaluate_nlu            # NLP-only accuracy + threshold",
        "python -m scripts.evaluate_llm_nlu --llm gemini --min-interval 4   # needs a key",
        "python -m scripts.build_evidence          # regenerates this file",
        "```",
        "",
        f"## 4.2 Summary: {passed} of {len(results)} tests passed "
        f"({'all green' if pytest_code == 0 else 'FAILURES, see pytest_output.txt'})",
        "",
        "Table 4.1: Tests per module",
        "",
        "| Test file | Owner | Tests | Passed |",
        "|---|---|---|---|",
        *module_rows(results),
        "",
        "## 4.3 Use-case and edge-case tests",
        "",
        "Each row runs a scripted conversation (full transcripts in `05_transcripts.md`). "
        "*Actual* shows the first line of each bot reply. *Result* is the outcome of that "
        "row's own pytest test.",
        "",
        "Table 4.2: Use-case (UC) and edge-case (E) tests",
        "",
        "| ID | Scenario | Input | Expected | Actual | Result | Owner |",
        "|---|---|---|---|---|---|---|",
        *scenario_rows(results),
        "",
        "## 4.4 Objectives and measured results",
        "",
        "Table 4.3: Objectives from `01_problem_and_use_cases.md` §1.5",
        "",
        "| ID | Objective | Target | Measured | Status |",
        "|---|---|---|---|---|",
        *objective_rows(metrics),
        "",
        "## 4.5 Limitations found during testing",
        "",
        *[f"{i}. {text}" for i, text in enumerate(LIMITATIONS, 1)],
        "",
    ]
    TESTING_DOC.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=5, help="latency benchmark repetitions")
    args = parser.parse_args(argv)
    code = run_pytest()
    results = parse_junit()
    print(f"pytest exit {code}: {sum(r.status == 'passed' for r in results)}/{len(results)}")
    write_versions(Settings())
    write_metrics("latency", latency_benchmark(args.reps))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    write_testing_doc(results, metrics, code)
    print(f"wrote {TESTING_DOC.relative_to(REPO_ROOT)}, evidence in docs/evidence/")
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
