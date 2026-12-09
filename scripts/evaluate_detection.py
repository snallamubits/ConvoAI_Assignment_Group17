"""Evaluate recurring-charge detection against generator ground truth (owner: M2).

Metric definitions (series level, because the user cares about *charges*, not rows):

* A detected candidate **matches** a ground-truth series when the Jaccard overlap of their
  txn-id sets is at least ``MATCH_JACCARD`` (0.5). Each truth series matches at most once.
* **TP**: matched truth series with ``is_recurring_charge = true``.
* **FP**: candidate with no match, or matched to a non-recurring series (e.g. food orders).
* **FN**: recurring truth series with no matching candidate.
* **Frequency accuracy**: share of TPs whose frequency equals the truth frequency.
* **Ambiguity precision/recall**: on TPs, "candidate is AMBIGUOUS" vs "expected_ambiguous".
* **Reason recall**: share of expected reason codes that the matched candidate raised.

Detection is deterministic, so one run is enough (no mean/std needed).

Usage::

    python scripts/evaluate_detection.py            # prints a table, updates metrics.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import statistics
from collections.abc import Callable
from pathlib import Path

from recurtrack.detection.engine import detect_recurring
from recurtrack.detection.ingest import load_statement_path
from recurtrack.schemas import CandidateStatus, RecurringCandidate, Transaction
from scripts.metrics_io import METRICS_PATH, write_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
STATEMENTS = REPO_ROOT / "data" / "statements"
MATCH_JACCARD = 0.5


def jaccard(a: set[str], b: set[str]) -> float:
    """|A ∩ B| / |A ∪ B| (0 for two empty sets)."""
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def match_candidates(
    candidates: tuple[RecurringCandidate, ...], series: list[dict]
) -> list[tuple[RecurringCandidate, dict | None]]:
    """Greedy one-to-one matching of candidates to truth series by best Jaccard."""
    taken: set[str] = set()
    pairs: list[tuple[RecurringCandidate, dict | None]] = []
    for cand in candidates:
        ids = set(cand.evidence.txn_ids)
        scored = [
            (jaccard(ids, set(s["txn_ids"])), s) for s in series if s["series_id"] not in taken
        ]
        best = max(scored, key=lambda x: x[0], default=(0.0, None))
        if best[1] is not None and best[0] >= MATCH_JACCARD:
            taken.add(best[1]["series_id"])
            pairs.append((cand, best[1]))
        else:
            pairs.append((cand, None))
    return pairs


def safe_div(num: float, den: float) -> float:
    """Division that returns 0.0 on an empty denominator."""
    return num / den if den else 0.0


Perturbation = Callable[[list[Transaction], dict, random.Random], list[Transaction]]


def drop_one_payment(txns: list[Transaction], truth: dict, rng: random.Random) -> list[Transaction]:
    """Missed payment: remove one middle charge from every recurring series with 4+ charges."""
    drop: set[str] = set()
    for s in truth["series"]:
        if s["is_recurring_charge"] and len(s["txn_ids"]) >= 4:
            drop.add(rng.choice(s["txn_ids"][1:-1]))
    return [t for t in txns if t.txn_id not in drop]


def heavy_date_jitter(
    txns: list[Transaction], truth: dict, rng: random.Random
) -> list[Transaction]:
    """Posting delays of up to ±5 days (the generator uses at most +3)."""
    return [
        t.model_copy(update={"date": t.date + dt.timedelta(days=rng.randint(-5, 5))}) for t in txns
    ]


def unknown_descriptors(
    txns: list[Transaction], truth: dict, rng: random.Random
) -> list[Transaction]:
    """Rename one subscription's descriptor to text the alias table has never seen."""
    recurring = [s for s in truth["series"] if s["is_recurring_charge"]]
    target = set(rng.choice(recurring)["txn_ids"])
    return [
        t.model_copy(update={"description": f"ZX PAYMENTS SVC {rng.randint(100000, 999999)}"})
        if t.txn_id in target
        else t
        for t in txns
    ]


PERTURBATIONS: dict[str, Perturbation] = {
    "missed_payment": drop_one_payment,
    "date_jitter_5d": heavy_date_jitter,
    "unknown_descriptor": unknown_descriptors,
}
STRESS_SEEDS = (1, 2, 3, 4, 5)


def evaluate_profile(
    profile: str, truth: dict, perturb: Perturbation | None = None, seed: int = 0
) -> dict:
    """Counts and per-series errors for one statement, optionally perturbed first."""
    txns = list(load_statement_path(STATEMENTS / truth["file"]).transactions)
    if perturb is not None:
        txns = sorted(perturb(txns, truth, random.Random(seed)), key=lambda t: (t.date, t.txn_id))
        kept = {t.txn_id for t in txns}
        truth = {
            **truth,
            "series": [
                {**s, "txn_ids": [i for i in s["txn_ids"] if i in kept]} for s in truth["series"]
            ],
        }
    result = detect_recurring(txns)
    pairs = match_candidates(result.candidates, truth["series"])
    recurring_truth = [s for s in truth["series"] if s["is_recurring_charge"]]

    tp_pairs = [(c, s) for c, s in pairs if s is not None and s["is_recurring_charge"]]
    fp = [c.candidate_id for c, s in pairs if s is None or not s["is_recurring_charge"]]
    matched_ids = {s["series_id"] for _, s in tp_pairs}
    fn = [s["series_id"] for s in recurring_truth if s["series_id"] not in matched_ids]

    freq_ok = sum(c.frequency.value == s["frequency"] for c, s in tp_pairs)
    flagged = [
        (c.status is CandidateStatus.AMBIGUOUS, s["expected_ambiguous"]) for c, s in tp_pairs
    ]
    expected_reasons = sum(len(s["expected_reasons"]) for _, s in tp_pairs)
    found_reasons = sum(
        len(set(s["expected_reasons"]) & {r.value for r in c.reasons}) for c, s in tp_pairs
    )
    return {
        "tp": len(tp_pairs),
        "fp": len(fp),
        "fn": len(fn),
        "false_positives": fp,
        "false_negatives": fn,
        "freq_correct": freq_ok,
        "amb_tp": sum(a and e for a, e in flagged),
        "amb_fp": sum(a and not e for a, e in flagged),
        "amb_fn": sum(e and not a for a, e in flagged),
        "reasons_expected": expected_reasons,
        "reasons_found": found_reasons,
    }


def summarise(counts: dict) -> dict:
    """Turn raw counts into precision/recall/F1 style metrics."""
    p = safe_div(counts["tp"], counts["tp"] + counts["fp"])
    r = safe_div(counts["tp"], counts["tp"] + counts["fn"])
    ap = safe_div(counts["amb_tp"], counts["amb_tp"] + counts["amb_fp"])
    ar = safe_div(counts["amb_tp"], counts["amb_tp"] + counts["amb_fn"])
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(safe_div(2 * p * r, p + r), 4),
        "frequency_accuracy": round(safe_div(counts["freq_correct"], counts["tp"]), 4),
        "ambiguity_precision": round(ap, 4),
        "ambiguity_recall": round(ar, 4),
        "reason_recall": round(safe_div(counts["reasons_found"], counts["reasons_expected"]), 4),
    }


def _add_counts(total: dict[str, int], counts: dict) -> None:
    for key, value in counts.items():
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


def evaluate_clean(truth: dict) -> dict:
    """Unperturbed statements: per profile and micro-averaged."""
    per_profile = {}
    total: dict[str, int] = {}
    for name, profile_truth in truth["profiles"].items():
        counts = evaluate_profile(name, profile_truth)
        per_profile[name] = {**summarise(counts), **counts}
        _add_counts(total, counts)
    return {"per_profile": per_profile, "micro": {**summarise(total), **total}}


def evaluate_stress(truth: dict) -> dict:
    """Each perturbation over ``STRESS_SEEDS``: mean and std of the micro metrics."""
    report = {}
    for pname, perturb in PERTURBATIONS.items():
        runs = []
        for seed in STRESS_SEEDS:
            total: dict[str, int] = {}
            for name, profile_truth in truth["profiles"].items():
                _add_counts(total, evaluate_profile(name, profile_truth, perturb, seed))
            runs.append(summarise(total))
        report[pname] = {
            metric: {
                "mean": round(statistics.fmean(r[metric] for r in runs), 4),
                "std": round(statistics.pstdev(r[metric] for r in runs), 4),
            }
            for metric in runs[0]
        }
    return report


def evaluate_all() -> dict:
    """Clean evaluation plus stress tests."""
    truth = json.loads((STATEMENTS / "ground_truth.json").read_text(encoding="utf-8"))
    return {
        "method": "series-level matching, Jaccard >= 0.5 on txn ids",
        "note": "clean data shares design assumptions with the detector; the stress section "
        "breaks them on purpose and is the more honest estimate",
        "seed": truth["base_seed"],
        "stress_seeds": list(STRESS_SEEDS),
        **evaluate_clean(truth),
        "stress": evaluate_stress(truth),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate recurring-charge detection.")
    parser.add_argument("--no-write", action="store_true", help="do not update metrics.json")
    args = parser.parse_args(argv)
    report = evaluate_all()
    header = f"{'profile':10s}" + "".join(
        f" {h:>6s}" for h in ("P", "R", "F1", "freq", "ambP", "ambR", "rsnR")
    )
    print(header)
    rows = {**report["per_profile"], "MICRO": report["micro"]}
    for name, m in rows.items():
        print(
            f"{name:10s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
            f"{m['frequency_accuracy']:6.3f} {m['ambiguity_precision']:6.3f} "
            f"{m['ambiguity_recall']:6.3f} {m['reason_recall']:6.3f}"
        )
        if m.get("false_positives") or m.get("false_negatives"):
            print(f"{'':10s} FP={m['false_positives']} FN={m['false_negatives']}")
    print(f"\nstress (mean ± std over seeds {list(STRESS_SEEDS)})")
    for pname, m in report["stress"].items():
        print(
            f"{pname:20s} "
            + "  ".join(
                f"{k}={v['mean']:.3f}±{v['std']:.3f}"
                for k, v in m.items()
                if k in ("precision", "recall", "frequency_accuracy", "ambiguity_recall")
            )
        )
    if not args.no_write:
        write_metrics("detection", report)
        print(f"written: {METRICS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
