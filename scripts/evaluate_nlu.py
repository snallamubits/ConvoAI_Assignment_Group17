"""Evaluate the intent classifier and choose the hybrid confidence threshold (owner: M1).

Protocol (avoids tuning on the test set):

* The classifier is trained on ``nlu_train.jsonl`` (templates) only.
* NLP-only accuracy, macro-F1, per-intent F1 and the confusion matrix are measured on the
  hand-written ``nlu_eval.jsonl``.
* **Threshold selection** uses repeated split-half selection on the hand-written set:
  a stratified half (dev) chooses the *lowest* threshold whose accepted turns reach
  ``TARGET_ACCEPTED_ACCURACY``, the other half (test) measures coverage and accuracy; the
  halves swap, over 5 seeds, giving 10 dev/test results (mean ± std). The deployed
  threshold is the median of the 10 choices.
* Why not cross-validation on the training set? It was tried first: templated
  utterances are so self-similar that out-of-fold confidence is inflated and CV picked 0.20,
  which accepts wrong answers on realistic text (kept in the report as
  ``train_cv_threshold`` for comparison).

LLM-only and hybrid-with-Gemini accuracy (3 repeated runs, mean/std) are measured by
``scripts/evaluate_llm_nlu.py`` (section ``nlu_llm`` of metrics.json).

Usage::

    python -m scripts.evaluate_nlu            # prints a report, updates metrics.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from recurtrack.nlu.classifier import DEFAULT_TRAIN_PATH, IntentClassifier, load_jsonl
from recurtrack.nlu.intents import Intent
from recurtrack.nlu.merchant_normaliser import default_normaliser
from scripts.metrics_io import METRICS_PATH, REPO_ROOT, write_metrics

EVAL_PATH = REPO_ROOT / "data" / "nlu_eval.jsonl"
THRESHOLDS = [round(float(x), 2) for x in np.arange(0.20, 0.96, 0.05)]
SPLIT_SEEDS = (0, 1, 2, 3, 4)
TARGET_ACCEPTED_ACCURACY = 0.98
CV_FOLDS = 5
LABELS = [i.value for i in Intent]


def coverage_curve(preds: list[tuple[str, float]], gold: list[str]) -> list[dict]:
    """For each threshold: share of turns accepted by NLP and accuracy on them."""
    curve = []
    for th in THRESHOLDS:
        accepted = [p == g for (p, c), g in zip(preds, gold, strict=True) if c >= th]
        curve.append(
            {
                "threshold": th,
                "coverage": round(len(accepted) / len(gold), 4),
                "accepted_accuracy": round(sum(accepted) / len(accepted), 4) if accepted else 1.0,
            }
        )
    return curve


def out_of_fold_predictions(texts: list[str], labels: list[str]) -> list[tuple[str, float]]:
    """Cross-validated (intent, confidence) for every training example."""
    preds: list[tuple[str, float] | None] = [None] * len(texts)
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0)
    for train_idx, test_idx in folds.split(texts, labels):
        clf = IntentClassifier(default_normaliser()).fit(
            [texts[i] for i in train_idx], [labels[i] for i in train_idx]
        )
        for i, (intent, conf) in zip(
            test_idx, clf.predict_many([texts[i] for i in test_idx]), strict=True
        ):
            preds[i] = (intent.value, conf)
    return [p for p in preds if p is not None]


def choose_threshold(curve: list[dict]) -> float:
    """Lowest threshold whose accepted accuracy meets the target (highest if none does)."""
    for point in curve:
        if point["accepted_accuracy"] >= TARGET_ACCEPTED_ACCURACY:
            return point["threshold"]
    return curve[-1]["threshold"]


def split_half_selection(preds: list[tuple[str, float]], gold: list[str]) -> dict:
    """Choose a threshold on one stratified half, measure on the other; repeat."""
    runs = []
    for seed in SPLIT_SEEDS:
        halves = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for dev_idx, test_idx in halves.split(gold, gold):
            dev_curve = coverage_curve([preds[i] for i in dev_idx], [gold[i] for i in dev_idx])
            th = choose_threshold(dev_curve)
            test_curve = coverage_curve([preds[i] for i in test_idx], [gold[i] for i in test_idx])
            point = next(p for p in test_curve if p["threshold"] == th)
            runs.append(
                {
                    "seed": seed,
                    "threshold": th,
                    **{k: point[k] for k in ("coverage", "accepted_accuracy")},
                }
            )

    def mean_std(key: str) -> dict:
        values = [r[key] for r in runs]
        return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values)), 4)}

    return {
        "runs": runs,
        "threshold": mean_std("threshold"),
        "test_coverage": mean_std("coverage"),
        "test_accepted_accuracy": mean_std("accepted_accuracy"),
        # median, rounded up to the next grid value (conservative: fewer wrong NLP answers)
        "deployed_threshold": min(
            t for t in THRESHOLDS if t >= float(np.median([r["threshold"] for r in runs])) - 1e-9
        ),
    }


def evaluate(train_path: Path = DEFAULT_TRAIN_PATH, eval_path: Path = EVAL_PATH) -> dict:
    """Full NLP-path evaluation and threshold selection."""
    train_x, train_y = load_jsonl(train_path)
    eval_x, eval_y = load_jsonl(eval_path)

    cv_curve = coverage_curve(out_of_fold_predictions(train_x, train_y), train_y)

    clf = IntentClassifier(default_normaliser()).fit(train_x, train_y)
    start = time.perf_counter()
    preds = [(i.value, c) for i, c in clf.predict_many(eval_x)]
    per_turn_ms = (time.perf_counter() - start) * 1000 / len(eval_x)
    pred_y = [p for p, _ in preds]

    eval_curve = coverage_curve(preds, eval_y)
    selection = split_half_selection(preds, eval_y)
    threshold = selection["deployed_threshold"]
    at_threshold = next(p for p in eval_curve if p["threshold"] == threshold)
    per_intent = f1_score(eval_y, pred_y, labels=LABELS, average=None, zero_division=0)
    return {
        "protocol": "classifier trained on templates; metrics on hand-written eval; threshold "
        "by repeated stratified split-half selection on eval (5 seeds x 2), lowest "
        f"threshold with accepted accuracy >= {TARGET_ACCEPTED_ACCURACY} on dev",
        "n_train": len(train_x),
        "n_eval": len(eval_x),
        "n_intents": len(LABELS),
        "nlp_only": {
            "accuracy": round(accuracy_score(eval_y, pred_y), 4),
            "macro_f1": round(
                f1_score(eval_y, pred_y, labels=LABELS, average="macro", zero_division=0), 4
            ),
            "per_intent_f1": {
                lab: round(float(f), 4) for lab, f in zip(LABELS, per_intent, strict=True)
            },
            "mean_latency_ms_batch": round(per_turn_ms, 3),
        },
        "threshold": {
            "chosen": threshold,
            "split_half_selection": selection,
            "train_cv_threshold": choose_threshold(cv_curve),
            "train_cv_curve": cv_curve,
            "eval_curve_for_reporting_only": eval_curve,
            "eval_at_chosen": at_threshold,
            "llm_calls_needed": int(sum(c < threshold for _, c in preds)),
            "llm_calls_saved_pct": round(100 * at_threshold["coverage"], 1),
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion_matrix(eval_y, pred_y, labels=LABELS).tolist(),
        },
        "errors": [
            {"text": t, "gold": g, "pred": p, "confidence": round(c, 3)}
            for t, g, (p, c) in zip(eval_x, eval_y, preds, strict=True)
            if p != g
        ],
        "llm_only_and_hybrid": "see section nlu_llm (python -m scripts.evaluate_llm_nlu)",
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate NLU and choose the threshold.")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate()
    nlp, th = report["nlp_only"], report["threshold"]
    print(f"train={report['n_train']} eval={report['n_eval']} intents={report['n_intents']}")
    print(
        f"NLP-only on eval: accuracy={nlp['accuracy']:.3f} macro-F1={nlp['macro_f1']:.3f} "
        f"latency={nlp['mean_latency_ms_batch']:.2f} ms/turn"
    )
    sel = th["split_half_selection"]
    print(
        f"threshold (median of 10 split-half selections): {th['chosen']}  "
        f"[train-CV would pick {th['train_cv_threshold']}]"
    )
    print(
        f"  held-out halves: coverage {sel['test_coverage']['mean']:.3f}±"
        f"{sel['test_coverage']['std']:.3f}, accepted accuracy "
        f"{sel['test_accepted_accuracy']['mean']:.3f}±{sel['test_accepted_accuracy']['std']:.3f}"
    )
    print(
        f"  at that threshold on eval: NLP answers {th['eval_at_chosen']['coverage']:.1%} of "
        f"turns with accuracy {th['eval_at_chosen']['accepted_accuracy']:.3f}; "
        f"{th['llm_calls_needed']} of {report['n_eval']} turns would go to the LLM"
    )
    print(
        "eval sweep (reporting only): "
        + ", ".join(
            f"{p['threshold']}:{p['coverage']:.2f}/{p['accepted_accuracy']:.2f}"
            for p in th["eval_curve_for_reporting_only"]
        )
    )
    if not args.no_write:
        write_metrics("nlu", report)
        print(f"written: {METRICS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
