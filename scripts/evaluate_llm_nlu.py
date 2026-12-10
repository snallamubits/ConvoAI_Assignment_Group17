"""LLM-only vs hybrid intent accuracy on the hand-written eval set (owner: M1).

    python -m scripts.evaluate_llm_nlu --llm gemini --min-interval 4  # real numbers (1 run)
    python -m scripts.evaluate_llm_nlu --llm gemini --runs 3          # mean/std (paid tier)
    python -m scripts.evaluate_llm_nlu --llm gemini --limit 10        # 1-minute smoke test
    python -m scripts.evaluate_llm_nlu --llm mock                     # pipeline check only

Progress is printed to stderr for every call (``[run 1/3] 37/128 ok 0.8 s``), so a long
paced run never looks hung. ``--limit N`` evaluates only the first N utterances (to check
the key, latency and rate limits); such partial runs are never written.

Protocol
* **LLM-only:** every eval utterance goes to the LLM with the production prompt
  (``nlu.hybrid.SYSTEM_PROMPT`` + ``build_user_prompt``) and Pydantic validation. A failed
  or invalid answer counts as wrong (that is what a user would experience without NLP).
* **Hybrid:** the production ``HybridNLU`` at the deployed threshold. To avoid paying twice,
  its LLM calls are answered from the LLM-only pass when the prompt is identical (same text,
  same settings); there is no other difference from production.
* **One run by default** (128 calls plus retries). A 3-run attempt (384 calls) hit the
  free-tier daily quota at call 87, so the team chose a single run that fits the quota.
  ``--runs N`` repeats it and reports mean and std (even at temperature 0 hosted models
  are not guaranteed to be deterministic); with one run, std is reported as ``None``.
* **Valid runs only.** Provider failures (rate limit, server error, timeout) say nothing
  about the model's understanding, so the evaluation client never skips calls (no circuit
  breaker) and retries patiently (5 retries, 2 s → 32 s backoff). If any call still fails,
  the run is reported as INVALID and nothing is written to ``metrics.json``. Invalid JSON
  answers are the model's own mistakes and still count as wrong.
* ``--llm gemini`` (the app's default model) is written to section ``nlu_llm`` of
  ``docs/evidence/metrics.json``; ``--llm groq`` to ``nlu_llm_groq``, a cross-model
  comparison. Mock runs only check the pipeline and are never reported as LLM accuracy.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

from recurtrack.config import Provider, Settings, load_settings
from recurtrack.llm.client import LLMClient, LLMError, LLMOutputError
from recurtrack.nlu.classifier import load_jsonl
from recurtrack.nlu.entities import normalise_text
from recurtrack.nlu.hybrid import SYSTEM_PROMPT, HybridNLU, LLMIntentOutput, build_user_prompt
from recurtrack.nlu.intents import NLUSource
from recurtrack.service import build_llm
from scripts.evaluate_nlu import EVAL_PATH, LABELS
from scripts.metrics_io import METRICS_PATH, REPO_ROOT, write_metrics

FAILED = "llm_error"  # prediction recorded when the LLM call fails or is invalid
EVAL_MAX_RETRIES = 5
EVAL_BACKOFF_SECONDS = 2.0  # 2, 4, 8, 16, 32 s: rides out short rate-limit bursts


@dataclass
class CachedLLM:
    """``StructuredLLM`` that answers repeated prompts from the LLM-only pass."""

    inner: LLMClient
    pace: Callable[[], None]
    cache: dict[str, BaseModel | LLMError] = field(default_factory=dict)
    last_latency_ms: float = 0.0  # the provider call only: excludes the pacing wait

    def generate_json(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        """Cached answer, or a real (paced) call on a cache miss; errors are cached too."""
        if user not in self.cache:
            self.pace()
            start = time.perf_counter()
            try:
                self.cache[user] = self.inner.generate_json(system, user, schema)
            except LLMError as exc:
                self.cache[user] = exc
            finally:
                self.last_latency_ms = (time.perf_counter() - start) * 1000
        hit = self.cache[user]
        if isinstance(hit, LLMError):
            raise hit
        return hit


def _scores(gold: list[str], pred: list[str]) -> dict[str, float]:
    return {
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0), 4),
    }


Progress = Callable[[str], None]


def _quiet(_: str) -> None:
    """Default progress sink (tests): print nothing."""


def one_run(
    llm: CachedLLM,
    texts: list[str],
    gold: list[str],
    threshold: float,
    label: str = "run",
    progress: Progress = _quiet,
) -> dict:
    """LLM-only then hybrid over the eval set, sharing LLM answers via ``llm.cache``.

    ``progress`` receives one line per LLM call (status, seconds, retries), so long paced
    runs show where they are.
    """
    llm.cache.clear()
    llm_pred, latencies, provider_failures = [], [], 0
    for i, text in enumerate(texts, 1):
        prompt = build_user_prompt(normalise_text(text), [], None)
        retries_before = llm.inner.stats.retries
        try:
            out = llm.generate_json(SYSTEM_PROMPT, prompt, LLMIntentOutput)
            llm_pred.append(out.intent.value)
            status = "ok"
        except LLMOutputError:
            llm_pred.append(FAILED)  # the model answered badly: a real error
            status = "invalid JSON (counted as wrong)"
        except LLMError as exc:
            llm_pred.append(FAILED)
            provider_failures += 1  # the provider did not answer: invalidates the run
            status = f"NO ANSWER: {type(exc).__name__}: {exc}"
        latencies.append(llm.last_latency_ms)  # Gemini's time (incl. retries), not pacing
        elapsed = llm.last_latency_ms / 1000
        retries = llm.inner.stats.retries - retries_before
        extra = f" after {retries} retr{'y' if retries == 1 else 'ies'}" if retries else ""
        progress(f"[{label}] {i}/{len(texts)} {status} {elapsed:.1f} s{extra}")

    hybrid = HybridNLU(llm=llm, threshold=threshold)
    results = [hybrid.understand(text) for text in texts]
    hybrid_pred = [r.intent.value for r in results]
    llm_turns = sum(r.source is NLUSource.LLM for r in results)
    fallbacks = sum(r.source is NLUSource.NLP_FALLBACK for r in results)
    return {
        "llm_only": {
            **_scores(gold, llm_pred),
            "failed_calls": llm_pred.count(FAILED),
            "provider_failures": provider_failures,
            "latency_ms_mean": round(statistics.fmean(latencies), 1),
            "latency_ms_p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        },
        "hybrid": {
            **_scores(gold, hybrid_pred),
            "llm_turns": llm_turns,
            "nlp_fallback_turns": fallbacks,
            "llm_calls_saved_pct": round(100 * (1 - (llm_turns + fallbacks) / len(texts)), 1),
        },
    }


def _mean_std(runs: list[dict], part: str, key: str) -> dict[str, float | None]:
    """Mean over runs; std only when there are 2+ runs (one run says nothing about spread)."""
    values = [r[part][key] for r in runs]
    std = round(statistics.stdev(values), 4) if len(values) > 1 else None
    return {"mean": round(statistics.fmean(values), 4), "std": std}


def evaluation_client(settings: Settings) -> LLMClient:
    """The production provider and prompt, but a client that never skips calls.

    The app's circuit breaker is right for users (fail fast to the NLP path) and wrong for a
    measurement: after two rate-limited calls it would skip the rest and score them as
    wrong answers (seen in the first live run: LLM-only "accuracy" 0.13).

    Raises:
        SystemExit: if no LLM provider is configured (for example no key in ``.env``).
    """
    client = build_llm(settings)
    if client is None:
        raise SystemExit(settings.degraded_reason or "no LLM provider configured")
    client.breaker_threshold = 10**9  # effectively disabled
    client.max_retries = EVAL_MAX_RETRIES
    client.backoff_seconds = EVAL_BACKOFF_SECONDS
    return client


def _model_name(settings: Settings) -> str:
    """The pinned model id of the provider in use (for the report)."""
    return {
        Provider.GEMINI: settings.gemini_model,
        Provider.GROQ: settings.groq_model,
    }.get(settings.llm_provider, settings.llm_provider.value)


def provider_failures(report: dict) -> int:
    """Calls the provider never answered, over all runs (must be 0 for a valid report)."""
    return sum(run["llm_only"]["provider_failures"] for run in report["per_run"])


def evaluate(
    settings: Settings,
    runs: int,
    min_interval: float,
    limit: int | None = None,
    progress: Progress = _quiet,
) -> dict:
    """Run the protocol ``runs`` times and summarise (mean/std per metric).

    Args:
        limit: evaluate only the first ``limit`` utterances (smoke test; never written).
        progress: sink for one status line per LLM call.
    """
    texts, gold = load_jsonl(EVAL_PATH)
    texts, gold = texts[:limit], gold[:limit]
    client = evaluation_client(settings)
    calls = runs * len(texts)
    floor = calls * min_interval
    pacing = f"{floor / 60:.0f} min" if floor >= 60 else f"{floor:.0f} s"
    minimum = f", at least {pacing} at this pacing" if min_interval else ""
    progress(f"{calls} LLM calls ({runs} run(s) x {len(texts)} utterances){minimum}")
    last_call = [0.0]

    def pace() -> None:
        wait = min_interval - (time.monotonic() - last_call[0])
        if wait > 0:
            time.sleep(wait)
        last_call[0] = time.monotonic()

    llm = CachedLLM(client, pace)
    per_run = [
        one_run(llm, texts, gold, settings.nlu_confidence_threshold, f"run {r}/{runs}", progress)
        for r in range(1, runs + 1)
    ]
    summary = {
        part: {key: _mean_std(per_run, part, key) for key in per_run[0][part]}
        for part in ("llm_only", "hybrid")
    }
    return {
        "provider": settings.llm_provider.value,
        "model": _model_name(settings),
        "temperature": settings.llm_temperature,
        "threshold": settings.nlu_confidence_threshold,
        "runs": runs,
        "n_eval": len(texts),
        "limit": limit,
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": summary,
        "per_run": per_run,
        "llm_stats": {
            "calls": client.stats.calls,
            "retries": client.stats.retries,
            "failures": client.stats.failures,
            "invalid_outputs": client.stats.invalid_outputs,
        },
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="LLM-only vs hybrid NLU evaluation.")
    parser.add_argument("--llm", choices=["gemini", "groq", "mock"], required=True)
    parser.add_argument("--runs", type=int, default=1, help="repeat N times for mean/std")
    parser.add_argument("--min-interval", type=float, default=0.0, help="seconds between calls")
    parser.add_argument("--limit", type=int, default=None, help="first N utterances only")
    args = parser.parse_args(argv)
    if args.llm in ("gemini", "groq"):
        # reads .env; the key is never printed
        settings = load_settings(environ={**os.environ, "LLM_PROVIDER": args.llm})
        if settings.llm_provider.value != args.llm:
            key = "GOOGLE_API_KEY" if args.llm == "gemini" else "GROQ_API_KEY"
            raise SystemExit(f"--llm {args.llm} needs {key} in .env")
    else:
        settings = load_settings(None, environ={"LLM_PROVIDER": "mock"})
    report = evaluate(
        settings,
        args.runs,
        args.min_interval,
        limit=args.limit,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    for part, metrics in report["summary"].items():
        line = ", ".join(
            f"{k}={v['mean']}" + (f"±{v['std']}" if v["std"] is not None else "")
            for k, v in metrics.items()
        )
        print(f"{part}: {line}")
    failures = provider_failures(report)
    if failures:
        total = report["runs"] * report["n_eval"]
        raise SystemExit(
            f"INVALID: {failures} of {total} LLM calls got no answer even after retries "
            "(the log shows why, e.g. 'gemini HTTP 429' = rate limit). Nothing was written "
            "to metrics.json. Re-run slower, e.g. --min-interval 6, or after the daily quota "
            "resets."
        )
    if args.limit is not None:
        print(f"smoke test on {report['n_eval']} utterances: not written to metrics.json")
    elif args.llm in ("gemini", "groq"):
        section = "nlu_llm" if args.llm == "gemini" else "nlu_llm_groq"
        write_metrics(section, report)
        print(f"written: {METRICS_PATH.relative_to(REPO_ROOT)} (section {section})")
    else:
        print("mock run: pipeline check only, not written to metrics.json")


if __name__ == "__main__":
    main()
