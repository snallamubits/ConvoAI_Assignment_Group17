"""Shared writer for ``docs/evidence/metrics.json`` (used by every evaluation script).

Each script owns one top-level section ("detection", "nlu", ...) and only replaces that
section, so scripts can run in any order.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "docs" / "evidence" / "metrics.json"


def write_metrics(section: str, payload: dict, path: Path = METRICS_PATH) -> None:
    """Replace one section of the metrics file, keeping the others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[section] = payload
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
