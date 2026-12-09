"""Shared pytest fixtures. All tests run offline and deterministically."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Statements generated fresh into a temp dir with the default seed.

    Returns:
        (output directory, ground-truth dict).
    """
    # Imported here, not at the top, so tests that don't need statements (the scaffold's
    # schema tests, M1's NLU tests) run before M2's generator is merged.
    from scripts.generate_statements import DEFAULT_SEED, generate_all

    out = tmp_path_factory.mktemp("statements")
    return out, generate_all(out, DEFAULT_SEED)
