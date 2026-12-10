"""Fail if anything that looks like a Google or Groq API key is in a committable file (owner: M4).

Scans tracked files plus untracked files that are *not* ignored (i.e. everything a
``git add -A`` would pick up). ``.env`` is ignored, so the real key is never scanned
or printed; only the file path and line number of a hit are reported.

Usage (also suitable as ``.git/hooks/pre-commit``)::

    python scripts/check_secrets.py        # exit 0 = clean, 1 = possible key found
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Google API keys: "AIza" followed by 35 URL-safe characters; Groq keys: "gsk_" + 40+.
GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
GROQ_KEY_PATTERN = re.compile(r"gsk_[0-9A-Za-z]{40,}")
REPO_ROOT = Path(__file__).resolve().parents[1]


def committable_files(root: Path = REPO_ROOT) -> list[Path]:
    """Return tracked + untracked-but-not-ignored files.

    Raises:
        RuntimeError: if ``root`` is not inside a git work tree.
    """
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {result.stderr.decode(errors='replace')}")
    names = [n for n in result.stdout.decode().split("\0") if n]
    return [root / n for n in names if (root / n).is_file()]


def find_key_like_strings(paths: list[Path]) -> list[tuple[Path, int]]:
    """Return ``(path, line_no)`` for every line containing a key-shaped string.

    Binary/unreadable files are skipped. The matched value itself is never returned,
    so callers cannot accidentally log it.
    """
    hits: list[tuple[Path, int]] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            if GOOGLE_KEY_PATTERN.search(line) or GROQ_KEY_PATTERN.search(line):
                hits.append((path, line_no))
    return hits


def main() -> int:
    """CLI entry point; returns the process exit code."""
    hits = find_key_like_strings(committable_files())
    for path, line_no in hits:
        print(f"possible Google API key: {path.relative_to(REPO_ROOT)}:{line_no}")
    if hits:
        print("Refusing: move the key to .env (which is git-ignored).")
        return 1
    print("check_secrets: no key-like strings in committable files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
