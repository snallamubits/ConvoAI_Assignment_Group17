#!/usr/bin/env bash
# One-click start for macOS/Linux: creates .venv on first run, installs pinned
# dependencies, then opens the Streamlit UI at http://localhost:8501.
# Works without any API key (offline NLP path). For Gemini: cp .env.example .env, add the key.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.12}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3.12 not found. Install it or run: PYTHON=/path/to/python3.12 ./run_app.sh" >&2
  exit 1
fi
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet -r requirements.txt
  .venv/bin/pip install --quiet -e .
fi
exec .venv/bin/streamlit run src/recurtrack/ui/streamlit_app.py "$@"
