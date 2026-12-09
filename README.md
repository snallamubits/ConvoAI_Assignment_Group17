# RecurTrack: Recurring Payment Tracker (Conversational AI, Assignment 1)

A task-oriented conversational assistant that finds recurring charges in bank/card statements,
asks you to confirm the ambiguous ones, applies your corrections, and estimates your monthly
total. BITS Pilani WILP, S1-26_AIMLCZG521, Appendix A project #17.

> Status: scaffold. Modules arrive by pull request in this order: M1 NLU → M2 detection → M3 dialogue → M4 UI and integration → M1 LLM evaluation → final docs.

## Team (Group 17)

| ID | Member | Reg. No. | Module |
|---|---|---|---|
| M1 | Bharath M | 2025aa05641 | Hybrid NLP + LLM understanding |
| M2 | Rakeshkumar Pudi | 2025aa05763 | Ingestion + recurring-charge detection |
| M3 | Saravanan Nallamuthu | 2025ab05285 | Dialogue manager |
| M4 | Shweta Gaur | 2025aa05644 | Streamlit UI, LLM provider layer, integration |

## Setup (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Configuration

Two run modes:

- **(a) With Gemini:** `cp .env.example .env`, then set `GOOGLE_API_KEY`. The model is pinned to `gemini-3.1-flash-lite`.
- **(a2) With Groq instead:** set `GROQ_API_KEY` (model pinned to `openai/gpt-oss-20b`). If only a Groq key is present, Groq is used automatically.
- **(b) Without any key:** `cp .env.example .env` and set `LLM_PROVIDER=none` (or just leave the key unset: the app then falls back to the offline NLP path and says so in the sidebar). Everything, including all tests, runs offline. Tests always use a mock LLM.
- **(c) Mock LLM demo:** `LLM_PROVIDER=mock` uses a deterministic offline stand-in, so the LLM path can be shown without a key.

`.env` is git-ignored. Never commit it.

**Or paste the key in the app:** the sidebar has a masked "Gemini or Groq API key" field; the provider is detected from the key's prefix (`AIza…` Gemini, `gsk_…` Groq). After you press Enter the field is cleared and only "key set: ••••••••" is shown. The key is used for that browser session only: it is never written to disk, `.env` or the session database, and never logged. "Forget key" removes it.

## Links

- GitHub: [TODO: repo URL]
